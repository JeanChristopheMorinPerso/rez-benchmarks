# SPDX-License-Identifier: Apache-2.0
# Copyright Contributors to the Rez Project


"""
Convert a conda channel's repodata into a rez package repository.

The result is a large, realistic corpus of package definitions (no payloads)
that can be used to test and benchmark rez's solver. By default it converts
conda-forge's linux-64 and noarch subdirs, since a linux-64 conda environment
always draws from both.

Usage:

    python conda_channel_to_rez_repo_metadata.py OUTPUT_DIR [--repodata PATH_OR_URL ...]
    REZ_CONFIG_FILE=OUTPUT_DIR/rezconfig.py rez-env python-3.12 numpy

How conda concepts map to rez:

- Every conda (name, version, build number) becomes one rez package, whose
  version is the conda version followed by an ``_N`` token for the build
  number (``1.2.3`` build 4 is ``1.2.3-_4``). Rez ignores separators when it
  compares versions, so a plain ``-4`` would equal version ``1.2.3.4``; a
  token starting with ``_`` sorts below every number and letter, so
  ``1.2-_3 < 1.2.0`` and the range ``1.2.3`` does not contain ``1.2-_3``.
- Each conda build of that version and build number becomes a variant whose
  requirements are the build's ``depends``; requirements shared by every build
  are hoisted into ``requires``. Builds whose requirements are identical in rez
  (such as the .tar.bz2 and .conda copies of a build) share one variant, and
  ``conda_builds`` lists them.
- Build string specs (``pytorch *=cuda*``, ``libzlib 1.3.1 hb9d3cd8_2``)
  narrow the version range to the package versions that have a matching build.
  When a package version has both matching and non-matching builds, a glob
  also becomes a boolean ephemeral that the variants of that version declare
  (``.pytorch.build.cuda_-1`` or ``-0``) and that the spec requires, so the
  solver picks a matching variant; ``conda_build_flags`` lists the globs of the
  flags a package declares. Exact build strings do not get flags: there are
  tens of thousands of them, so they only select package versions.
- Exact conda versions (``==1.2``, ``1.2``, and the ``<=``, ``>``, ``!=``
  bounds) match every build number of that version, so they become the list of
  the matching build versions in the channel (``==1.2-_0|==1.2-_1``).
- ``constrains`` become weak requirements (``~foo-1.2+``).
- Virtual packages (``__glibc``, ``__cuda``, ...) become ephemerals
  (``.__glibc-2.17+``). The generated rezconfig.py replaces rez's default
  ``~platform``/``~arch``/``~os`` implicit packages with ephemerals describing
  the host (see ``--virtual``), and conflicts with every other virtual package
  that some package requires, so that, like conda, a package that needs an
  absent virtual package (``__win``, ``__cuda``, ...) cannot be resolved.
- Names: ``-`` is replaced by ``_``. When that collides with an existing name
  (``typing-extensions`` and ``typing_extensions``), ``-`` becomes ``__``.
- Versions: ``+`` (local version) becomes ``.``, and leading zeros are dropped
  (``2025.11.05`` becomes ``2025.11.5``), since conda compares numbers as
  integers. Families that use epochs (``1!0.27``) get the epoch as their first
  version token on every version (``1.0.27``, ``0.2019.1``), so that epochs
  still order first.

Conda and rez order versions differently, so some ranges are approximated:
conda pads versions with zeros (``1.1 == 1.1.0``) and sorts pre-releases before
releases (``1.0rc1 < 1.0``), rez does neither. Bounds are rewritten so the
common conda-forge pins keep their meaning: ``>=4.0`` becomes ``4+`` and
``<4.0a0`` becomes ``<4``.
"""
from __future__ import annotations

import argparse
import collections
import fnmatch
import functools
import gzip
import json
import os
import pprint
import re
import sys
import time
import urllib.request

from rez.packages import get_package
from rez.utils.formatting import is_valid_package_name
from rez.version import Requirement, Version, VersionRange


CONDA_FORGE = "https://conda.anaconda.org/conda-forge"
DEFAULT_REPODATA = [
    CONDA_FORGE + "/linux-64/repodata.json",
    CONDA_FORGE + "/noarch/repodata.json",
]
DEFAULT_VIRTUAL = ["__unix", "__linux=5.15", "__glibc=2.35", "__archspec=1"]

ANY = VersionRange()
# A conda version spec that no version satisfies. Rez has no empty range.
EMPTY = None

ATOM_RE = re.compile(r"(==|!=|<=|>=|~=|<|>|=)?(.+)")
PRERELEASE_RE = re.compile(r"(.+?)[._-]?(?:a|dev)0?")
OPERATOR_SPACES_RE = re.compile(r"\s*([=<>!~,|]+)\s*")
VERSION_BUILD_RE = re.compile(r"([=<>!~]*[^=<>!~,|]+)=([^=<>!~,|]+)")
# conda compares numbers as integers (2025.11.05 == 2025.11.5), rez does not
LEADING_ZEROS_RE = re.compile(r"(^|[._-])0+(?=[0-9])")
SPEC_NAME_RE = re.compile(r"([^\s=<>!~]+)\s*(.*)")
EPOCH_SPEC_RE = re.compile(r"([^\s=<>!~]+).*\d!(?!=)")

Record = collections.namedtuple(
    "Record",
    "name version build build_number timestamp track_features filename "
    "depends constrains",
)


class UnsupportedSpec(Exception):
    pass


def intersect(a, b):
    if a is EMPTY or b is EMPTY:
        return EMPTY
    return a & b


def union(a, b):
    if a is EMPTY:
        return b
    if b is EMPTY:
        return a
    return a | b


def strip_zeros(version):
    """'1.0.0' -> '1'. Conda considers these equal, rez sorts them."""
    parts = version.split(".")
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts)


def load_repodata(source):
    """Return the slim records of a repodata.json file or URL.

    Only the fields used here are kept, so that conda-forge's linux-64
    repodata (~500MB of JSON) fits in a few GB of memory.
    """
    def slim(d):
        if "name" not in d or "version" not in d:
            return d
        return Record(
            name=d["name"],
            version=d["version"],
            build=d.get("build", ""),
            build_number=d.get("build_number", 0),
            timestamp=d.get("timestamp", 0),
            track_features=bool(d.get("track_features")),
            filename="%s/%s-%s-%s" % (
                d.get("subdir", ""), d["name"], d["version"], d.get("build", "")),
            depends=tuple(sys.intern(x) for x in d.get("depends", ())),
            constrains=tuple(sys.intern(x) for x in d.get("constrains", ())),
        )

    print("Loading %s..." % source)
    if "://" in source:
        request = urllib.request.Request(source, headers={"Accept-Encoding": "gzip"})
        with urllib.request.urlopen(request) as response:
            data = response.read()
            if response.headers.get("Content-Encoding") == "gzip":
                data = gzip.decompress(data)
        repodata = json.loads(data, object_hook=slim)
    else:
        with open(source) as f:
            repodata = json.load(f, object_hook=slim)

    records = []
    for key in ("packages", "packages.conda"):
        records.extend(repodata.get(key, {}).values())
    return records


class Converter(object):
    def __init__(self, records):
        self.records = records
        self.warnings = collections.Counter()

        names = set()
        build_specs = set()
        self.epoch_names = set()
        for record in records:
            names.add(record.name)
            if "!" in record.version:
                self.epoch_names.add(record.name)
            for spec in record.depends + record.constrains:
                name, _, build = self.split_spec(spec)
                names.add(name)
                if build not in ("", "*"):
                    build_specs.add((name, build))
                m = EPOCH_SPEC_RE.match(spec)
                if m:
                    self.epoch_names.add(m.group(1))

        self.name_map = self._map_names(names)
        self.virtual_names = set()

        # (conda name, version without trailing zeros) -> rez versions of its
        # builds, to match exact conda versions
        self.build_versions = collections.defaultdict(set)
        for record in records:
            self.build_versions[
                (record.name, strip_zeros(self.rez_version(record.name, record.version)))
            ].add(self.rez_build_version(record))

        self._index_build_specs(build_specs)

    def _index_build_specs(self, build_specs):
        """Find the builds that each build string spec, such as 'pytorch
        *=cuda*', matches, and the flags that variants declare for globs.
        """
        # conda name -> build string -> rez versions with a build of that string
        builds = collections.defaultdict(lambda: collections.defaultdict(set))
        for record in self.records:
            builds[record.name][record.build].add(self.rez_build_version(record))

        # (conda name, build spec) -> (rez versions with a matching build, flag)
        self.build_matches = {}
        # (conda name, rez version) -> [(flag, glob, matching build strings)]
        self.variant_flags = collections.defaultdict(list)
        flags = {}  # (conda name, matching build strings) -> flag

        for name, spec in sorted(build_specs):
            if name not in builds:
                continue  # not in this channel
            if "*" not in spec:
                versions = builds[name].get(spec, set())
                self.build_matches[(name, spec)] = (versions, None)
                continue

            regex = re.compile(fnmatch.translate(spec))
            matching = frozenset(b for b in builds[name] if regex.match(b))
            versions = set().union(*(builds[name][b] for b in matching))
            mixed = set()
            for build, build_versions in builds[name].items():
                if build not in matching:
                    mixed.update(build_versions & versions)

            flag = None
            if mixed:
                flag = flags.get((name, matching))
                if flag is None:
                    flag = self._flag_name(name, spec, set(flags.values()))
                    flags[(name, matching)] = flag
                    for version in mixed:
                        self.variant_flags[(name, version)].append((flag, spec, matching))
            self.build_matches[(name, spec)] = (versions, flag)

    def _flag_name(self, name, spec, taken):
        flag = "%s.build.%s" % (self.rez_name(name), re.sub(r"\W", "_", spec))
        unique, i = flag, 1
        while unique in taken:
            i += 1
            unique = "%s_%d" % (flag, i)
        return unique

    @staticmethod
    def _map_names(names):
        by_rez_name = collections.defaultdict(list)
        for name in names:
            if name.startswith("__"):
                continue
            by_rez_name[name.replace("-", "_")].append(name)

        name_map = {}
        for rez_name, conda_names in by_rez_name.items():
            for name in conda_names:
                if len(conda_names) > 1 and "-" in name:
                    name_map[name] = name.replace("-", "__")
                else:
                    name_map[name] = rez_name

        assert len(set(name_map.values())) == len(name_map)
        return name_map

    def rez_name(self, name):
        if name.startswith("__"):
            # virtual package
            self.virtual_names.add(name)
            return "." + name
        return self.name_map[name]

    def rez_version(self, name, version):
        epoch, _, version = version.lower().rpartition("!")
        version = LEADING_ZEROS_RE.sub(r"\1", version)
        if name in self.epoch_names:
            version = "%s.%s" % (epoch or "0", version)
        return version.replace("+", ".")

    def rez_build_version(self, record):
        return "%s-_%d" % (self.rez_version(record.name, record.version), record.build_number)

    def _exact(self, name, version):
        """Rez range of every build of a conda version, like conda's '==1.2'."""
        versions = self.build_versions.get((name, strip_zeros(version)))
        if not versions:
            # not in the channel; match nothing, like conda
            return VersionRange("==" + version)
        return VersionRange("|".join("==" + v for v in sorted(versions)))

    def _parse_atom(self, name, atom):
        """Convert one conda version constraint, such as '>=1.2', to a rez range."""
        if atom in ("", "*"):
            return ANY

        op, version = ATOM_RE.fullmatch(atom).groups()
        prefix = version.endswith("*")
        version = version.rstrip("*").rstrip(".")
        if not version:
            return ANY
        if "*" in version or "(" in version or ")" in version:
            raise UnsupportedSpec(atom)
        version = self.rez_version(name, version)

        if op == "=" or (prefix and op in (None, "==", "!=")):
            matching = VersionRange(version)
        else:
            matching = self._exact(name, version)

        if op in (None, "==", "="):
            return matching
        if op == "!=":
            return matching.inverse()
        if op == ">=":
            return VersionRange(strip_zeros(version) + "+")
        if op == ">":
            return VersionRange(">" + version) & matching.inverse()
        if op == "<":
            m = PRERELEASE_RE.fullmatch(version)
            if m:
                # '<4.0a0' means 'below any 4.0 pre-release', so 'below 4'.
                version = m.group(1)
            return VersionRange("<" + strip_zeros(version))
        if op == "<=":
            return VersionRange("<" + version) | matching
        if op == "~=":
            base = version.rsplit(".", 1)[0]
            return VersionRange(strip_zeros(version) + "+") & VersionRange(base)
        raise UnsupportedSpec(atom)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def split_spec(spec):
        """Split a conda match spec, such as 'python_abi 3.12.* *_cp312', into
        its conda name, version spec, and build string spec.
        """
        name, rest = SPEC_NAME_RE.fullmatch(spec.strip()).groups()
        parts = OPERATOR_SPACES_RE.sub(r"\1", rest).split()
        version = parts[0] if parts else ""
        build = parts[1] if len(parts) > 1 else ""

        simple = not any(c in version for c in ",|")
        # 'foo=1.2=build' form
        if version.startswith("=") and not version.startswith("==") \
                and simple and "=" in version[1:]:
            version, build = version[1:].split("=", 1)
        # 'foo=1.2' means 'foo 1.2.*'
        elif version.startswith("=") and not version.startswith("==") and simple:
            version = version[1:].rstrip("*") + "*"
        # 'foo >=1.2=build' and 'foo *=build' forms
        else:
            m = VERSION_BUILD_RE.fullmatch(version)
            if m:
                version, build = m.groups()

        return name, version, build

    def parse_spec(self, spec):
        """Convert a conda match spec, such as 'python >=3.10,<3.11.0a0', to
        a rez package name, version range (EMPTY if nothing matches), and the
        build flag that the spec requires, if any.
        """
        name, version, build = self.split_spec(spec)
        rez_name = self.rez_name(name)

        try:
            range_ = EMPTY
            for alternative in version.split("|"):
                part = ANY
                for atom in alternative.split(","):
                    part = intersect(part, self._parse_atom(name, atom))
                range_ = union(range_, part)
        except Exception as e:
            # don't constrain the version rather than drop the requirement
            self.warnings["unsupported spec %r (%s)" % (spec, e)] += 1
            range_ = ANY

        flag = None
        if (name, build) in self.build_matches:
            versions, flag = self.build_matches[(name, build)]
            # filter the versions rather than intersect ranges: rez intersects
            # a range of a thousand versions in about a second
            if range_ is not EMPTY:
                versions = [v for v in versions if range_.contains_version(Version(v))]
            range_ = EMPTY
            if versions:
                range_ = VersionRange("|".join("==" + v for v in sorted(versions)))

        return rez_name, range_, flag

    @functools.lru_cache(maxsize=None)
    def requirement(self, spec, weak):
        """Return the rez name, requirement string, and build flag requirement
        of a conda depends (weak=False) or constrains (weak=True) spec. Cached:
        conda-forge repeats the same specs across most builds.
        """
        name, range_, flag = self.parse_spec(spec)
        if flag:
            flag = "%s.%s-1" % ("~" if weak else "", flag)
        return name, self._format(name, range_, weak), flag

    @staticmethod
    def _format(name, range_, weak):
        """Requirement string, '' for no requirement, None if unsatisfiable."""
        if range_ is EMPTY:
            return "!" + name if weak else None
        if weak:
            if range_.is_any():
                return ""
            return "~" + str(Requirement.construct(name, range_))
        return str(Requirement.construct(name, range_))

    def build_requirements(self, rez_name, depends, constrains):
        """Return the sorted requirement strings of one conda build, or None
        if the build can never be installed.
        """
        specs = {}  # name -> [(spec, weak)]
        flags = set()
        for spec, weak in [(x, False) for x in depends] + [(x, True) for x in constrains]:
            name, _, flag = self.requirement(spec, weak)
            if name != rez_name:
                specs.setdefault(name, []).append((spec, weak))
                if flag:
                    flags.add(flag)

        result = []
        for name, items in specs.items():
            if len(items) == 1:
                req = self.requirement(*items[0])[1]
            else:
                # the same package in several specs, such as in depends and
                # constrains: intersect them
                range_ = ANY
                for spec, _ in items:
                    range_ = intersect(range_, self.parse_spec(spec)[1])
                req = self._format(name, range_, all(weak for _, weak in items))
            if req is None:
                return None
            if req:
                result.append(req)

        # a flag that is both required and constrained only needs the former
        result.extend(x for x in flags if not (x.startswith("~") and x[1:] in flags))
        return tuple(sorted(result))

    def packages(self):
        """Yield the data of each rez package, ready to be serialised."""
        groups = collections.defaultdict(list)
        for record in self.records:
            groups[(self.rez_name(record.name), self.rez_build_version(record))].append(record)

        for (rez_name, rez_version), builds in sorted(groups.items()):
            if not is_valid_package_name(rez_name):
                self.warnings["skipped invalid name %s" % rez_name] += 1
                continue
            try:
                Version(rez_version)
            except Exception:
                self.warnings["skipped invalid version %s-%s" % (rez_name, rez_version)] += 1
                continue

            # conda prefers builds without track_features
            builds.sort(key=lambda b: (b.track_features, -b.timestamp, b.filename))
            first = builds[0]
            flags = self.variant_flags.get((first.name, rez_version), [])

            variants = {}  # requirements -> conda builds
            for build in builds:
                reqs = self.build_requirements(rez_name, build.depends, build.constrains)
                if reqs is None:
                    self.warnings["skipped uninstallable build"] += 1
                    continue
                reqs += tuple(
                    ".%s-%d" % (flag, build.build in matching)
                    for flag, _, matching in flags
                )
                filenames = variants.setdefault(reqs, [])
                if build.filename not in filenames:  # .tar.bz2 and .conda copies
                    filenames.append(build.filename)

            if not variants:
                continue

            common = set.intersection(*(set(v) for v in variants))
            data = {
                "name": rez_name,
                "version": rez_version,
                "requires": sorted(common),
                "conda_name": first.name,
                "conda_version": first.version,
                "conda_build_number": first.build_number,
                "conda_builds": list(variants.values()),
            }
            if flags:
                data["conda_build_flags"] = dict((flag, spec) for flag, spec, _ in flags)
            if len(variants) > 1:
                data["variants"] = [sorted(set(v) - common) for v in variants]
                data["hashed_variants"] = True
            # conda timestamps are in milliseconds, rez's in seconds
            timestamp = max(b.timestamp for b in builds)
            if timestamp:
                data["timestamp"] = timestamp // 1000 if timestamp > 1e11 else timestamp
            if not data["requires"]:
                del data["requires"]
            yield data


def write_package(packages_dir, data):
    """Write a package.py. Rez's dump_package_data validates each package
    against its schema, which takes most of the conversion time, so the data
    is written directly and a sample is validated at the end instead.
    """
    pkg_dir = os.path.join(packages_dir, data["name"], data["version"])
    os.makedirs(pkg_dir)
    with open(os.path.join(pkg_dir, "package.py"), "w") as f:
        f.write("# -*- coding: utf-8 -*-\n\n")
        for key, value in data.items():
            f.write("%s = %s\n\n" % (key, pprint.pformat(value)))


def validate_packages(packages_dir, packages):
    """Load packages through rez, raising if any is invalid."""
    for name, version in packages:
        package = get_package(name, version, paths=[packages_dir])
        package.validate_data()
        for variant in package.iter_variants():
            variant.validate_data()


def write_rezconfig(path, virtual, required_virtual_names):
    implicit = []
    for item in virtual:
        name, _, version = item.partition("=")
        implicit.append("." + name + ("==" + version if version else ""))

    provided = set(x.partition("=")[0] for x in virtual)
    for name in sorted(required_virtual_names - provided):
        implicit.append("!." + name)

    with open(path, "w") as f:
        f.write(
            "# Generated by conda_channel_to_rez_repo_metadata.py\n"
            "import os\n\n"
            "packages_path = [os.path.join(os.path.dirname(__file__), 'packages')]\n\n"
            "# Conda virtual packages, as ephemerals. Virtual packages the host does\n"
            "# not have are conflicts, so packages that need them cannot resolve.\n"
            "implicit_packages = %s\n" % json.dumps(implicit, indent=4)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("output", help="Directory to create the rez repository in")
    parser.add_argument(
        "--repodata", action="append", metavar="PATH_OR_URL",
        help="repodata.json file or URL; repeat to merge subdirs "
        "(default: conda-forge linux-64 and noarch)")
    parser.add_argument(
        "--virtual", action="append", metavar="NAME[=VERSION]",
        help="Virtual package the host provides, such as __cuda=12.4; repeat "
        "for each (default: %s)" % " ".join(DEFAULT_VIRTUAL))
    opts = parser.parse_args()

    packages_dir = os.path.join(opts.output, "packages")
    if os.path.exists(packages_dir) and os.listdir(packages_dir):
        parser.error("%s is not empty" % packages_dir)

    records = []
    for source in opts.repodata or DEFAULT_REPODATA:
        records.extend(load_repodata(source))
    print("Loaded %d conda builds" % len(records))

    converter = Converter(records)
    start = time.time()
    count = 0
    sample = []
    for data in converter.packages():
        write_package(packages_dir, data)
        count += 1
        if count % 100 == 0:
            sample.append((data["name"], data["version"]))
        if count % 10000 == 0:
            print("Wrote %d packages (%ds)" % (count, time.time() - start))

    print("Validating %d packages with rez..." % len(sample))
    validate_packages(packages_dir, sample)

    write_rezconfig(
        os.path.join(opts.output, "rezconfig.py"),
        opts.virtual or DEFAULT_VIRTUAL,
        converter.virtual_names,
    )

    for message, n in sorted(converter.warnings.items(), key=lambda x: -x[1]):
        print("warning: %s (x%d)" % (message, n))
    print("Wrote %d packages to %s" % (count, packages_dir))


if __name__ == "__main__":
    main()
