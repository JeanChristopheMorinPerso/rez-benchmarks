# SPDX-License-Identifier: Apache-2.0
# Copyright Contributors to the Rez Project


"""
Solve the variants of a rez repository, one at a time, and record each outcome.

Each solve requests ``name==version`` plus the variant's requirements and the
repository's implicit packages, so it succeeds only if that variant can be
resolved. Use it on a repository made by conda_channel_to_rez_repo_metadata.py
to benchmark rez's solver on a large, realistic corpus, or to check that two
rez versions resolve the same way.

Usage:

    # Every variant of every package (this takes CPU-days on conda-forge)
    python solve_variants.py REPO_DIR results.jsonl

    # 100 random package versions, one random variant of each
    python solve_variants.py REPO_DIR sample.jsonl --sample 100 --seed 42

    # The same variants as an earlier run, with another rez
    PYTHONPATH=/path/to/other/rez/src python solve_variants.py REPO_DIR other.jsonl --variants sample.jsonl

REPO_DIR is the converter's output directory, holding packages/ and
rezconfig.py. The rez that is imported is the one benchmarked.

Each line of the output is a JSON object with the variant (name, version,
variant index, or null for a package without variants), its status (solved,
failed, timeout, max steps, missing or error), the solver's step and failure
counts, the resolved packages, the time taken and the worker's peak RSS.
Results are appended, so an interrupted run resumes where it stopped.

A solver worker caches the packages it loads and can grow to about 2 GB, so
workers are restarted every --max-tasks package versions; pick --jobs to fit
memory.
"""
import argparse
import functools
import json
import multiprocessing
import os
import random
import sys
import time

try:
    import resource
except ImportError:  # Windows
    resource = None


def load_variants(packages_dir, name, version):
    """Return a package's variants, or None if it has none. Raise
    FileNotFoundError if the package is not in the repository."""
    g = {}
    with open(os.path.join(packages_dir, name, version, "package.py")) as f:
        exec(f.read(), g)
    return g.get("variants")


def peak_rss_mb():
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes
    return rss // (1024 * 1024) if sys.platform == "darwin" else rss // 1024


def solve_one(name, version, index, requires, packages_dir, implicit, timeout, max_steps):
    from rez.solver import Solver, SolverCallbackReturn
    from rez.version import Requirement

    start = time.time()

    def callback(state):
        if timeout and time.time() - start > timeout:
            return SolverCallbackReturn.abort, "timeout"
        if max_steps and state.num_solves >= max_steps:
            return SolverCallbackReturn.abort, "max steps"
        return SolverCallbackReturn.keep_going, ""

    requests = ["%s==%s" % (name, version)] + list(requires) + list(implicit)
    result = {"name": name, "version": version, "variant": index}
    try:
        solver = Solver([Requirement(x) for x in requests], [packages_dir],
                        callback=callback, verbosity=0)
        solver.solve()
        result["status"] = solver.abort_reason or solver.status.name
        result["num_solves"] = solver.num_solves
        result["num_fails"] = solver.num_fails
        if solver.status.name == "solved":
            result["resolve"] = [str(v) for v in solver.resolved_packages]
        elif solver.status.name == "failed":
            result["reason"] = str(solver.failure_reason())[:500]
    except Exception as e:
        result["status"] = "error"
        result["reason"] = ("%s: %s" % (type(e).__name__, e))[:500]
    result["time"] = round(time.time() - start, 3)
    result["worker_max_rss_mb"] = peak_rss_mb()
    return result


def solve_package(job, packages_dir, implicit, timeout, max_steps):
    """Solve the given variant of a package version, or all of them if the
    variant is "all". Return a list of results."""
    name, version, index = job
    try:
        variants = load_variants(packages_dir, name, version)
    except FileNotFoundError:
        return [{"name": name, "version": version, "variant": index, "status": "missing"}]

    if index != "all":
        indexes = [index]
    elif variants:
        indexes = range(len(variants))
    else:
        indexes = [None]
    return [
        solve_one(name, version, i, variants[i] if i is not None else [],
                  packages_dir, implicit, timeout, max_steps)
        for i in indexes
    ]


def list_versions(packages_dir):
    return [
        (name, version)
        for name in sorted(os.listdir(packages_dir))
        for version in sorted(os.listdir(os.path.join(packages_dir, name)))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("repo", help="Repository directory, holding packages/ and rezconfig.py")
    parser.add_argument("results", help="JSONL file to append results to")
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--sample", type=int, metavar="N",
        help="Solve N random package versions, one random variant of each")
    select.add_argument(
        "--variants", metavar="JSONL",
        help="Solve the variants listed in a JSONL file with name, version and "
        "variant keys, such as the results of an earlier run")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for --sample (default: 0)")
    parser.add_argument("--jobs", type=int, default=1, help="Solver processes (default: 1)")
    parser.add_argument(
        "--timeout", type=float, default=60,
        help="Abort a solve after this many seconds; 0 for none (default: 60)")
    parser.add_argument(
        "--max-steps", type=int, default=0,
        help="Abort a solve after this many solver steps, which, unlike a "
        "timeout, gives the same outcome on any machine; 0 for none (default: 0)")
    parser.add_argument(
        "--max-tasks", type=int, default=50,
        help="Restart workers after this many package versions, to bound the "
        "memory rez's package cache uses (default: 50)")
    opts = parser.parse_args()

    packages_dir = os.path.abspath(os.path.join(opts.repo, "packages"))
    config_file = os.path.abspath(os.path.join(opts.repo, "rezconfig.py"))
    if not os.path.isdir(packages_dir) or not os.path.isfile(config_file):
        parser.error("%s does not hold packages/ and rezconfig.py" % opts.repo)

    # Workers inherit the environment, so they see the same config
    os.environ["REZ_CONFIG_FILE"] = config_file
    import rez
    from rez.config import config
    implicit = list(config.implicit_packages)
    print("Using rez %s from %s" % (rez.__version__, os.path.dirname(rez.__file__)), flush=True)

    if opts.variants:
        with open(opts.variants) as f:
            jobs = [(r["name"], r["version"], r["variant"]) for r in map(json.loads, f)]
    elif opts.sample:
        rng = random.Random(opts.seed)
        jobs = []
        for name, version in rng.sample(list_versions(packages_dir), opts.sample):
            variants = load_variants(packages_dir, name, version)
            jobs.append((name, version, rng.randrange(len(variants)) if variants else None))
    else:
        jobs = [(name, version, "all") for name, version in list_versions(packages_dir)]
        # Solve in random order, so a partial run is a representative sample
        random.Random(opts.seed).shuffle(jobs)

    done = set()
    if os.path.exists(opts.results):
        with open(opts.results) as f:
            for r in map(json.loads, f):
                done.add((r["name"], r["version"], r["variant"]))
                done.add((r["name"], r["version"], "all"))
    todo = [job for job in jobs if job not in done]
    print("%d of %d jobs already done, %d to go" % (len(jobs) - len(todo), len(jobs), len(todo)), flush=True)

    worker = functools.partial(
        solve_package, packages_dir=packages_dir, implicit=implicit,
        timeout=opts.timeout, max_steps=opts.max_steps)
    start = time.time()
    with open(opts.results, "a") as out, multiprocessing.Pool(opts.jobs, maxtasksperchild=opts.max_tasks) as pool:
        for i, results in enumerate(pool.imap_unordered(worker, todo)):
            for result in results:
                out.write(json.dumps(result) + "\n")
            out.flush()
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                elapsed = time.time() - start
                print("%d/%d done (%ds, ~%.1fh left)" % (
                    i + 1, len(todo), elapsed,
                    elapsed / (i + 1) * (len(todo) - i - 1) / 3600), flush=True)


if __name__ == "__main__":
    main()
