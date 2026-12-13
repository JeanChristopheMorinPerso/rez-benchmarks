# SPDX-License-Identifier: Apache-2.0
# Copyright Contributors to the Rez Project


"""
Compare two or more solve_variants.py result files of the same variants.

Prints a Markdown table comparing each file with the first: whether solves
reach the same outcome and resolve, the solver steps they take, their time and
peak memory. Only variants present in both files are compared.

Usage:

    python compare_solves.py main.jsonl branch.jsonl [more.jsonl ...]
"""
import argparse
import json
import os

FINISHED = ("solved", "failed")


def load(path):
    with open(path) as f:
        return {(r["name"], r["version"], r["variant"]): r for r in map(json.loads, f)}


def ratio(a, b):
    return "%.2f×" % (a / b) if b else "n/a"


def compare(old, new):
    """Return the table rows comparing new with old, as {row: cell}."""
    keys = [k for k in old if k in new]
    both = [k for k in keys if old[k]["status"] in FINISHED and new[k]["status"] in FINISHED]
    solved = [k for k in keys if old[k]["status"] == new[k]["status"] == "solved"]
    slow = [k for k in both if old[k]["time"] > 1]
    aborted = [k for k in keys if old[k]["status"] == new[k]["status"] in ("timeout", "max steps")]

    def total(rows, ks, field="time"):
        return sum(rows[k][field] for k in ks)

    def rss(rows):
        values = [rows[k].get("worker_max_rss_mb") for k in keys]
        values = [v for v in values if v is not None]
        return "%d MB" % max(values) if values else "n/a"

    changed = [
        "%s-%s[%s]: %s → %s" % (k[0], k[1], k[2], old[k]["status"], new[k]["status"])
        for k in keys if old[k]["status"] != new[k]["status"]
    ]
    changed += [
        "%s-%s[%s]: different resolve" % k
        for k in solved if old[k].get("resolve") != new[k].get("resolve")
    ]
    return {
        "Variants compared": str(len(keys)),
        "Same outcome": "%d/%d" % (sum(old[k]["status"] == new[k]["status"] for k in keys), len(keys)),
        "Same resolve, when both solved": "%d/%d" % (
            sum(old[k].get("resolve") == new[k].get("resolve") for k in solved), len(solved)),
        "Same solver steps, when both finished": "%d/%d" % (
            sum(old[k]["num_solves"] == new[k]["num_solves"] for k in both), len(both)),
        "Time on finished solves": "%.1f s → %.1f s (%s speedup)" % (
            total(old, both), total(new, both), ratio(total(old, both), total(new, both))),
        "Finished solves over 1 s": "%d, %.1f s → %.1f s (%s speedup)" % (
            len(slow), total(old, slow), total(new, slow), ratio(total(old, slow), total(new, slow))),
        "Steps done by solves aborted in both": "%d solves, %s the steps" % (
            len(aborted), ratio(total(new, aborted, "num_solves"), total(old, aborted, "num_solves"))),
        "Total time, aborted solves included": "%.0f s → %.0f s" % (total(old, keys), total(new, keys)),
        "Peak worker RSS": "%s → %s" % (rss(old), rss(new)),
    }, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("baseline", help="Result file to compare the others with")
    parser.add_argument("others", nargs="+", help="Result files to compare with the baseline")
    opts = parser.parse_args()

    baseline = load(opts.baseline)
    names = [os.path.basename(p) for p in opts.others]
    columns = []
    for path in opts.others:
        columns.append(compare(baseline, load(path)))

    print("| vs %s | %s |" % (os.path.basename(opts.baseline), " | ".join(names)))
    print("|---|" + "---|" * len(names))
    for row in columns[0][0]:
        print("| %s | %s |" % (row, " | ".join(rows[row] for rows, _ in columns)))

    for name, (_, changed) in zip(names, columns):
        if changed:
            print("\nOutcomes that differ in %s:\n" % name)
            for line in changed:
                print("- " + line)


if __name__ == "__main__":
    main()
