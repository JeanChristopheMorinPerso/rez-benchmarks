# rez-benchmarks

Scripts to benchmark rez's solver on a large, realistic package repository:
conda-forge, converted into rez package definitions.

## Requirements

- Python 3.7 or later, with rez importable. The scripts benchmark whichever rez
  they import, so point `PYTHONPATH` at a rez checkout's `src` directory to
  benchmark that checkout.
- Solving a converted conda repository needs rez to accept ephemerals in weak
  and conflict requests (`~.foo`, `!.foo`). That fix is on the
  [fix-ephemeral-weak-conflict-requests](https://github.com/JeanChristopheMorinPerso/rez/tree/fix-ephemeral-weak-conflict-requests)
  branch and not yet in a rez release. Without it, solves of packages that
  need a conda virtual package end with `error`.
- About 2 GB of memory per solver process on conda-forge, and a few GB to
  convert it.

## 1. Convert a conda channel

```sh
python scripts/conda_channel_to_rez_repo_metadata.py /data/conda-forge-rez
```

This converts conda-forge's linux-64 and noarch repodata into
`/data/conda-forge-rez/packages` (about 640,000 packages), and writes
`/data/conda-forge-rez/rezconfig.py` with the repository's implicit packages.
Pass `--repodata` to convert another channel, such as Anaconda's much smaller
`https://repo.anaconda.com/pkgs/main/linux-64/repodata.json` and
`.../noarch/repodata.json`.

## 2. Solve variants

```sh
# 100 random package versions, one random variant of each
python scripts/solve_variants.py /data/conda-forge-rez main.jsonl --sample 100 --seed 42

# The same variants with another rez
PYTHONPATH=~/rez/src python scripts/solve_variants.py /data/conda-forge-rez branch.jsonl --variants main.jsonl
```

Each solve requests one variant on its own, so it succeeds only if that variant
can be resolved. Without `--sample` or `--variants`, the script solves every
variant of every package, which takes CPU-days on conda-forge. Results are
appended to the output file, so an interrupted run resumes where it stopped.

Solves time out after 60 seconds by default (`--timeout`). Use `--max-steps`
instead when you compare outcomes rather than speed, since a step limit gives
the same result on any machine. Run one rez at a time, because solves running
side by side slow each other down.

## 3. Compare results

```sh
python scripts/compare_solves.py main.jsonl branch.jsonl
```

This prints a Markdown table of how many solves reach the same outcome, resolve
and number of solver steps, and how their time and peak memory change, followed
by every variant whose outcome differs.

## Samples

`samples/` holds the variants used for earlier benchmarks, from a conda-forge
conversion made in December 2026. Pass one to `--variants`. Packages that
conda-forge has removed since then are reported as `missing`.
