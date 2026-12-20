"""Reproduce Table 1 using only the Python standard library."""
import argparse
import csv
import itertools
import statistics
import sys
from pathlib import Path

REF = Path(__file__).resolve().parent / "reference"
SEEDS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10)
DATASETS = {"cifar10": "CIFAR-10", "mnist": "MNIST", "imagenet100": "ImageNet-100"}
GROUPS = ("baseline", "pretrained")


def rows(root):
    if root is None:
        with (REF / "epochs.csv").open() as f:
            for r in csv.DictReader(f):
                yield (r["dataset"], int(r["seed"]), r["condition"],
                       int(r["epoch"]), float(r["top1_percent"]))
    else:
        for ds, name in DATASETS.items():
            for seed, group in itertools.product(SEEDS, GROUPS):
                with (root / f"seed_{seed}" / ds / (group + ".csv")).open() as f:
                    for r in csv.DictReader(f):
                        yield name, seed, group, int(r["epoch"]), float(r["test_acc"]) * 100


def load(source):
    runs = {key: {} for key in itertools.product(DATASETS.values(), SEEDS, GROUPS)}
    for name, seed, group, epoch, value in source:
        key = name, seed, group
        if key not in runs or epoch in runs[key] or not 0 <= value <= 100:
            raise ValueError(f"Unexpected, duplicate or invalid observation: {key}, {epoch}")
        runs[key][epoch] = value
    for key, run in runs.items():
        if set(run) != set(range(1, 101)):
            raise ValueError(f"Expected epochs 1 to 100 for {key}")
    return runs


def early(run):
    return sum((run[i] + run[i + 1]) / 2 for i in range(1, 10)) / 9


def exact(diffs):
    threshold = abs(sum(diffs)) - 1e-8
    return sum(abs(sum(x * s for x, s in zip(diffs, signs))) >= threshold
               for signs in itertools.product((-1, 1), repeat=len(diffs))) / 2**len(diffs)


def holm(p):
    adjusted = [0.] * len(p)
    prev = 0.
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        prev = adjusted[i] = min(1., max(prev, (len(p) - rank) * p[i]))
    return adjusted


def summary(runs):
    for metric, fn in [("early_nAULC", early), ("peak_top1", lambda x: max(x.values()))]:
        block = []
        for ds in DATASETS.values():
            a, b = [[fn(runs[ds, s, g]) for s in SEEDS] for g in GROUPS]
            diff = [round(y - x, 10) for x, y in zip(a, b)]
            block.append([metric, ds, statistics.mean(a), statistics.stdev(a),
                          statistics.mean(b), statistics.stdev(b), statistics.mean(diff),
                          exact(diff)])
        for line, adj in zip(block, holm([r[-1] for r in block])):
            yield line + [adj]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Use a complete rerun instead of archived scores")
    out = csv.writer(sys.stdout, lineterminator="\n")
    result = load(rows(parser.parse_args().runs))
    out.writerow("metric dataset random_mean random_sd dlgn_mean dlgn_sd delta_pp p_exact p_holm".split())
    for row in summary(result):
        out.writerow(row[:2] + [round(x, 10) for x in row[2:]])
