"""Run both calibration stages on the reduced single-process network."""

from pathlib import Path
import argparse, json
import pandas as pd
from .stage1_feedforward.calibrate import select
from .stage2_joint.optimize import search, history
from .simulate import build


def calibrate(run, folder):
    tables = []

    def evaluate(rc, in_gains, label):
        gains = dict(
            RGC_to_RC=rc,
            RGC_to_IN=1.0,
            axon_to_RC=0.0,
            axon_to_IN=0.0,
            dend_to_RC=0.0,
            dend_to_IN=0.0,
            **in_gains,
        )
        tables.append(run(label, gains).assign(candidate=label))

    for gain in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 4.0, 8.0):
        rc = gain if gain in (0.5, 2.0, 4.0) else 1.0
        evaluate(
            rc,
            {f"RGC_to_IN_{t}": gain for t in range(2000, 2600, 100)},
            f"RC{rc:g}_IN{gain:g}",
        )
    # Choose subtype drive before adding the dedicated RC scan.
    initial = pd.concat(tables)
    fixed = select(initial, in_only=True)
    for rc in (1.2, 1.5):
        evaluate(rc, fixed, f"RC{rc:g}_fixed_IN")
    rates = pd.concat(tables)
    rates.to_csv(folder / "candidate_rates.csv", index=False)
    chosen = select(rates)
    (folder / "selected_gains.json").write_text(json.dumps(chosen, indent=2))
    best = search(run, chosen)
    pd.DataFrame(history).to_csv(folder / "candidate_scores.csv", index=False)
    (folder / "best.json").write_text(json.dumps(best, indent=2))
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mechanisms", type=Path)
    args = p.parse_args()
    if args.threads < 1:
        p.error("Positive thread count required")
    args.output.mkdir(parents=True)
    print(
        calibrate(
            build(args.output.resolve(), args.threads, args.mechanisms), args.output
        )
    )
