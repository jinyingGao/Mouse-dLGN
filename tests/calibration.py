"""Check both stages using archived rates without running the large simulation."""

from optimization.synaptic.run import calibrate
from optimization.synaptic.simulate import D, F, extract
import pandas as pd, numpy as np, tempfile, json
from pathlib import Path


def test():
    feed = pd.read_csv(D / "stage1_feedforward/candidate_rates.csv")
    joint = pd.read_csv(D / "stage2_joint/rates.csv")

    def read(name, gains):
        t = joint if name.startswith("g") else feed
        return t[t.candidate == name].copy()

    with tempfile.TemporaryDirectory() as tmp:
        best = calibrate(read, Path(tmp))
        assert best["candidate"] == "g2_member_4"
        scores = (
            pd.read_csv(Path(tmp) / "candidate_scores.csv")
            .set_index("candidate")
            .sort_index()
        )
        ref = (
            pd.read_csv(D / "stage2_joint/candidate_scores.csv")
            .set_index("candidate")
            .sort_index()
        )
        np.testing.assert_allclose(scores[ref.columns], ref, rtol=0, atol=1e-14)
        print("PASS: both stages and all candidate scores")


if __name__ == "__main__":
    test()
