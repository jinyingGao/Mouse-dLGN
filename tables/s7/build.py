"""Export S7 pathway weights from the released SONATA edge type tables."""
import argparse
import csv
import re
from pathlib import Path

NETWORK = Path(__file__).resolve().parents[2] / "networks/full_scale"
TARGETS = dict(zip(
    [1100, 1000, 1200, 2000, 2100, 2200, 2300, 2400, 2500],
    ["X-like", "Y-like", "W-like", "P1 default", "P1 smaller", "P1 bigger",
     "P2 default", "P2 smaller", "P2 bigger"],
))


def read_edges(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream, delimiter=" ", skipinitialspace=True):
            target = re.fullmatch(r"node_type_id=='(\d+)'", row["target_query"])
            if target is None:
                raise ValueError(row["target_query"])
            yield int(target[1]), row, 1000 * float(row["syn_weight"])


def build(network, output):
    retinal = {target: weight for target, _, weight in read_edges(network / "rgc_lgn_edge_types.csv")}
    if retinal.keys() != TARGETS.keys():
        raise ValueError("Unexpected retinal target types")
    inhibitory = {}
    for target, row, weight in read_edges(network / "lgn_lgn_edge_types.csv"):
        pathway = "IN axon" if "axonal" in row["source_sections"] else "IN dendrite"
        group = "RC" if target < 2000 else "IN"
        inhibitory.setdefault((pathway, group), set()).add(weight)
    rows = [("RGC", name, retinal[target]) for target, name in TARGETS.items()]
    for group in ("RC", "IN"):
        for pathway in ("IN axon", "IN dendrite"):
            weight, = inhibitory[pathway, group]
            rows.append((pathway, group, weight))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "S7_Table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["presynaptic_pathway", "postsynaptic_population", "w_max_nS"])
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--network", type=Path, default=NETWORK)
    args = parser.parse_args()
    build(args.network, args.output)
