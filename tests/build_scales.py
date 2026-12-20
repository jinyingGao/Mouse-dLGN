"""Round-trip all 27 pathway scales through a small BMTK network."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from bmtk.builder import NetworkBuilder
from network_builder import build_network as builder
from network_builder.freeze import convert


def one_contact(sources, target, **kwargs):
    return [1] * len(sources)


def main():
    lgn = NetworkBuilder("lgn")
    rgc = NetworkBuilder("rgc")
    for typ in (1000, 1100, 1200, 2000, 2100, 2200, 2300, 2400, 2500):
        lgn.add_nodes(
            N=1,
            node_type_id=typ,
            pop_name="interneuron" if typ >= 2000 else "relaycell",
        )
    rgc.add_nodes(N=1, pop_name="rgc", model_type="virtual")
    with TemporaryDirectory() as work:
        root = Path(work)
        with patch.multiple(
            builder, connect_cells=one_contact, select_rgc_sources=one_contact
        ):
            builder.add_edges_lgn(lgn)
            lgn.build()
            lgn.save(str(root))
            builder.add_rgc_lgn_edges(lgn, rgc)
            rgc.build()
            rgc.save(str(root))
        dest = root / "frozen"
        dest.mkdir()
        (dest / "lgn_nodes.h5").symlink_to(root / "lgn_nodes.h5")
        for name in ["lgn", "rgc"]:
            convert(root, dest, name)

            def read(folder):
                with (folder / (name + "_lgn_edge_types.csv")).open() as f:
                    return sorted(
                        (
                            row["target_query"],
                            row.get("source_sections", "RGC"),
                            float(row["syn_weight"]),
                            float(row["delay"]),
                        )
                        for row in csv.DictReader(f, delimiter=" ")
                    )

            actual = read(dest)
            expected = read(Path("networks/full_scale"))
            assert len(actual) == len(expected)
            assert actual == expected, (actual[0], expected[0])
        print("PASS: scales and delays match the paper network")


if __name__ == "__main__":
    main()
