"""Install the paper's 11 ModelDB mechanisms and verify all 12 MOD files."""
import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "modfiles"


def verify(name, data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected contents for {name}. Check the source version or move local edits aside.")


def archive(model, folder):
    if folder:
        return ZipFile(folder / f"{model}.zip")
    url = f"https://modeldb.science/download/{model}"
    print(f"Downloading {url}", flush=True)
    with urlopen(url, timeout=60) as response:
        return ZipFile(io.BytesIO(response.read()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Offline directory containing 140249.zip and 251881.zip")
    args = parser.parse_args()
    pending = {}
    for line in (ROOT / "sources.sha256").read_text().splitlines():
        digest, name = line.split()
        path = DEST / name
        if path.exists() or name == "vecevent.mod":
            verify(name, path.read_bytes(), digest)
        else:
            model = 140249 if name in {"Ican.mod", "iahp.mod", "it2.mod"} else 251881
            pending.setdefault(model, {})[name] = digest

    ready = {}
    for model, files in pending.items():
        with archive(model, args.archives) as z:
            for name, digest in files.items():
                matches = [p for p in z.namelist() if p.split("/")[-1] == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {name} in ModelDB {model}")
                data = z.read(matches[0])
                if model == 140249:
                    data = data.replace(b"\r\n", b"\n").replace(
                        b"NEURON {\n", b"NEURON {\nTHREADSAFE\n", 1
                    )
                verify(name, data, digest)
                ready[name] = data

    for name, data in ready.items():
        with (DEST / name).open("xb") as stream:
            stream.write(data)
    print(f"Installed {len(ready)} files. Verified all 12 mechanisms.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile) as exc:
        raise SystemExit(f"Mechanism setup failed: {exc}\nSee third_party/Mechanisms.md for offline setup.")
