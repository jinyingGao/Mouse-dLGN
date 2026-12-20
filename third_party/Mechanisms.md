# NEURON mechanism sources

The model uses 12 NMODL files. The repository includes `vecevent.mod`
from BMTK 1.1.2 under the [Allen Institute BSD license](BMTK-LICENSE.txt).
The setup script obtains the other 11 files directly from ModelDB.
The project license does not cover these external sources.

| Source | Mechanisms | Local preparation |
|---|---|---|
| [Iavarone et al. (2019), ModelDB 251881](https://modeldb.science/251881) | SK_E2, TC_HH, TC_ITGHK_Des98, TC_Ih_Bud97, TC_Nap_Et2, TC_cadecay, TC_iA, TC_iL | Original MOD files |
| [Halnes et al. (2011), ModelDB 140249](https://modeldb.science/140249) | Ican, iahp, it2 | Convert CRLF to LF and add THREADSAFE in the NEURON block |

## Online installation

From the project root, run the preparation command once before compilation.

```bash
python components/mechanisms/prepare.py
(cd components/mechanisms && nrnivmodl modfiles)
```

The script checks the final files against [SHA-256 digests](../components/mechanisms/sources.sha256).
It skips matching files and stops if an existing file differs. Move edited files
to a separate directory before restoring the reference version.

## Offline installation

Download [140249.zip](https://modeldb.science/download/140249) and
[251881.zip](https://modeldb.science/download/251881) on a connected machine.
Transfer both ZIP files to the same directory outside the repository, using
the filenames shown here. On the compute host, run

```bash
python components/mechanisms/prepare.py --archives /path/to/archives
(cd components/mechanisms && nrnivmodl modfiles)
```

On a shared filesystem, prepare and compile once before starting MPI jobs.
