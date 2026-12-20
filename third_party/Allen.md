# Allen Brain Observatory data

The experimental comparisons use mouse LGd recordings from the Allen Institute
for Brain Science, [Allen Brain Observatory – Visual Coding, Neuropixels](https://registry.opendata.aws/allen-brain-observatory/).
See Siegle et al. (2021), [Survey of spiking in the mouse visual system reveals functional hierarchy](https://doi.org/10.1038/s41586-020-03171-x).

The [Allen Institute Terms of Use](https://alleninstitute.org/legal/terms-of-use)
and [Citation Policy](https://alleninstitute.org/legal/citation-policy) apply to
Allen content. The terms allow distribution for research or other noncommercial
purposes and require written permission for commercial redistribution.
The software license does not grant additional rights to the data.

## Processed recordings and analysis outputs

| Input | Contents |
|---|---|
| [Figure 4](../figures/figure4/README.md) and [S5](../figures/s5/README.md) | Flash counts, condition rates and selectivity comparisons. Cohorts vary by analysis. |
| [Figure 5](../figures/figure5/README.md) | Natural scene counts for 899 units, 118 images and 50 repeats, with session and unit IDs. |
| [S7](../figures/s7/README.md) and [synaptic calibration](../optimization/synaptic/README.md) | Flash rate resamples, split assignments and aggregate training rates. |
| [S8–S11](../figures/s8_s11/README.md) | Response distributions and summary statistics. |
| [S12](../figures/s12/README.md) | Held-out decoding results by session, draw and fold. |

Figure 5, S7 and S12 use the following Visual Coding Neuropixels session IDs.
Unit sets and inclusion criteria are analysis-specific.

```text
715093703 719161530 743475441 744228101 746083955
750332458 750749662 751348571 754312389 754829445
755434585 756029989 757216464 757970808 759883607
760345702 761418226 763673393 791319847 799864342
```

## Natural scene images

Figure 5C displays regions of scenes 021, 057, 072 and 113 from the
[Allen Brain Observatory Natural Scenes stimulus](https://observatory.brain-map.org/visualcoding/stimulus/natural_scenes).
The collection draws on the Berkeley Segmentation Dataset, the van Hateren
Natural Image Dataset and the McGill Calibrated Colour Image Database.
Image rights are separate from the analysis code. The numerical analyses
use spike counts and do not require the image pixels.

The local identifiers start at zero. The Allen viewer numbers images from one.
The source credits follow the viewer's [image credit lookup](https://observatory.brain-map.org/visualcoding/assets/manifests/stimulus_manifest-94dd81dedf93fce70f95d2fbe3183e90004424a4d8758a85882da8a241e613a1.js).

| Local scene | Allen viewer | Collection |
|---|---:|---|
| 021 | 22 | [Berkeley Segmentation Dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/segbench/) |
| 057 | 58 | Berkeley Segmentation Dataset |
| 072 | 73 | van Hateren Natural Image Dataset |
| 113 | 114 | [McGill Calibrated Colour Image Database](https://pirsquared.org/research/mcgilldb/welcome.html) |
