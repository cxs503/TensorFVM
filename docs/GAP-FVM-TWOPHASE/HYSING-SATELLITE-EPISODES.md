# Terminal Hysing satellite histories

On each side of the box, take the final uninterrupted sequence of samples with one detached numerical gas loop. A sample with zero or multiple such loops ends the sequence. Each area is divided by the original terminal TP2D satellite polygon area on the same side. The table gives the first time of the final sequence, its initial, largest and final areas, and its total centroid displacement. A dash indicates that the terminal sample has no unique detached loop on that side. The benchmark supplies a terminal shape and no earlier per-satellite area history. [Original contours](HYSING-FEATFLOW.md) · [Sample summaries](artifacts/leg_hysing/satellite_terminal_episodes.json)

| Cells per diameter | Face velocity | Sampling (Hz) | Side | Start (s) | Start area (%) | Peak area (%) | End area (%) | Δx (mm) | Δy (mm) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | centre | 40 | left | 2.822 | 208.254 | 210.143 | 172.599 | 1.720 | -15.516 |
| 16 | centre | 40 | right | 2.822 | 209.184 | 211.082 | 173.370 | -1.720 | -15.516 |
| 16 | affine | 40 | left | 2.293 | 97.155 | 108.436 | 90.431 | 0.444 | -9.414 |
| 16 | affine | 40 | right | 2.293 | 97.589 | 108.920 | 90.835 | -0.444 | -9.414 |
| 32 | centre | 40 | left | 2.808 | 35.349 | 35.349 | 26.583 | 18.798 | -4.370 |
| 32 | centre | 40 | right | 2.632 | 12.033 | 36.836 | 28.795 | -30.798 | -11.856 |
| 32 | affine | 40 | left | — | — | — | — | — | — |
| 32 | affine | 40 | right | — | — | — | — | — | — |
| 64 | centre | 40 | left | 2.827 | 21.378 | 25.681 | 25.681 | 11.267 | -10.688 |
| 64 | centre | 40 | right | 2.827 | 21.145 | 27.361 | 23.998 | -10.381 | -13.034 |
| 64 | affine | 40 | left | 2.777 | 9.607 | 15.956 | 13.448 | 15.151 | -16.843 |
| 64 | affine | 40 | right | 2.926 | 7.833 | 10.148 | 10.148 | -4.849 | -4.835 |
| 16 | centre | 80 | left | 2.799 | 205.051 | 210.143 | 172.599 | 1.556 | -17.202 |
| 16 | centre | 80 | right | 2.799 | 205.967 | 211.082 | 173.370 | -1.556 | -17.202 |
| 32 | centre | 80 | left | 2.790 | 36.901 | 36.901 | 26.583 | 21.491 | -6.103 |
| 32 | centre | 80 | right | 2.658 | 30.096 | 37.433 | 28.795 | -34.409 | -14.990 |
| 64 | centre | 80 | left | 2.814 | 19.329 | 25.681 | 25.681 | 10.980 | -11.702 |
| 64 | centre | 80 | right | 2.814 | 19.937 | 27.861 | 23.998 | -9.986 | -13.942 |

At 64 cells in the face-centre arm, a detached loop first appears on either side at the 2.152 s sample. At 40 Hz the final unique sequence on both sides begins at 2.827 s. The left area increases from 21.38% to 25.68% of the reference satellite area. The right area increases from 21.15% to a peak of 27.36% and ends at 24.00%. These satellites are already small at the beginning of that sequence. Over its last 0.173 s the centroids descend another 10.69 and 13.03 mm, respectively. At 80 Hz the sequence starts at 2.814 s with 19.33% and 19.94% of terminal reference area. The terminal areas agree at both sampling rates. Earlier fragmentation and merging prevent this sequence from measuring a full material trajectory.

## Reproduction

Use the flow histories from the [satellite motion driver](HYSING-SATELLITE-MOTION.md).

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/verify_hysing_satellite_motion.py "$FEATFLOW" --cpd 64 > /tmp/hysing-motion.json
python scripts/verify_hysing_satellite_history.py /tmp/hysing-motion.json
```
