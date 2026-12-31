# 45k-image PolySAE vs linear run (results_poly_50k.zip)

## What it does

- **Training images:** all ImageNet validation images of the 900 classes that are not held out (900 x 50 = 45,000).
  Each image keeps its CLS token plus 63 random patch tokens, which gives 2.9M training tokens (the small run had 1.0M).
- **Test images:** the same 5,000 held-out images (100 classes) as the small run, rebuilt from scratch with a check
  that the classes match. The numbers can be compared directly with the small run.
- **Same SAE settings as the small run:** 6,144 latents, k = 32, lr 4e-4. It trains 5 epochs instead of 10, because
  there are 3 times more tokens.
- **Order of work:** topk_s0 and poly3_s0 first (the main comparison), then seeds 1 and 2 of both, then the
  interaction analysis, then poly1_s0 (the factorisation control).
- **Saving as it goes:** after every SAE, `results_poly_50k/summary.txt` and `results_poly_50k.zip` are refreshed.
  If the run stops, run the same cell again in the same session and it skips everything already done.
- **Separate names:** it only writes `big50k/`, `saes_50k/`, `results_poly_50k/` and `results_poly_50k.zip`.
  The small run's `results_poly/`, `saes/` and `results_poly.zip` are left alone.

Space needed: about 8 GB of disk and about 12 GB of RAM, both within Kaggle's limits.

## Before running

1. Open your `polysae-clip` dataset, choose **New Version**, and upload both `poly_big.py` and the updated
   `poly_patchsae.py`.
2. In the notebook's Input panel, make sure `polysae-clip` uses the new version (there is an update button
   next to it). `sae-study` stays as it is. Settings: GPU T4, Internet on.

## The cell

```
!cp $(dirname $(find /kaggle/input -name sae_study.py | head -1))/* /kaggle/working/
!cp $(dirname $(find /kaggle/input -name poly_big.py | head -1))/*.py /kaggle/working/
%cd /kaggle/working
!python -u poly_big.py run
```

## Timing (estimate for a T4)

| Step | Time |
| --- | --- |
| Held-out cache (5,000 images) | about 10 min |
| Training tokens (45,000 images) | about 15-25 min |
| Main comparison: topk_s0 + poly3_s0, trained and evaluated | about 15 min, **first result about 50 min after the start** |
| Seeds 1 and 2 of both | about 30 min |
| Interactions + poly1_s0 | about 15 min |
| **Total** | **about 1.5-2 hours** |

The final table is printed at the end and saved in `results_poly_50k/summary.txt`. Download `results_poly_50k.zip`.
Each line of the log starts with the clock time, so you can see how far it has got.

If you run it interactively, keep the tab open and the laptop awake. If the session dies completely, a new session
starts from zero, because Kaggle wipes /kaggle/working. Save & Run All does not have that problem, if it starts quickly.
