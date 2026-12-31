# PolySAE vs linear SAE on CLIP patches: Kaggle steps

This is the first fair comparison of a polynomial-decoder SAE (PolySAE) and a linear TopK SAE on
CLIP ViT-B/16 layer-11 patch tokens, the PatchSAE setting. It needs nothing from earlier runs:
it builds its own image caches.

## What it compares

All SAEs are trained on the same 5,000 images (100 ImageNet classes x 50) and tested on 5,000
images from 100 **other** classes. Every SAE has 6,144 latents and TopK k = 32 and is trained for
10 epochs at the same learning rate, so only the decoder differs.

| name | decoder | seeds |
| --- | --- | --- |
| `topk` | linear (our existing SAE from `sae_study.py train`) | 3 |
| `poly1` | PolySAE, linear term only (factorised U C1^T): checks the factorisation on its own | 3 |
| `poly2` | PolySAE, linear + quadratic | 1 |
| `poly3` | PolySAE, linear + quadratic + cubic (the paper's model) | 3 |
| `patchsae` | the authors' PatchSAE (49,152 latents, ReLU + L1, L0 about 150), for reference | 1 |

Measured on the held-out images:
1. **Faithfulness:** variance explained, L0, and CLIP zero-shot top-1 and KL to clean CLIP with the SAE spliced in at layer 11.
2. **Probing:** a 100-way linear probe on max-pooled latent codes (80/20 split per class), accuracy and macro-F1. This is PolySAE's headline metric on language models.
3. **Interactions** (poly3, seed 0): which latent pairs the quadratic term binds, whether that follows co-occurrence (the paper finds r = 0.06 on GPT-2), and pictures of the top 20 pairs.

## One-time setup

1. Upload `poly_patchsae.py` as a new private Kaggle dataset called `polysae-clip`.
2. Create a new notebook. Settings: **GPU T4**, **Internet on**. Add Input: your existing `sae-study`
   dataset **and** `polysae-clip`.

## The cell (paste it all into one cell, then Save Version, then Save & Run All)

```
!cp $(dirname $(find /kaggle/input -name sae_study.py | head -1))/* /kaggle/working/
!cp $(find /kaggle/input -name poly_patchsae.py | head -1) /kaggle/working/
%cd /kaggle/working
!nvidia-smi -L

# authors' PatchSAE weights, for reference only (513 MB)
!pip install -q gdown
!gdown -q 1reuDjXsiMkntf1JJPLC5a3CcWuJ6Ji3Z -O data.zip && unzip -o -q data.zip && rm data.zip

# train images (100 classes x 50) and held-out images (100 other classes x 50), about 10 min each
!python -u sae_study.py prepare --n_classes 100 --per_class 50 --cache cache_100cls.pt
!python -u sae_study.py prepare --n_classes 100 --per_class 50 --seed 1 --exclude_classes_from cache_100cls.pt --cache cache_heldout.pt

# training: about 1-3 min each
!python -u sae_study.py train --cache cache_100cls.pt --epochs 10 --seed 0 --out saes/topk_s0
!python -u sae_study.py train --cache cache_100cls.pt --epochs 10 --seed 1 --out saes/topk_s1
!python -u sae_study.py train --cache cache_100cls.pt --epochs 10 --seed 2 --out saes/topk_s2
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 1 --seed 0 --out saes/poly1_s0
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 1 --seed 1 --out saes/poly1_s1
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 1 --seed 2 --out saes/poly1_s2
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 2 --seed 0 --out saes/poly2_s0
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 3 --seed 0 --out saes/poly3_s0
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 3 --seed 1 --out saes/poly3_s1
!python -u poly_patchsae.py train --cache cache_100cls.pt --order 3 --seed 2 --out saes/poly3_s2
!rm cache_100cls.pt

# evaluation on the held-out classes
SAES = "--sae patchsae=data/sae_weight/base/out.pt " + " ".join(f"--sae {n}=saes/{n}/sae.pt" for n in
        ["topk_s0", "topk_s1", "topk_s2", "poly1_s0", "poly1_s1", "poly1_s2", "poly2_s0", "poly3_s0", "poly3_s1", "poly3_s2"])
!python -u poly_patchsae.py faithfulness --cache cache_heldout.pt {SAES} --out results_poly
!python -u poly_patchsae.py probe --cache cache_heldout.pt {SAES} --out results_poly
!python -u poly_patchsae.py interactions --cache cache_heldout.pt --sae poly3_s0=saes/poly3_s0/sae.pt --out results_poly/interactions
!python -u poly_patchsae.py summary --results results_poly

!rm cache_heldout.pt
!zip -q -r results_poly.zip results_poly saes
```

It takes about 1 to 1.5 hours. The zip is about 400 MB, because it holds all 10 SAEs. Download
`results_poly.zip` from the run's **Output** tab.

## What to look at

- **The summary table** at the end of the log (also `results_poly/summary.json`): mean ± std over seeds
  for zero-shot top-1, KL to clean, variance explained, L0, probe accuracy and probe F1.
  - poly3 vs topk = the effect of the polynomial decoder.
  - poly1 vs topk = the effect of the factorisation alone. If poly1 is about the same as topk, any poly3
    gain comes from the interaction terms.
- **The training log** of each PolySAE: `|poly terms| / |linear term|` shows how much the quadratic and
  cubic terms actually contribute, and lambda2 and lambda3 show where they settled. A ratio near 0 means
  the model ended up close to linear.
- **`results_poly/interactions/`**: `interactions.json` (correlations with co-occurrence and the top
  pairs with their classes), `interaction_vs_cooccurrence.png`, and `pairs/pair_XX_i_j.png`. Each picture
  shows images where both latents fire (heatmap = product of the two), and images where only one fires.

## Notes

- The PatchSAE line uses 49,152 latents and L0 of about 150, so it is a reference, not a matched
  comparison. The matched comparison is topk vs poly1 vs poly3.
- PolySAE settings follow the paper (shared U, ranks 768/64/64, lambda2 = -0.5 and lambda3 = +0.5 at
  the start, QR on U after every step, gradient clipping at 1.0). Two changes: k = 32 and lr = 4e-4,
  to match our linear SAE, and C2 and C3 start small, so training starts close to linear.
- If the probe numbers come out the same for every model, the task may be too easy. In that case, rerun
  the probe on fewer training images per class.
