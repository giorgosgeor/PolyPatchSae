# Diploma: Sparse Autoencoders on CLIP patch features

Code for my diploma thesis experiments with sparse autoencoders (SAEs) trained on CLIP vision-transformer patch activations.

## Layout

- `laptop-script/` – first small-scale version (`mini_patchsae.py`) and a helper to load and use a trained SAE (`use_sae.py`).
- `week-experiments/` – the larger SAE study (`sae_study.py`), ImageNet class names, and Kaggle run instructions (`KAGGLE_STEPS.md`).
- `polysae-clip/` – PolySAE variants (`poly_patchsae.py`, `poly_big.py`) with Kaggle instructions for the 10k and 50k runs.

Result archives (trained weights and outputs) are kept out of the repo because of their size.
