"""
sae_study.py - the December experiments, run on the authors' full PatchSAE
(49,152 latents, trained on ~2.6M ImageNet images) and on our own small SAEs.

Steps (each one is a sub-command):

  prepare       Balanced ImageNet validation subset (e.g. 100 classes x 50 images) ->
                CLIP layer-11 activations, pixels and labels, saved to one cache file.
  train         Train one of our own SAEs (TopK or L1) on that cache, like mini_patchsae.
  faithfulness  RQ2: splice an SAE's reconstruction back into CLIP at layer 11 and measure
                zero-shot ImageNet accuracy (1,000-way), against clean CLIP and a
                mean-ablation floor.
  mono          RQ1: CLIP neurons vs SAE latents, scored by region coherence of their top
                images under two judges (CLIP and the independent DINOv2), plus label
                entropy, with error bars over several random draws of units.
  naming        RQ3: name latents three ways (crop-based; ablation = switch the latent off and
                see which text prompt loses most; steering = add the latent to other images
                and see which prompt gains most), compare them, and write a blind
                hand-labelling sheet.
  score_labels  Score the hand-labelling sheet once it is filled in.

Usage on Kaggle (see the notebook for the exact cells):
  python sae_study.py prepare --n_classes 100 --per_class 50 --cache cache_100cls.pt
  python sae_study.py faithfulness --cache cache_100cls.pt --sae patchsae=data/sae_weight/base/out.pt
"""

import argparse
import io
import json
import pickle
import random
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mini_patchsae import SAE, train_sae, _features

HERE = Path(__file__).resolve().parent
MODEL = "openai/clip-vit-base-patch16"
MEAN_PX = torch.tensor([0.4815, 0.4578, 0.4082]).view(3, 1, 1)
STD_PX = torch.tensor([0.2686, 0.2613, 0.2758]).view(3, 1, 1)

# The 7-prompt ensemble from the CLIP repository's ImageNet notebook.
TEMPLATES = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.",
             "a {} in a video game.", "art of the {}.", "a photo of the small {}."]


def device_name():
    return "cuda" if torch.cuda.is_available() else "cpu"


def classnames():
    """Clean ImageNet class names (the list PatchSAE and CLIP use), in label order."""
    return (HERE / "imagenet_classnames.txt").read_text().strip().split("\n")


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))
    print(f"Saved {path}")


# ----------------------------------------------------------------------------
# Loading SAEs: ours (mini_patchsae format) and the authors' PatchSAE checkpoint
# ----------------------------------------------------------------------------
class _Stub:
    """Stands in for PatchSAE's own config class, so its checkpoint loads without their code."""
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("src.") or module.startswith("wandb"):
            return _Stub
        return super().find_class(module, name)


_stub_pickle = types.SimpleNamespace(Unpickler=_StubUnpickler, load=pickle.load,
                                     __name__="stub_pickle")


def load_sae(path, device):
    """Returns (sae, scale, info). The SAE reads layer-11 activations divided by `scale`."""
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_stub_pickle)
    except TypeError:                                   # very old torch
        ck = torch.load(path, map_location="cpu", pickle_module=_stub_pickle)
    if not isinstance(ck, dict) or "W_enc" in ck:      # a bare state_dict
        ck = {"state_dict": ck}
    sd = ck["state_dict"]
    if hasattr(sd, "state_dict"):                       # a whole saved module
        sd = sd.state_dict()
    d_in, d_sae = sd["W_enc"].shape
    if "args" not in ck or "scale" not in ck:           # authors' PatchSAE: ReLU, raw activations
        sae = SAE(d_in, d_sae, k=None)
        scale = 1.0
        raw = ck.get("cfg", ck.get("config", {}))
        cfg = raw if isinstance(raw, dict) else getattr(raw, "__dict__", {})
        print(f"  {path}: authors' format, keys {list(ck.keys())}")
        info = {"type": "PatchSAE (authors)", "d_sae": d_sae,
                "l1_coefficient": cfg.get("l1_coefficient"), "block_layer": cfg.get("block_layer"),
                "model_name": cfg.get("model_name")}
    else:                                               # ours, from mini_patchsae / sae_study train
        a = ck["args"]
        sae = SAE(d_in, d_sae, k=None if a.get("l1") is not None else a["k"])
        scale = float(ck["scale"])
        info = {"type": "ours, " + (f"L1 {a['l1']}" if a.get("l1") is not None else f"TopK k={a['k']}"),
                "d_sae": d_sae}
    missing = sae.load_state_dict({k: sd[k].float() for k in ("W_enc", "b_enc", "W_dec", "b_dec")})
    return sae.to(device).eval(), scale, info


def parse_sae_args(items):
    """--sae name=path  ->  [(name, path)]"""
    out = []
    for it in items or []:
        name, _, path = it.partition("=")
        if not path:
            name, path = Path(it).parent.name or Path(it).stem, it
        out.append((name, path))
    return out


# ----------------------------------------------------------------------------
# prepare: balanced image subset -> activations cache
# ----------------------------------------------------------------------------
def load_balanced(n_classes, per_class, seed, exclude=()):
    from datasets import load_dataset, Image as HFImage
    ds = load_dataset("evanarlian/imagenet_1k_resized_256", split="val", streaming=True)
    ds = ds.cast_column("image", HFImage(decode=False))
    n_total = len(ds.features["label"].names)
    rng = random.Random(seed)
    pool = [i for i in range(n_total) if i not in set(exclude)]
    keep = set(rng.sample(pool, n_classes)) if n_classes < len(pool) else set(pool)
    if exclude:
        print(f"Excluding the {len(set(exclude))} classes of the training cache: held-out classes and images")
    need = n_classes * per_class
    print(f"Streaming ImageNet validation: {n_classes} classes x {per_class} images = {need}")
    counts, images, label_ids = {}, [], []
    for item in ds:
        c = item["label"]
        if c not in keep or counts.get(c, 0) >= per_class:
            continue
        counts[c] = counts.get(c, 0) + 1
        images.append(Image.open(io.BytesIO(item["image"]["bytes"])).convert("RGB"))
        label_ids.append(c)
        if len(images) % 100 == 0:
            print(f"  {len(images)}/{need} images", flush=True)
        if len(images) >= need:
            break
    print(f"Got {len(images)} images from {len(counts)} classes")
    hf_names = ds.features["label"].names
    ours = classnames()
    agree = np.mean([ours[i].lower().split()[0] in hf_names[i].lower() for i in range(len(ours))])
    print(f"Class-name check (our list vs the dataset's): {agree:.0%} agree")
    if agree < 0.8:
        print("  WARNING: label order may not match imagenet_classnames.txt")
    order = list(range(len(images)))
    rng.shuffle(order)
    return [images[i] for i in order], [label_ids[i] for i in order]


@torch.no_grad()
def cmd_prepare(args):
    from transformers import CLIPImageProcessor, CLIPVisionModel
    dev = device_name()
    exclude = []
    if args.exclude_classes_from:
        exclude = torch.load(args.exclude_classes_from, weights_only=False)["label_ids"].unique().tolist()
    images, label_ids = load_balanced(args.n_classes, args.per_class, args.seed, exclude)
    proc = CLIPImageProcessor.from_pretrained(MODEL)
    model = CLIPVisionModel.from_pretrained(MODEL).to(dev).eval()
    acts, pixels = [], []
    for i in range(0, len(images), 64):
        px = proc(images=images[i:i + 64], return_tensors="pt")["pixel_values"].to(dev)
        h = model(pixel_values=px, output_hidden_states=True).hidden_states[args.layer]
        acts.append(h.half().cpu())
        pixels.append(px.half().cpu())
        print(f"  extracted {min(i + 64, len(images))}/{len(images)}", end="\r")
    print()
    names = classnames()
    torch.save({"acts": torch.cat(acts), "pixels": torch.cat(pixels),
                "label_ids": torch.tensor(label_ids), "labels": [names[i] for i in label_ids],
                "layer": args.layer, "model": MODEL}, args.cache)
    print(f"Saved {args.cache}: {len(images)} images, layer {args.layer}")


def load_cache(path):
    c = torch.load(path, weights_only=False)
    print(f"Cache {path}: {tuple(c['acts'].shape)} activations, "
          f"{len(set(c['labels']))} classes, layer {c['layer']}")
    return c


# ----------------------------------------------------------------------------
# train: one of our own SAEs on the cache
# ----------------------------------------------------------------------------
def cmd_train(args):
    torch.manual_seed(args.seed)
    c = load_cache(args.cache)
    tokens = c["acts"].reshape(-1, c["acts"].shape[-1])
    norms = torch.cat([tokens[i:i + 100_000].float().norm(dim=-1) for i in range(0, len(tokens), 100_000)])
    scale = norms.mean() / tokens.shape[-1] ** 0.5
    targs = argparse.Namespace(expansion=args.expansion, k=args.k, l1=args.l1, lr=args.lr,
                               epochs=args.epochs, batch_size=args.batch_size)
    sae = train_sae(tokens, scale, targs, device_name())
    Path(args.out).mkdir(exist_ok=True, parents=True)
    a = dict(vars(targs), seed=args.seed, layer=c["layer"], model=c["model"])
    torch.save({"state_dict": sae.state_dict(), "scale": scale, "args": a}, Path(args.out) / "sae.pt")
    print(f"Saved {args.out}/sae.pt")


# ----------------------------------------------------------------------------
# Splicing into CLIP: run the vision tower with layer `layer`'s output replaced
# ----------------------------------------------------------------------------
class Splice:
    """Context manager: while active, the output of transformer block `layer` (1-based, so
    layer 11 = hidden_states[11]) goes through fn(h) before the remaining blocks see it."""
    def __init__(self, clip, layer, fn):
        self.block = clip.vision_model.encoder.layers[layer - 1]
        self.fn = fn

    def __enter__(self):
        def hook(mod, inp, out):
            if isinstance(out, tuple):
                return (self.fn(out[0]),) + tuple(out[1:])
            return self.fn(out)
        self.h = self.block.register_forward_hook(hook)
        return self

    def __exit__(self, *exc):
        self.h.remove()


def sae_recon_fn(sae, scale):
    def fn(h):
        x = h.float() / scale
        return (sae.decode(sae.encode(x)) * scale).to(h.dtype)
    return fn


@torch.no_grad()
def text_classifier(clip, tok, names, dev):
    """(n_classes, 512) zero-shot weights, averaged over the prompt templates."""
    W = []
    for i in range(0, len(names), 100):
        embs = []
        for t in TEMPLATES:
            inp = tok([t.format(n) for n in names[i:i + 100]], padding=True, return_tensors="pt").to(dev)
            embs.append(F.normalize(_features(clip.get_text_features(**inp)), dim=-1))
        W.append(F.normalize(torch.stack(embs).mean(0), dim=-1))
    return torch.cat(W)


@torch.no_grad()
def image_embeddings(clip, pixels, dev, bs=32):
    out = []
    for i in range(0, len(pixels), bs):
        px = pixels[i:i + bs].to(dev).float()
        out.append(F.normalize(_features(clip.get_image_features(pixel_values=px)), dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def sae_stats(sae, scale, acts, dev):
    """Variance explained, L0 and share of latents that ever fire, on this data (all tokens)."""
    D = acts.shape[-1]
    se, sv, l0, n = 0.0, 0.0, 0.0, 0
    s1 = acts.reshape(-1, D)[:200_000].float().mean(0).to(dev) / scale
    fired = torch.zeros(sae.W_dec.shape[0], dtype=torch.bool, device=dev)
    for i in range(0, len(acts), 16):
        x = acts[i:i + 16].reshape(-1, D).to(dev).float() / scale
        z = sae.encode(x)
        se += (sae.decode(z) - x).pow(2).sum().item()
        sv += (x - s1).pow(2).sum().item()
        l0 += (z > 0).sum().item()
        fired |= (z > 0).any(0)
        n += len(x)
    return {"variance_explained": 1 - se / sv, "L0": l0 / n, "alive_share": fired.float().mean().item()}


@torch.no_grad()
def cmd_faithfulness(args):
    from transformers import CLIPModel, CLIPTokenizer
    dev = device_name()
    c = load_cache(args.cache)
    y = c["label_ids"]
    clip = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(MODEL)
    W = text_classifier(clip, tok, classnames(), dev).cpu()

    def evaluate(name, fn=None, extra=None):
        if fn is None:
            emb = image_embeddings(clip, c["pixels"], dev)
        else:
            with Splice(clip, c["layer"], fn):
                emb = image_embeddings(clip, c["pixels"], dev)
        logits = 100 * emb @ W.T
        pred = logits.argmax(1)
        top5 = (logits.topk(5, dim=1).indices == y[:, None]).any(1).float().mean().item()
        row = {"condition": name, "top1": (pred == y).float().mean().item(), "top5": top5}
        if clean is not None:
            row["agrees_with_clean"] = (pred == clean["pred"]).float().mean().item()
            row["kl_to_clean"] = F.kl_div(logits.log_softmax(1), clean["logits"].log_softmax(1),
                                          log_target=True, reduction="batchmean").item()
            row["cos_to_clean_embedding"] = (emb * clean["emb"]).sum(1).mean().item()
        row.update(extra or {})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()))
        return row, logits, pred, emb

    print("\nZero-shot ImageNet (1,000 classes, 7-prompt ensemble) on the cached images")
    clean = None
    row, logits, pred, emb = evaluate("clean CLIP")
    clean = {"logits": logits, "pred": pred, "emb": emb}
    rows = [row]

    mean_tok = c["acts"].float().mean(0).to(dev)              # (197, 768): mean per token position
    rows.append(evaluate("mean-ablation of layer 11 (floor)",
                         lambda h: mean_tok.to(h.dtype).expand_as(h).clone())[0])

    for name, path in parse_sae_args(args.sae):
        sae, scale, info = load_sae(path, dev)
        stats = sae_stats(sae, scale, c["acts"], dev)
        print(f"\n{name}: {info}  {stats}")
        rows.append(evaluate(f"SAE spliced: {name}", sae_recon_fn(sae, scale),
                             dict(info=info, **stats))[0])
        del sae
        torch.cuda.empty_cache() if dev == "cuda" else None

    Path(args.out).mkdir(exist_ok=True, parents=True)
    save_json(rows, Path(args.out) / "faithfulness.json")
    print(f"\n {'condition':42s} | {'top-1':>6s} | {'top-5':>6s} | {'same pred':>9s} | "
          f"{'var. expl.':>10s} | {'L0':>6s}")
    for r in rows:
        print(f" {r['condition'][:42]:42s} | {r['top1']:6.1%} | {r['top5']:6.1%} | "
              f"{r.get('agrees_with_clean', 1.0):9.1%} | "
              f"{r['variance_explained']:10.1%} | {r['L0']:6.1f}" if "L0" in r else
              f" {r['condition'][:42]:42s} | {r['top1']:6.1%} | {r['top5']:6.1%} | "
              f"{r.get('agrees_with_clean', 1.0):9.1%} | {'':>10s} | {'':>6s}")
    print("The paper reports 68.3% -> 64.8% for clean CLIP -> PatchSAE spliced in (full val set, "
          "their prompts), so compare the size of the drop, not the absolute numbers.")


# ----------------------------------------------------------------------------
# Shared helpers for mono and naming: unit activations, top images, fixed-size crops
# ----------------------------------------------------------------------------
@torch.no_grad()
def neuron_scores(acts):
    """z-scored layer-11 dimensions. Returns (img_act (N,768) = max over patches, mu, sd)."""
    D = acts.shape[-1]
    x = acts[:, 1:, :].reshape(-1, D)
    s1 = torch.zeros(D, dtype=torch.float64); s2 = torch.zeros(D, dtype=torch.float64)
    for i in range(0, len(x), 200_000):
        b = x[i:i + 200_000].double(); s1 += b.sum(0); s2 += (b * b).sum(0)
    mu = (s1 / len(x)).float(); sd = (s2 / len(x) - (s1 / len(x)) ** 2).clamp(min=1e-12).sqrt().float()
    img = torch.cat([((acts[i:i + 256, 1:, :].float() - mu) / sd).amax(1) for i in range(0, len(acts), 256)])
    return img, mu, sd


@torch.no_grad()
def latent_img_scores(sae, scale, acts, dev, bs=16):
    """(N, d_sae) float16: max activation of every latent over the 196 patches of each image."""
    D = acts.shape[-1]
    out = []
    for i in range(0, len(acts), bs):
        x = acts[i:i + bs, 1:, :].reshape(-1, D).to(dev).float() / scale
        out.append(sae.encode(x).reshape(-1, acts.shape[1] - 1, sae.W_dec.shape[0]).amax(1).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def latent_patches(sae, scale, acts, idx, u, dev):
    """(len(idx), 196) activation of latent u on each patch of the given images."""
    D = acts.shape[-1]
    x = acts[idx, 1:, :].reshape(-1, D).to(dev).float() / scale
    return sae.encode(x)[:, u].reshape(len(idx), -1).cpu()


CROP = 6                                             # crop size in patches (96 px), same for all


def crop_boxes(heats):
    """heats: (n, 196) -> list of (r0, c0) top-left patch of a CROP x CROP box around the max."""
    boxes = []
    for h in heats:
        r, c = divmod(int(h.argmax()), 14)
        boxes.append((min(max(r - CROP // 2, 0), 14 - CROP), min(max(c - CROP // 2, 0), 14 - CROP)))
    return boxes


def crops_tensor(pixels, idx, boxes):
    """(n, 3, 96, 96) crops in [0, 1] RGB."""
    out = []
    for i, (r0, c0) in zip(idx, boxes):
        img = pixels[i].float() * STD_PX + MEAN_PX
        out.append(img[:, r0 * 16:(r0 + CROP) * 16, c0 * 16:(c0 + CROP) * 16])
    return torch.stack(out).clamp(0, 1)


class Judge:
    """Embeds image crops with one model; crops are resized to 224 on the GPU."""
    def __init__(self, name, dev):
        self.name, self.dev = name, dev
        if name == "clip":
            from transformers import CLIPModel
            self.model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
            self.mean, self.std = MEAN_PX, STD_PX
        else:
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()
            self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    @torch.no_grad()
    def embed(self, crops, bs=256):
        out = []
        for i in range(0, len(crops), bs):
            x = crops[i:i + bs].to(self.dev)
            x = F.interpolate(x, size=224, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
            x = (x - self.mean.to(self.dev)) / self.std.to(self.dev)
            if self.name == "clip":
                e = _features(self.model.get_image_features(pixel_values=x))
            else:
                e = self.model(pixel_values=x).pooler_output
            out.append(F.normalize(e.float(), dim=-1).cpu())
        return torch.cat(out)


def mean_pairwise(e):
    """e: (sets, n, dim) normalised -> (sets,) mean off-diagonal cosine similarity."""
    n = e.shape[1]
    g = e @ e.transpose(1, 2)
    return ((g.sum((1, 2)) - n) / (n * (n - 1))).numpy()


# ----------------------------------------------------------------------------
# mono: RQ1 at scale, with an independent judge and error bars
# ----------------------------------------------------------------------------
@torch.no_grad()
def cmd_mono(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = device_name()
    c = load_cache(args.cache)
    acts, pixels, lab = c["acts"], c["pixels"], c["label_ids"]
    N, n = len(acts), args.top_n
    out = Path(args.out); out.mkdir(exist_ok=True, parents=True)

    def entropy(idx):
        cnt = torch.bincount(lab[idx]).float(); pr = cnt[cnt > 0] / len(idx)
        return -(pr * pr.log()).sum().item()

    def purity(idx):
        return torch.bincount(lab[idx]).max().item() / len(idx)

    # 1. Which units, and the crops of their top images
    groups = {}                                               # name -> dict(units, crops, ent, pur)
    nimg, mu, sd = neuron_scores(acts)
    units = torch.arange(acts.shape[-1])
    crops, ent, pur = [], [], []
    for u in units.tolist():
        idx = torch.topk(nimg[:, u], n).indices
        heats = (acts[idx, 1:, u].float() - mu[u]) / sd[u]
        crops.append(crops_tensor(pixels, idx.tolist(), crop_boxes(heats)))
        ent.append(entropy(idx)); pur.append(purity(idx))
    groups[f"CLIP neurons (layer {c['layer']})"] = dict(units=units.numpy(), crops=torch.stack(crops),
                                                       ent=np.array(ent), pur=np.array(pur))
    print(f"neurons: {len(units)} units")
    for name, path in parse_sae_args(args.sae):
        sae, scale, info = load_sae(path, dev)
        img = latent_img_scores(sae, scale, acts, dev)
        alive = ((img > 0).sum(0) >= n).nonzero().flatten()
        g = torch.Generator().manual_seed(args.seed)
        units = alive[torch.randperm(len(alive), generator=g)[:args.n_units]]
        crops, ent, pur = [], [], []
        for k, u in enumerate(units.tolist()):
            idx = torch.topk(img[:, u].float(), n).indices
            heats = latent_patches(sae, scale, acts, idx, u, dev)
            crops.append(crops_tensor(pixels, idx.tolist(), crop_boxes(heats)))
            ent.append(entropy(idx)); pur.append(purity(idx))
            if (k + 1) % 100 == 0:
                print(f"  {name}: {k + 1}/{len(units)} units", end="\r")
        print(f"\n{name}: {len(units)} of {len(alive)} latents that fire on >= {n} images "
              f"({len(alive) / sae.W_dec.shape[0]:.0%} of all {sae.W_dec.shape[0]})")
        groups[name] = dict(units=units.numpy(), crops=torch.stack(crops), ent=np.array(ent),
                            pur=np.array(pur), info=info, alive=int(len(alive)))
        del sae, img
        torch.cuda.empty_cache() if dev == "cuda" else None

    # random baseline: random images, random crop centres
    g = torch.Generator().manual_seed(args.seed + 1)
    rc, rent, rpur = [], [], []
    for _ in range(args.n_random):
        idx = torch.randperm(N, generator=g)[:n]
        heats = torch.zeros(n, 196)
        heats[torch.arange(n), torch.randint(0, 196, (n,), generator=g)] = 1
        rc.append(crops_tensor(pixels, idx.tolist(), crop_boxes(heats)))
        rent.append(entropy(idx)); rpur.append(purity(idx))
    groups["random crops (baseline)"] = dict(crops=torch.stack(rc), ent=np.array(rent), pur=np.array(rpur))

    # 2. Coherence under each judge
    for jname in args.judges:
        judge = Judge(jname, dev)
        for gname, gr in groups.items():
            cr = gr["crops"]
            e = judge.embed(cr.reshape(-1, *cr.shape[2:])).reshape(cr.shape[0], cr.shape[1], -1)
            gr[f"coh_{jname}"] = mean_pairwise(e)
            print(f"  judge {jname}: {gname} done")
        del judge
        torch.cuda.empty_cache() if dev == "cuda" else None

    # 3. Table with error bars: resample units (bootstrap) and baseline sets
    rng = np.random.default_rng(args.seed)
    rnd = groups["random crops (baseline)"]
    rows = []
    for gname, gr in groups.items():
        row = {"units": gname, "count": len(gr["ent"]), "entropy_median": float(np.median(gr["ent"])),
               "class_pure_share": float((gr["pur"] >= 0.8).mean())}
        for jname in args.judges:
            coh = gr[f"coh_{jname}"]
            thr = float(np.percentile(rnd[f"coh_{jname}"], 95))
            boots = []
            for _ in range(args.n_boot):
                cb = coh[rng.integers(0, len(coh), len(coh))]
                rb = rnd[f"coh_{jname}"][rng.integers(0, len(rnd['ent']), len(rnd['ent']))]
                boots.append((cb > np.percentile(rb, 95)).mean())
            row[f"{jname}_coh_median"] = float(np.median(coh))
            row[f"{jname}_coherent_share"] = float((coh > thr).mean())
            row[f"{jname}_coherent_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            row[f"{jname}_threshold"] = thr
        if "alive" in gr:
            row["alive_latents"] = gr["alive"]
        rows.append(row)
    save_json(rows, out / "mono.json")
    corr = {}
    if len(args.judges) == 2:
        a = np.concatenate([gr[f"coh_{args.judges[0]}"] for gr in groups.values()])
        b = np.concatenate([gr[f"coh_{args.judges[1]}"] for gr in groups.values()])
        corr = {"spearman_between_judges": float(_spearman(a, b))}
        save_json(corr, out / "mono_judge_agreement.json")

    print(f"\n {'units':28s} | {'n':>4s} | {'entropy':>7s} | {'pure':>5s} | " +
          " | ".join(f"{j + ' coherent (95% CI)':>27s}" for j in args.judges))
    for r in rows:
        cells = [f"{r[f'{j}_coherent_share']:6.1%} ({r[f'{j}_coherent_ci95'][0]:5.1%}-{r[f'{j}_coherent_ci95'][1]:5.1%})"
                 for j in args.judges]
        print(f" {r['units'][:28]:28s} | {r['count']:4d} | {r['entropy_median']:7.2f} | "
              f"{r['class_pure_share']:5.1%} | " + " | ".join(f"{x:>27s}" for x in cells))
    print(" coherent = region coherence above what 95% of random crop sets reach, per judge.")
    print(" pure = share of units whose top images are >= 80% one class. "
          f"Entropy max = {np.log(n):.2f}.")
    if corr:
        print(f" Judges agree on which units are coherent: Spearman {corr['spearman_between_judges']:.2f}")

    # 4. Figures
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8e5bd0", "#d4a20b"]
    muted, grid = "#8a8983", "#e6e5e0"
    names = [k for k in groups if k != "random crops (baseline)"]
    fig, axes = plt.subplots(1, len(args.judges) + 1, figsize=(5.4 * (len(args.judges) + 1), 4.4))
    for ax, j in zip(axes, args.judges):
        allv = np.concatenate([groups[k][f"coh_{j}"] for k in groups])
        bins = np.linspace(allv.min(), allv.max(), 35)
        for col, k in zip(colors, names):
            ax.hist(groups[k][f"coh_{j}"], bins=bins, density=True, histtype="step", lw=2, color=col, label=k)
        ax.axvline(rows[-1][f"{j}_threshold"], color=muted, ls="--", lw=1.5, label="random: 95th pct")
        ax.set_title(f"Region coherence, judge = {'CLIP' if j == 'clip' else 'DINOv2'}", fontsize=10)
        ax.legend(frameon=False, fontsize=7)
    ax = axes[-1]
    x = np.arange(len(rows)); w = 0.8 / len(args.judges)
    for i, j in enumerate(args.judges):
        v = np.array([r[f"{j}_coherent_share"] for r in rows])
        lo = v - np.array([r[f"{j}_coherent_ci95"][0] for r in rows])
        hi = np.array([r[f"{j}_coherent_ci95"][1] for r in rows]) - v
        ax.bar(x + i * w, v * 100, w, yerr=[lo * 100, hi * 100], capsize=3,
               color=["#5b5a56", "#b9b8b2"][i], label="CLIP judge" if j == "clip" else "DINOv2 judge")
    ax.set_xticks(x + w * (len(args.judges) - 1) / 2)
    ax.set_xticklabels([r["units"].replace(" (", "\n(") for r in rows], fontsize=7)
    ax.set_ylabel("coherent units (%)"); ax.set_title("Share of coherent units, 95% CI", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.grid(color=grid, lw=0.8); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out / "mono.png", dpi=120); plt.close(fig)

    # qualitative: 6 random units of each group, top 6 crops each
    for k in names:
        gr = groups[k]
        fig, axs = plt.subplots(6, 6, figsize=(9, 9.6))
        for r in range(6):
            for cc in range(6):
                axs[r, cc].imshow(gr["crops"][r, cc].permute(1, 2, 0).numpy()); axs[r, cc].axis("off")
            t = f"#{gr['units'][r]}  " + "  ".join(f"{j} {gr[f'coh_{j}'][r]:.2f}" for j in args.judges)
            axs[r, 0].set_title(t, fontsize=8, loc="left")
        fig.suptitle(f"{k}: crops of the top images of 6 random units", fontsize=10)
        fig.tight_layout()
        slug = "".join(ch if ch.isalnum() else "_" for ch in k.lower())[:30]
        fig.savefig(out / f"examples_{slug}.png", dpi=90); plt.close(fig)
    np.savez(out / "mono_scores.npz", **{f"{k}|{f}": v for k, gr in groups.items()
                                        for f, v in gr.items() if isinstance(v, np.ndarray)})
    print(f"Saved {out}/mono.png, examples_*.png, mono.json and mono_scores.npz")


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


# ----------------------------------------------------------------------------
# naming: RQ3, crop-based names vs causal names, and a blind labelling sheet
# ----------------------------------------------------------------------------
def ablate_fn(sae, scale, u):
    """Remove latent u's contribution from every token: h - z_u * d_u (the SAE error is kept)."""
    d = sae.W_dec[u] * scale
    def fn(h):
        z = sae.encode(h.float() / scale)[..., u]
        return (h.float() - z[..., None] * d).to(h.dtype)
    return fn


def steer_fn(sae, scale, u, strength):
    """Add latent u's direction at `strength` (SAE units) to every patch token (CLS untouched)."""
    d = sae.W_dec[u] * scale * strength
    def fn(h):
        h = h.clone()
        h[:, 1:, :] += d.to(h.dtype)
        return h
    return fn


@torch.no_grad()
def cmd_naming(args):
    import csv
    from transformers import CLIPModel, CLIPTokenizer
    from mini_patchsae import GENERIC_CONCEPTS
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = device_name()
    c = load_cache(args.cache)
    acts, pixels, lab = c["acts"], c["pixels"], c["label_ids"]
    out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
    (name, path), = parse_sae_args([args.sae])
    sae, scale, info = load_sae(path, dev)
    clip = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(MODEL)
    cls = classnames()
    vocab = cls + [g for g in GENERIC_CONCEPTS if g not in cls]
    T = text_classifier(clip, tok, vocab, dev).cpu()                  # (V, 512)
    n_cls = len(cls)
    judge = Judge("clip", dev)

    img = latent_img_scores(sae, scale, acts, dev)
    # Only latents with enough STRONG examples in this image set: fire on >= min_fire images and
    # the 10th top image still has >= half the activation of the 1st. Otherwise the "top images"
    # of a latent whose concept is missing from the set are weak, unrelated matches.
    nfire = (img > 0).sum(0)
    topv = torch.topk(img.float(), args.top_n, dim=0).values                  # (top_n, d_sae)
    ratio = topv[-1] / topv[0].clamp(min=1e-6)
    strong = ((nfire >= args.min_fire) & (ratio >= args.min_ratio)).nonzero().flatten()
    g = torch.Generator().manual_seed(args.seed)
    units = strong[torch.randperm(len(strong), generator=g)[:args.n_latents]].tolist()
    print(f"{name}: naming {len(units)} random latents of {len(strong)} with strong examples "
          f"(fire on >= {args.min_fire} images, 10th/1st activation >= {args.min_ratio}); "
          f"{int((nfire >= args.top_n).sum())} fire on >= {args.top_n} images", flush=True)
    emb_clean = image_embeddings(clip, pixels, dev)                    # (N, 512)
    # Centre the text embeddings: CLIP's text vectors share a large common direction, so raw
    # dot products favour a few "outlier" prompts for any change of the image embedding.
    Tc = F.normalize(T - T.mean(0), dim=-1)

    rows, drops, gains = [], [], []
    for k, u in enumerate(units):
        idx = torch.topk(img[:, u].float(), args.top_n).indices
        heats = latent_patches(sae, scale, acts, idx, u, dev)
        # (a) crop name: activation-weighted mean CLIP embedding of the firing regions
        e = judge.embed(crops_tensor(pixels, idx.tolist(), crop_boxes(heats)))
        w = img[idx, u].float()[:, None]
        crop_sim = T @ F.normalize((e * w).sum(0), dim=-1)
        # (b) ablation: switch the latent off on its top images; which prompts lose most?
        with Splice(clip, c["layer"], ablate_fn(sae, scale, u)):
            emb_abl = image_embeddings(clip, pixels[idx], dev)
        drops.append(((emb_clean[idx] - emb_abl) @ Tc.T).mean(0))
        # (c) steering: add the latent (at its max strength) to every patch of images where it
        # does NOT fire; which prompts gain most? A stronger, cleaner causal signal than (b).
        off = (img[:, u] == 0).nonzero().flatten()
        ridx = off[torch.randperm(len(off), generator=g)[:args.n_steer]]
        with Splice(clip, c["layer"], steer_fn(sae, scale, u, topv[0, u].item())):
            emb_st = image_embeddings(clip, pixels[ridx], dev)
        gains.append(((emb_st - emb_clean[ridx]) @ Tc.T).mean(0))
        logit_c = emb_clean[idx] @ T[:n_cls].T
        flip = (logit_c.argmax(1) != (emb_abl @ T[:n_cls].T).argmax(1)).float().mean().item()
        counts = torch.bincount(lab[idx], minlength=n_cls)
        top_cls = int(counts.argmax())
        rows.append(dict(latent=u, top_class=cls[top_cls], top_class_id=top_cls,
                         purity=counts.max().item() / len(idx),
                         crop_sim=crop_sim, fires_on_images=int(nfire[u]),
                         act_ratio_10th_1st=ratio[u].item(), prediction_flip_rate=flip,
                         steer_flip_rate=((emb_clean[ridx] @ T[:n_cls].T).argmax(1) !=
                                          (emb_st @ T[:n_cls].T).argmax(1)).float().mean().item()))
        if (k + 1) % 20 == 0:
            print(f"  {k + 1}/{len(units)} latents", flush=True)

    # Per-prompt normalisation: z-score each prompt's change across all latents, so a prompt that
    # moves a lot for ANY latent (e.g. "gyromitra" before) cannot win everywhere.
    D, G = torch.stack(drops), torch.stack(gains)                       # (L, V)
    Dz = (D - D.mean(0)) / D.std(0).clamp(min=1e-8)
    Gz = (G - G.mean(0)) / G.std(0).clamp(min=1e-8)
    for r, dz, gz in zip(rows, Dz, Gz):
        cs = r.pop("crop_sim"); t = r["top_class_id"]
        for m, s in (("crop", cs), ("ablation", dz), ("steering", gz)):
            r[f"{m}_names"] = [vocab[i] for i in s.topk(3).indices.tolist()]
            r[f"{m}_rank_of_top_class"] = int((s[:n_cls] > s[t]).sum()) + 1
    save_json(dict(sae=name, info=info, rows=rows), out / "naming.json")
    torch.save({"units": units, "drops": D, "gains": G, "vocab": vocab}, out / "naming_raw.pt")

    # summary
    methods = ("crop", "ablation", "steering")
    summ = {"latents": len(rows)}
    for lvl in (0.6, 0.3):
        sub_ = [r for r in rows if r["purity"] >= lvl]
        summ[f"latents with >= {lvl:.0%} of top images from one class"] = len(sub_)
        if not sub_:
            continue
        for m in methods:
            ranks = np.array([r[f"{m}_rank_of_top_class"] for r in sub_])
            summ[f"  [{lvl:.0%}+] {m}: class is top-1"] = float((ranks == 1).mean())
            summ[f"  [{lvl:.0%}+] {m}: class in top-5"] = float((ranks <= 5).mean())
            summ[f"  [{lvl:.0%}+] {m}: median rank of class (of 1000)"] = float(np.median(ranks))
    for a, b in (("crop", "ablation"), ("crop", "steering"), ("ablation", "steering")):
        summ[f"{a} vs {b}: same top-1 name"] = float(np.mean([r[f"{a}_names"][0] == r[f"{b}_names"][0] for r in rows]))
    chance = 1 / len(vocab)
    summ["(chance of the same top-1 name by luck)"] = chance
    summ["median prediction flip rate, latent removed from its top images"] = \
        float(np.median([r["prediction_flip_rate"] for r in rows]))
    summ["median prediction flip rate, latent added to other images"] = \
        float(np.median([r["steer_flip_rate"] for r in rows]))
    save_json(summ, out / "naming_summary.json")
    print("\nNaming summary")
    for k2, v in summ.items():
        print(f"  {k2:66s} {v:.3f}" if isinstance(v, float) else f"  {k2:66s} {v}")
    print("\n latent | top class (purity)        | crop name          | ablation name      | steering name")
    for r in rows[:25]:
        print(f" {r['latent']:6d} | {r['top_class'][:18]:18s} ({r['purity']:.0%}) | {r['crop_names'][0][:18]:18s} | "
              f"{r['ablation_names'][0][:18]:18s} | {r['steering_names'][0][:18]:18s}")

    # blind labelling sheet for the first n_label latents
    lab_dir = out / "label_pictures"; lab_dir.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    key, sheet = {}, []
    for r in rows[:args.n_label]:
        u = r["latent"]
        idx = torch.topk(img[:, u].float(), 8).indices
        heats = latent_patches(sae, scale, acts, idx, u, dev)
        fig, axs = plt.subplots(2, 8, figsize=(16, 4.4))
        vmax = heats.max().item()
        for j, i in enumerate(idx.tolist()):
            im = (pixels[i].float() * STD_PX + MEAN_PX).clamp(0, 1).permute(1, 2, 0).numpy()
            axs[0, j].imshow(im); axs[1, j].imshow(im)
            hm = np.ma.masked_where(heats[j].reshape(14, 14).numpy() <= 0, heats[j].reshape(14, 14).numpy())
            axs[1, j].imshow(hm, cmap="autumn_r", alpha=0.6, vmin=0, vmax=vmax, extent=(0, 224, 224, 0),
                             interpolation="nearest")
            axs[0, j].axis("off"); axs[1, j].axis("off")
        fig.suptitle(f"Latent {u}: top 8 images (bottom row: where it fires)", fontsize=11)
        fig.tight_layout(); fig.savefig(lab_dir / f"latent_{u:05d}.png", dpi=80); plt.close(fig)
        order = ["crop", "ablation", "steering"]
        rng.shuffle(order)
        key[str(u)] = dict(zip("ABC", order))
        sheet.append({"latent": u, "picture": f"label_pictures/latent_{u:05d}.png", "your_label": "",
                      "name_A": r[f"{order[0]}_names"][0], "name_B": r[f"{order[1]}_names"][0],
                      "name_C": r[f"{order[2]}_names"][0], "A_score": "", "B_score": "", "C_score": ""})
    with open(out / "labels_to_fill.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(sheet[0].keys())); wr.writeheader(); wr.writerows(sheet)
    save_json(key, out / "labels_key_DO_NOT_OPEN.json")
    print(f"Saved {out}/naming.json, naming_summary.json, labels_to_fill.csv and {len(sheet)} pictures")


def cmd_score_labels(args):
    import csv
    key = json.loads(Path(args.key).read_text())
    rows = list(csv.DictReader(open(args.sheet, newline="", encoding="utf-8-sig")))
    scores = {"crop": [], "ablation": [], "steering": [], "causal": []}
    for r in rows:
        k = key.get(str(int(r["latent"])))
        for side in ("A", "B", "C"):
            v = r.get(f"{side}_score", "").strip()
            if k and side in k and v != "":
                scores[k[side]].append(float(v))
    print(f"Scored {len(rows)} latents (2 = correct, 1 = partly, 0 = wrong)")
    res = {}
    for m, v in scores.items():
        v = np.array(v)
        if len(v):
            res[m] = {"n": int(len(v)), "mean_score": float(v.mean()), "correct": float((v == 2).mean()),
                      "correct_or_partly": float((v >= 1).mean())}
            print(f"  {m:7s} n={len(v):3d}  correct {res[m]['correct']:.0%}  "
                  f"correct or partly {res[m]['correct_or_partly']:.0%}  mean {v.mean():.2f}")
    save_json(res, Path(args.sheet).with_name("labels_scored.json"))


# ----------------------------------------------------------------------------
# diag: why do the judges disagree? Uses the units saved by mono (mono_scores.npz), no judges
# ----------------------------------------------------------------------------
@torch.no_grad()
def cmd_diag(args):
    dev = device_name()
    c = load_cache(args.cache)
    acts, pixels = c["acts"], c["pixels"]
    n = args.top_n
    z = np.load(args.scores)
    groups = sorted({k.split("|")[0] for k in z.files})
    saes = dict(parse_sae_args(args.sae))
    rows = []

    def describe(gname, units, top_fn):
        same_pos, blank, ratio, nfire, coh = [], [], [], [], {}
        for u in units:
            idx, heats, vals, nf = top_fn(u)
            boxes = crop_boxes(heats)
            cr = crops_tensor(pixels, idx.tolist(), boxes)
            same_pos.append(max(boxes.count(b) for b in set(boxes)) / len(boxes))
            blank.append(cr.reshape(len(cr), 3, -1).std(-1).mean().item())   # low = flat crop
            ratio.append((vals[-1] / vals[0]).item() if vals[0] > 0 else 0.0)
            nfire.append(nf)
        return np.array(same_pos), np.array(blank), np.array(ratio), np.array(nfire)

    nimg, mu, sd = neuron_scores(acts)
    out = {}
    for gname in groups:
        if gname.startswith("random"):
            continue
        units = z[f"{gname}|units"].astype(int)
        if gname.startswith("CLIP neurons"):
            def top_fn(u):
                v, idx = torch.topk(nimg[:, u], n)
                return idx, (acts[idx, 1:, u].float() - mu[u]) / sd[u], v, len(acts)
        elif gname in saes:
            sae, scale, _ = load_sae(saes[gname], dev)
            img = latent_img_scores(sae, scale, acts, dev)
            def top_fn(u, sae=sae, scale=scale, img=img):
                v, idx = torch.topk(img[:, u].float(), n)
                return idx, latent_patches(sae, scale, acts, idx, u, dev), v, int((img[:, u] > 0).sum())
        else:
            print(f"  skipping {gname}: pass --sae {gname}=path to include it")
            continue
        sp, bl, ra, nf = describe(gname, units, top_fn)
        out[gname] = dict(same_pos=sp, blank=bl, ratio=ra, nfire=nf,
                          **{j: z[f"{gname}|coh_{j}"] for j in ("clip", "dinov2") if f"{gname}|coh_{j}" in z.files})
        print(f"  {gname} done")

    rnd = "random crops (baseline)"
    thr = {j: np.percentile(z[f"{rnd}|coh_{j}"], 95) for j in ("clip", "dinov2") if f"{rnd}|coh_{j}" in z.files}
    blank_cut = np.median(np.concatenate([d["blank"] for d in out.values()]))
    print(f"\n {'units':24s} | {'same spot':>9s} | {'flatness':>8s} | {'10th/1st':>8s} | {'fires on':>8s} | "
          f"{'corr(flat, dino)':>16s} | {'corr(same spot, dino)':>21s}")
    res = {}
    for g, d in out.items():
        r = {"same_position_share_median": float(np.median(d["same_pos"])),
             "crop_pixel_std_median": float(np.median(d["blank"])),
             "act_ratio_10th_to_1st_median": float(np.median(d["ratio"])),
             "fires_on_images_median": float(np.median(d["nfire"]))}
        for j in thr:
            r[f"spearman_flatness_{j}"] = float(_spearman(-d["blank"], d[j]))
            r[f"spearman_samepos_{j}"] = float(_spearman(d["same_pos"], d[j]))
            r[f"{j}_coherent_all"] = float((d[j] > thr[j]).mean())
            textured = d["blank"] >= blank_cut
            r[f"{j}_coherent_textured_crops_only"] = float((d[j][textured] > thr[j]).mean()) if textured.any() else None
            strong = (d["ratio"] >= 0.5) & (d["nfire"] >= 50)
            r[f"{j}_coherent_strong_units_only"] = float((d[j][strong] > thr[j]).mean()) if strong.any() else None
            r["strong_units"] = int(strong.sum())
        res[g] = r
        print(f" {g[:24]:24s} | {r['same_position_share_median']:9.0%} | {r['crop_pixel_std_median']:8.3f} | "
              f"{r['act_ratio_10th_to_1st_median']:8.2f} | {r['fires_on_images_median']:8.0f} | "
              f"{r.get('spearman_flatness_dinov2', float('nan')):16.2f} | {r.get('spearman_samepos_dinov2', float('nan')):21.2f}")
    print("\n same spot = share of the 10 top crops taken at the same position; flatness column = pixel std "
          "inside crops (lower = flatter, e.g. sky or wall)")
    print(" 10th/1st = activation of the 10th top image relative to the 1st (low = top 10 includes weak firing)")
    print(f"\n Coherent share after filters (textured = crop pixel std >= {blank_cut:.3f}; "
          "strong = 10th/1st >= 0.5 and fires on >= 50 images)")
    for g, r in res.items():
        print(f" {g[:24]:24s} | " + " | ".join(
            f"{j}: all {r[f'{j}_coherent_all']:5.1%}, textured {r[f'{j}_coherent_textured_crops_only'] or 0:5.1%}, "
            f"strong {r[f'{j}_coherent_strong_units_only'] or 0:5.1%} (n={r['strong_units']})" for j in thr))
    save_json(res, Path(args.scores).with_name("diag.json"))


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare")
    s.add_argument("--n_classes", type=int, default=100)
    s.add_argument("--per_class", type=int, default=50)
    s.add_argument("--layer", type=int, default=11)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--exclude_classes_from", default=None,
                   help="another cache: pick only classes NOT in it (held-out test set)")

    s = sub.add_parser("train")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--expansion", type=int, default=8)
    s.add_argument("--k", type=int, default=32)
    s.add_argument("--l1", type=float, default=None)
    s.add_argument("--lr", type=float, default=4e-4)
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--batch_size", type=int, default=1024)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="sae_topk")

    s = sub.add_parser("faithfulness")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--sae", action="append", help="name=path/to/sae.pt (repeatable)")
    s.add_argument("--out", default="results")

    s = sub.add_parser("mono")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--sae", action="append", help="name=path/to/sae.pt (repeatable)")
    s.add_argument("--judges", nargs="+", default=["clip", "dinov2"], choices=["clip", "dinov2"])
    s.add_argument("--top_n", type=int, default=10)
    s.add_argument("--n_units", type=int, default=768, help="latents sampled per SAE (neurons: all 768)")
    s.add_argument("--n_random", type=int, default=500)
    s.add_argument("--n_boot", type=int, default=1000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results")

    s = sub.add_parser("naming")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--sae", required=True, help="name=path/to/sae.pt")
    s.add_argument("--n_latents", type=int, default=300)
    s.add_argument("--min_fire", type=int, default=20, help="latent must fire on at least this many images")
    s.add_argument("--min_ratio", type=float, default=0.5,
                   help="10th top activation must be at least this fraction of the 1st")
    s.add_argument("--n_steer", type=int, default=16, help="images used for the steering test")
    s.add_argument("--n_label", type=int, default=50)
    s.add_argument("--top_n", type=int, default=10)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results")

    s = sub.add_parser("score_labels")
    s.add_argument("--sheet", default="results/labels_to_fill.csv")
    s.add_argument("--key", default="results/labels_key_DO_NOT_OPEN.json")

    s = sub.add_parser("diag")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--scores", default="results/mono_scores.npz")
    s.add_argument("--sae", action="append", help="the same name=path pairs as in mono")
    s.add_argument("--top_n", type=int, default=10)

    args = p.parse_args()
    {"diag": cmd_diag, "prepare": cmd_prepare, "train": cmd_train, "faithfulness": cmd_faithfulness, "mono": cmd_mono,
     "naming": cmd_naming, "score_labels": cmd_score_labels}[args.cmd](args)


if __name__ == "__main__":
    main()
