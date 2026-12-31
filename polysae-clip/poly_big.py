"""
poly_big.py - the larger PolySAE vs linear TopK run on CLIP ViT-B/16 layer-11 patch tokens.

Training images: every ImageNet validation image of the 900 classes that are NOT held out
(900 x 50 = 45,000 images). Test images: exactly the same 5,000 held-out images (100 other
classes x 50) as the small run, so the numbers are comparable.

To fit Kaggle's memory, each training image keeps its CLS token plus 63 random patch tokens
(64 of 197), so 45k images give 2.9M training tokens (4.4 GB in fp16), against 1.0M in the
small run. Evaluation always uses all 197 tokens of the held-out images.

One command does everything, in order of importance, and skips whatever is already done,
so running it again after a crash or disconnect resumes where it stopped:

  python -u poly_big.py run

  1. held-out cache (5,000 images, all tokens)          -> big50k/cache_heldout.pt
  2. training tokens, saved in shards of 5,000 images   -> big50k/tokens/
  3. topk_s0 and poly3_s0: train, then evaluate          (the main comparison)
  4. topk_s1, poly3_s1, topk_s2, poly3_s2                (seeds)
  5. interactions of poly3_s0
  6. poly1_s0                                            (factorisation control)
  After every step: results_poly_50k/summary.json and results_poly_50k.zip are refreshed.

Needs sae_study.py, mini_patchsae.py, imagenet_classnames.txt and poly_patchsae.py next to it.
"""

import argparse
import io
import json
import random
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import poly_patchsae as P
from mini_patchsae import train_sae

S = P.S
WORK = Path("big50k")
TOK_DIR = WORK / "tokens"
SAE_DIR = Path("saes_50k")
RES = Path("results_poly_50k")
ZIP = Path("results_poly_50k.zip")
HELDOUT = WORK / "cache_heldout.pt"
DS = "evanarlian/imagenet_1k_resized_256"
SHARD = 5000
TOK_PER_IMG = 64
DRY = False


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# Class sets: reproduce sae_study's choices without needing the old cache files
# ----------------------------------------------------------------------------
def small_train_classes():
    """The 100 classes of cache_100cls.pt (sae_study prepare, seed 0)."""
    return sorted(random.Random(0).sample(list(range(1000)), 100))


def heldout_classes():
    """The 100 classes of cache_heldout.pt (seed 1, excluding the seed-0 classes)."""
    ex = set(small_train_classes())
    pool = [i for i in range(1000) if i not in ex]
    return sorted(random.Random(1).sample(pool, 100))


# ----------------------------------------------------------------------------
# Step 1: held-out cache, exactly as in the small run
# ----------------------------------------------------------------------------
def build_heldout():
    if HELDOUT.exists():
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if DRY:
        return _fake_cache(HELDOUT, heldout_classes())
    ex_file = WORK / "seed0_classes.pt"
    torch.save({"label_ids": torch.tensor(small_train_classes())}, ex_file)
    tmp = WORK / "cache_heldout.tmp.pt"
    S.cmd_prepare(argparse.Namespace(n_classes=100, per_class=50, layer=11, seed=1, cache=str(tmp),
                                     exclude_classes_from=str(ex_file)))
    got = sorted(set(torch.load(tmp, weights_only=False)["label_ids"].tolist()))
    assert got == heldout_classes(), "held-out classes differ from the small run's"
    tmp.rename(HELDOUT)


# ----------------------------------------------------------------------------
# Step 2: training tokens from the validation images of the other 900 classes
# ----------------------------------------------------------------------------
def stream_val():
    """Yields (label, jpeg bytes) in the dataset's fixed order."""
    if DRY:
        rng = random.Random(0)
        for _ in range(int(DRY_N * 1000 / 900) + 50):
            yield rng.randrange(1000), b""
        return
    from datasets import load_dataset, Image as HFImage
    ds = load_dataset(DS, split="val", streaming=True).cast_column("image", HFImage(decode=False))
    for item in ds:
        yield item["label"], item["image"]["bytes"]


class Encoder:
    def __init__(self, dev):
        self.dev = dev
        if DRY:
            return
        from transformers import CLIPImageProcessor, CLIPVisionModel
        self.proc = CLIPImageProcessor.from_pretrained(S.MODEL)
        self.model = CLIPVisionModel.from_pretrained(S.MODEL).to(dev).eval()

    @torch.no_grad()
    def __call__(self, jpegs):
        """(n, 197, 768) float32 layer-11 activations, same settings as sae_study prepare."""
        if DRY:
            return _fake_acts(len(jpegs))
        from PIL import Image
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in jpegs]
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.dev)
        return self.model(pixel_values=px, output_hidden_states=True).hidden_states[11].float()


def build_tokens(n_target):
    TOK_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = TOK_DIR / "DONE"
    if done_marker.exists():
        return
    shards = sorted(TOK_DIR.glob("shard_*.pt"))
    skip_to, n_have = 0, 0
    if shards:
        last = torch.load(shards[-1], weights_only=False)
        skip_to = last["stream_pos"]
        n_have = sum(torch.load(s, weights_only=False)["tokens"].shape[0] for s in shards)
        log(f"Resuming training tokens: {len(shards)} shards, {n_have} images, stream position {skip_to}")
    held = set(heldout_classes())
    enc = Encoder(S.device_name())
    buf_tok, buf_lab, batch_b, batch_l = [], [], [], []
    t0 = time.time()

    def flush_batch(pos):
        acts = enc(batch_b)                                       # (n, 197, 768)
        g = torch.Generator().manual_seed(pos)                    # fixed patch choice per batch
        n = acts.shape[0]
        pick = torch.stack([torch.randperm(196, generator=g)[:TOK_PER_IMG - 1] + 1 for _ in range(n)])
        pick = torch.cat([torch.zeros(n, 1, dtype=torch.long), pick], 1).to(acts.device)
        sel = torch.gather(acts, 1, pick[..., None].expand(-1, -1, acts.shape[-1]))
        buf_tok.append(sel.half().cpu())
        buf_lab.extend(batch_l)
        batch_b.clear(); batch_l.clear()

    def save_shard(pos):
        nonlocal n_have
        tok = torch.cat(buf_tok)
        path = TOK_DIR / f"shard_{len(list(TOK_DIR.glob('shard_*.pt'))):03d}.pt"
        torch.save({"tokens": tok, "labels": list(buf_lab), "stream_pos": pos}, str(path) + ".tmp")
        Path(str(path) + ".tmp").rename(path)
        n_have += tok.shape[0]
        rate = (n_have) / max(time.time() - t0, 1)
        log(f"  saved {path.name}: {n_have}/{n_target} images ({rate:.0f} img/s this session)")
        buf_tok.clear(); buf_lab.clear()

    pos = 0
    for pos, (label, jpeg) in enumerate(stream_val(), start=1):
        if pos <= skip_to:
            continue
        if label in held:
            continue
        batch_b.append(jpeg); batch_l.append(label)
        if len(batch_b) == 250:
            flush_batch(pos)
            if sum(t.shape[0] for t in buf_tok) >= SHARD:
                save_shard(pos)
        if n_have + sum(t.shape[0] for t in buf_tok) + len(batch_b) >= n_target:
            break
    if batch_b:
        flush_batch(pos)
    if buf_tok:
        save_shard(pos)
    done_marker.write_text(str(n_have))
    log(f"Training tokens done: {n_have} images, {n_have * TOK_PER_IMG:,} tokens")
    del enc
    torch.cuda.empty_cache() if torch.cuda.is_available() else None


def load_tokens():
    shards = sorted(TOK_DIR.glob("shard_*.pt"))
    tok = torch.cat([torch.load(s, weights_only=False)["tokens"] for s in shards])
    labels = sum((torch.load(s, weights_only=False)["labels"] for s in shards), [])
    assert not set(labels) & set(heldout_classes()), "held-out classes leaked into training"
    log(f"Loaded {tok.shape[0]} training images from {len(set(labels))} classes, "
        f"{tok.shape[0] * tok.shape[1]:,} tokens")
    return tok.reshape(-1, tok.shape[-1])


# ----------------------------------------------------------------------------
# Steps 3-6: train and evaluate one SAE
# ----------------------------------------------------------------------------
_tokens = None


def get_tokens():
    global _tokens
    if _tokens is None:
        _tokens = load_tokens()
    return _tokens


def train(name, epochs):
    out = SAE_DIR / name
    if (out / "sae.pt").exists():
        return
    tokens = get_tokens()
    kind, seed = re.match(r"(topk|poly\d)_s(\d+)", name).groups()
    seed = int(seed)
    log(f"Training {name} on {len(tokens):,} tokens, {epochs} epochs")
    tmp = SAE_DIR / (name + ".tmp")
    if kind == "topk":
        torch.manual_seed(seed)
        norms = torch.cat([tokens[i:i + 100_000].float().norm(dim=-1) for i in range(0, len(tokens), 100_000)])
        scale = norms.mean() / tokens.shape[-1] ** 0.5
        targs = argparse.Namespace(expansion=8, k=32, l1=None, lr=4e-4, epochs=epochs, batch_size=1024)
        sae = train_sae(tokens, scale, targs, S.device_name())
        tmp.mkdir(parents=True, exist_ok=True)
        a = dict(vars(targs), seed=seed, layer=11, model=S.MODEL, n_tokens=len(tokens))
        torch.save({"state_dict": sae.state_dict(), "scale": scale, "args": a}, tmp / "sae.pt")
    else:
        pargs = argparse.Namespace(order=int(kind[-1]), r1=768, r2=64, r3=64, expansion=8, k=32, lr=4e-4,
                                   epochs=epochs, batch_size=1024, seed=seed, out=str(tmp))
        P.train_poly(tokens, pargs, 11, S.MODEL)
    tmp.rename(out)


class Evaluator:
    def __init__(self):
        self.dev = S.device_name()
        self.c = S.load_cache(HELDOUT)
        y = self.c["label_ids"]
        classes = sorted(set(y.tolist()))
        self.y = torch.tensor([classes.index(v) for v in y.tolist()])
        self.n_cls = len(classes)
        self.tr, self.te = P._split(self.y.tolist(), 0.2, 0)        # same split as the small run
        self.clip = None
        RES.mkdir(parents=True, exist_ok=True)
        if not DRY:
            from transformers import CLIPModel, CLIPTokenizer
            self.clip = CLIPModel.from_pretrained(S.MODEL).to(self.dev).eval()
            tok = CLIPTokenizer.from_pretrained(S.MODEL)
            self.W = S.text_classifier(self.clip, tok, S.classnames(), self.dev).cpu()
        self.clean = self._clean()

    @torch.no_grad()
    def _zero_shot(self, fn=None):
        if fn is None:
            emb = S.image_embeddings(self.clip, self.c["pixels"], self.dev)
        else:
            with S.Splice(self.clip, self.c["layer"], fn):
                emb = S.image_embeddings(self.clip, self.c["pixels"], self.dev)
        logits = 100 * emb @ self.W.T
        return logits, logits.argmax(1), emb

    def _probe(self, X):
        with torch.enable_grad():
            return P.train_probe(X[self.tr].float(), self.y[self.tr], X[self.te].float(), self.y[self.te],
                                 self.n_cls, self.dev)

    def _clean(self):
        path = RES / "reference.json"
        if path.exists() and (RES / "clean_logits.pt").exists():
            return torch.load(RES / "clean_logits.pt")
        acts = self.c["acts"]
        raw_max = torch.cat([acts[i:i + 256, 1:].float().amax(1) for i in range(0, len(acts), 256)])
        raw_mean = torch.cat([acts[i:i + 256, 1:].float().mean(1) for i in range(0, len(acts), 256)])
        ref = {"probe_raw_max": self._probe(raw_max), "probe_raw_mean": self._probe(raw_mean)}
        clean = None
        if self.clip is not None:
            logits, pred, emb = self._zero_shot()
            y = self.c["label_ids"]
            ref["clean_top1"] = (pred == y).float().mean().item()
            mean_tok = acts.float().mean(0).to(self.dev)
            _, pred_f, _ = self._zero_shot(lambda h: mean_tok.to(h.dtype).expand_as(h).clone())
            ref["mean_ablation_top1"] = (pred_f == y).float().mean().item()
            clean = {"logits": logits, "pred": pred, "emb": emb}
            torch.save(clean, RES / "clean_logits.pt")
        S.save_json(ref, path)
        log(f"Reference: {ref}")
        return clean

    @torch.no_grad()
    def __call__(self, name):
        path = RES / f"eval_{name}.json"
        if path.exists():
            return
        sae, scale, info = S.load_sae(SAE_DIR / name / "sae.pt", self.dev)
        row = {"name": name, "info": info, **S.sae_stats(sae, scale, self.c["acts"], self.dev)}
        if self.clip is not None:
            logits, pred, emb = self._zero_shot(S.sae_recon_fn(sae, scale))
            y = self.c["label_ids"]
            row["top1"] = (pred == y).float().mean().item()
            row["top5"] = (logits.topk(5, dim=1).indices == y[:, None]).any(1).float().mean().item()
            row["agrees_with_clean"] = (pred == self.clean["pred"]).float().mean().item()
            row["kl_to_clean"] = F.kl_div(logits.log_softmax(1), self.clean["logits"].log_softmax(1),
                                          log_target=True, reduction="batchmean").item()
        X = S.latent_img_scores(sae, scale, self.c["acts"], self.dev).float()
        X = X[:, (X > 0).any(0)]
        pr = self._probe(X)
        row["probe_acc"], row["probe_f1"] = pr["accuracy"], pr["macro_f1"]
        ck = torch.load(SAE_DIR / name / "sae.pt", weights_only=False)
        if "log" in ck:
            row["train_log_last"] = ck["log"][-1]
        S.save_json(row, path)
        log(f"Eval {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items() if isinstance(v, float)))
        del sae
        torch.cuda.empty_cache() if torch.cuda.is_available() else None


# ----------------------------------------------------------------------------
# Summary and zip
# ----------------------------------------------------------------------------
def summary():
    rows = [json.loads(p.read_text()) for p in sorted(RES.glob("eval_*.json"))]
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = re.sub(r"_s\d+$", "", r["name"])
        for k in ("top1", "kl_to_clean", "variance_explained", "L0", "probe_acc", "probe_f1"):
            if k in r:
                groups[g][k].append(r[k])
        if "train_log_last" in r:
            groups[g]["poly_to_linear"].append(r["train_log_last"]["poly_to_linear_norm"])

    def f(v, pct=True):
        if not v:
            return f"{'':>14s}"
        m, s = float(np.mean(v)), float(np.std(v))
        return f"{m:6.1%} ± {s:4.1%}" if pct else f"{m:6.3f} ± {s:5.3f}"

    ref = json.loads((RES / "reference.json").read_text()) if (RES / "reference.json").exists() else {}
    lines = [f"45k training images (900 classes), tested on the 5,000 held-out images (100 classes)",
             f"clean CLIP top-1 {ref.get('clean_top1', float('nan')):.1%}, mean-ablation floor "
             f"{ref.get('mean_ablation_top1', float('nan')):.1%}, probe on raw tokens (max-pool) "
             f"{ref.get('probe_raw_max', {}).get('accuracy', float('nan')):.1%}",
             f" {'model':8s} | {'n':>2s} | {'zero-shot top-1':>15s} | {'KL to clean':>15s} | {'var. expl.':>14s} | "
             f"{'probe acc':>14s} | {'probe F1':>14s} | {'|poly|/|lin|':>15s}"]
    table = []
    for g in sorted(groups):
        d = groups[g]
        n = max(len(v) for v in d.values())
        lines.append(f" {g:8s} | {n:2d} | {f(d['top1'])}  | {f(d['kl_to_clean'], False)} | "
                     f"{f(d['variance_explained'])} | {f(d['probe_acc'])} | {f(d['probe_f1'])} | "
                     f"{f(d['poly_to_linear'], False)}")
        table.append({"model": g, "n_seeds": n, **{k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items() if v}})
    text = "\n".join(lines)
    print("\n" + text + "\n", flush=True)
    (RES / "summary.txt").write_text(text + "\n")
    S.save_json({"reference": ref, "table": table}, RES / "summary.json")


def make_zip():
    if ZIP.exists():
        ZIP.unlink()
    subprocess.run(["zip", "-q", "-r", str(ZIP), str(RES), str(SAE_DIR)], check=False)
    log(f"Refreshed {ZIP} ({ZIP.stat().st_size / 1e6:.0f} MB)" if ZIP.exists() else "zip failed")


# ----------------------------------------------------------------------------
def cmd_run(args):
    t0 = time.time()
    log("Step 1/6: held-out cache")
    build_heldout()
    log("Step 2/6: training tokens")
    build_tokens(args.n_images)
    ev = Evaluator()
    plan = [("3/6 main comparison", ["topk_s0", "poly3_s0"]),
            ("4/6 more seeds", ["topk_s1", "poly3_s1", "topk_s2", "poly3_s2"])]
    for title, names in plan:
        log(f"Step {title}")
        for n in names:
            train(n, args.epochs)
            ev(n)
            summary(); make_zip()
    log("Step 5/6: interactions of poly3_s0")
    out = RES / "interactions"
    if not (out / "interactions.json").exists():
        del ev
        P.cmd_interactions(argparse.Namespace(cache=str(HELDOUT), sae=f"poly3_s0={SAE_DIR / 'poly3_s0' / 'sae.pt'}",
                                              n_images=1000, min_count=5, n_pairs=20, n_show=6, seed=0,
                                              out=str(out)))
        make_zip()
        ev = Evaluator()
    log("Step 6/6: factorisation control poly1_s0")
    train("poly1_s0", args.epochs)
    ev("poly1_s0")
    summary(); make_zip()
    log(f"All done in {(time.time() - t0) / 60:.0f} min. Download {ZIP}.")


# ----------------------------------------------------------------------------
# Dry run helpers (fake data, for testing the pipeline without CLIP or ImageNet)
# ----------------------------------------------------------------------------
DRY_N = 2000
_DIC = None


def _fake_acts(n):
    global _DIC
    if _DIC is None:
        _DIC = torch.randn(400, 768, generator=torch.Generator().manual_seed(1))
    z = (torch.rand(n * 197, 400) < 0.03).float() * torch.rand(n * 197, 400) * 3
    return (z @ _DIC + 0.1 * torch.randn(n * 197, 768)).reshape(n, 197, 768)


def _fake_cache(path, classes):
    n = 500
    labs = [classes[i % len(classes)] for i in range(n)]
    names = S.classnames()
    torch.save({"acts": _fake_acts(n).half(), "pixels": torch.randn(n, 3, 224, 224).half(),
                "label_ids": torch.tensor(labs), "labels": [names[i] for i in labs],
                "layer": 11, "model": S.MODEL}, path)


def main():
    global DRY, DRY_N
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--n_images", type=int, default=45_000, help="training images (max 45,000 from val)")
    s.add_argument("--epochs", type=int, default=5)
    s.add_argument("--dry_run", type=int, default=0, help="test with this many fake images, no CLIP")
    sub.add_parser("summary")
    args = p.parse_args()
    if args.cmd == "summary":
        return summary()
    if args.dry_run:
        DRY, DRY_N = True, args.dry_run
    cmd_run(args)


if __name__ == "__main__":
    main()
