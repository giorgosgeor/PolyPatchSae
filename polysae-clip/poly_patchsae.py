"""
poly_patchsae.py - PolySAE (polynomial decoder, Koromilas, Demou et al., ICML 2026) on CLIP
ViT-B/16 patch tokens, the PatchSAE setting, compared with a linear TopK SAE.

It reuses sae_study.py for the data cache, CLIP splicing and the zero-shot test, so put this
file next to sae_study.py, mini_patchsae.py and imagenet_classnames.txt.

Model (shared-U PolySAE, the paper's Eq. 2-3):
    z     = TopK(ReLU(W_enc^T (x - b_dec) + b_enc))          same encoder as our linear SAE
    a     = z U                    U: d_sae x R1, orthonormal columns (QR after every step)
    x_hat = b_dec + a C1^T + l2 (a[:, :R2])^2 C2^T + l3 (a[:, :R3])^3 C3^T
Two latents i, j that fire together add the interaction direction 2 * l2 * C2 (U_i * U_j)
(plus cubic terms). With l2 = l3 = 0 it is an ordinary (factorised) linear SAE.

Sub-commands:
  train         train a PolySAE (--order 1, 2 or 3) on a sae_study cache
  faithfulness  sae_study's zero-shot splice test, but it can also load PolySAE checkpoints
  probe         linear probe (100-way class) on max-pooled latent codes, train/test split
  interactions  strongest interacting latent pairs, their link to co-occurrence, and pictures
  summary       one table, mean +- std over seeds, from faithfulness.json and probe.json
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sae_study as S


# ----------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------
class PolySAE(nn.Module):
    def __init__(self, d_in, d_sae, k, order=3, ranks=(768, 64, 64)):
        super().__init__()
        R1, R2, R3 = ranks
        self.k, self.order, self.ranks = k, order, tuple(ranks)
        U = torch.empty(d_sae, R1)
        nn.init.orthogonal_(U)
        self.U = nn.Parameter(U)
        # C1 scaled so the linear decoder rows U_i C1^T have norm ~1, like our linear SAE
        sd = (d_sae / (d_in * R1)) ** 0.5
        self.C1 = nn.Parameter(torch.randn(d_in, R1) * sd)
        # higher-order terms start small, so training starts close to the linear SAE
        self.C2 = nn.Parameter(torch.randn(d_in, R2) * sd * 0.1)
        self.C3 = nn.Parameter(torch.randn(d_in, R3) * sd * 0.1)
        self.lambda2 = nn.Parameter(torch.tensor(-0.5 if order >= 2 else 0.0), requires_grad=order >= 2)
        self.lambda3 = nn.Parameter(torch.tensor(0.5 if order >= 3 else 0.0), requires_grad=order >= 3)
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.W_enc = nn.Parameter(F.normalize(self.U.data @ self.C1.data.T, dim=1).T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))

    @property
    def W_dec(self):
        """(d_sae, d_in) linear part of the decoder. sae_study uses it for shapes and for the
        single-latent ablation / steering directions."""
        return self.U @ self.C1.T

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        top = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, top.indices, F.relu(top.values))
        return z

    def decode_parts(self, z):
        R1, R2, R3 = self.ranks
        a = z @ self.U
        y1 = a @ self.C1.T
        y2 = (a[..., :R2] ** 2) @ self.C2.T * self.lambda2 if self.order >= 2 else torch.zeros_like(y1)
        y3 = (a[..., :R3] ** 3) @ self.C3.T * self.lambda3 if self.order >= 3 else torch.zeros_like(y1)
        return y1, y2, y3

    def decode(self, z):
        y1, y2, y3 = self.decode_parts(z)
        return self.b_dec + y1 + y2 + y3

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def orthogonalize_U(self):
        Q, R = torch.linalg.qr(self.U.data, mode="reduced")
        s = torch.sign(torch.diagonal(R))
        s[s == 0] = 1
        self.U.data = Q * s

    @torch.no_grad()
    def interaction_dirs(self, i, j):
        """(len(i), d_in) quadratic interaction direction of each latent pair (i, j), per unit
        of z_i * z_j: 2 * lambda2 * C2 (U_i * U_j)[:R2]."""
        R2 = self.ranks[1]
        return 2 * self.lambda2 * (self.U[i, :R2] * self.U[j, :R2]) @ self.C2.T


# ----------------------------------------------------------------------------
# Loading: ours (PolySAE), plus everything sae_study.load_sae already handles
# ----------------------------------------------------------------------------
_orig_load_sae = S.load_sae


def load_any_sae(path, device):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:                                  # e.g. the authors' PatchSAE pickle
        ck = None
    if isinstance(ck, dict) and ck.get("poly"):
        a = ck["args"]
        sd = ck["state_dict"]
        d_in, d_sae = sd["W_enc"].shape
        sae = PolySAE(d_in, d_sae, a["k"], a["order"], a["ranks"])
        sae.load_state_dict(sd)
        info = {"type": f"PolySAE order {a['order']}, TopK k={a['k']}", "d_sae": d_sae,
                "lambda2": round(sae.lambda2.item(), 4), "lambda3": round(sae.lambda3.item(), 4)}
        return sae.to(device).eval(), float(ck["scale"]), info
    return _orig_load_sae(path, device)


S.load_sae = load_any_sae          # sae_study's faithfulness / mono / naming now accept PolySAE


# ----------------------------------------------------------------------------
# train
# ----------------------------------------------------------------------------
def cmd_train(args):
    c = S.load_cache(args.cache)
    tokens = c["acts"].reshape(-1, c["acts"].shape[-1])
    train_poly(tokens, args, c["layer"], c["model"])


def train_poly(tokens, args, layer, model):
    """tokens: (n_tokens, 768) float16. Trains a PolySAE and saves args.out/sae.pt."""
    torch.manual_seed(args.seed)
    dev = S.device_name()
    # same scale and b_dec initialisation as sae_study train (our linear TopK)
    norms = torch.cat([tokens[i:i + 100_000].float().norm(dim=-1) for i in range(0, len(tokens), 100_000)])
    scale = (norms.mean() / tokens.shape[-1] ** 0.5).item()
    d_in = tokens.shape[1]
    d_sae = d_in * args.expansion
    ranks = (min(args.r1, d_in), args.r2, args.r3)
    sae = PolySAE(d_in, d_sae, args.k, args.order, ranks).to(dev)
    mean = sum(tokens[i:i + 100_000].float().sum(0) for i in range(0, len(tokens), 100_000))
    sae.b_dec.data = (mean / len(tokens) / scale).to(dev)
    opt = torch.optim.Adam([p for p in sae.parameters() if p.requires_grad], lr=args.lr)

    print(f"Training PolySAE order {args.order}: {d_in} -> {d_sae} latents, TopK k={args.k}, "
          f"ranks {ranks}, {len(tokens):,} tokens, seed {args.seed}")
    log = []
    for epoch in range(args.epochs):
        perm = torch.randperm(len(tokens))
        tot = defaultdict(float)
        n = 0
        for i in range(0, len(tokens), args.batch_size):
            x = tokens[perm[i:i + args.batch_size]].to(dev).float() / scale
            z = sae.encode(x)
            y1, y2, y3 = sae.decode_parts(z)
            x_hat = sae.b_dec + y1 + y2 + y3
            mse = (x_hat - x).pow(2).sum(-1).mean()
            opt.zero_grad()
            mse.backward()
            torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
            opt.step()
            sae.orthogonalize_U()
            with torch.no_grad():
                b = len(x)
                tot["mse"] += mse.item() * b
                tot["var"] += (x - x.mean(0)).pow(2).sum(-1).mean().item() * b
                tot["l0"] += (z > 0).float().sum(-1).mean().item() * b
                lin = y1.norm(dim=-1).mean().item()
                tot["poly_share"] += ((y2 + y3).norm(dim=-1).mean().item() / max(lin, 1e-8)) * b
                n += b
        row = {"epoch": epoch + 1, "variance_explained": 1 - tot["mse"] / tot["var"], "L0": tot["l0"] / n,
               "poly_to_linear_norm": tot["poly_share"] / n,
               "lambda2": sae.lambda2.item(), "lambda3": sae.lambda3.item()}
        log.append(row)
        print(f"  epoch {epoch + 1:2d}/{args.epochs}  variance explained {row['variance_explained']:6.1%}  "
              f"L0 {row['L0']:5.1f}  |poly terms| / |linear term| {row['poly_to_linear_norm']:.3f}  "
              f"lambda2 {row['lambda2']:+.3f}  lambda3 {row['lambda3']:+.3f}")
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    a = dict(k=args.k, order=args.order, ranks=list(ranks), expansion=args.expansion, lr=args.lr,
             epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, layer=layer, model=model)
    torch.save({"poly": True, "state_dict": sae.state_dict(), "scale": scale, "args": a, "log": log}, out / "sae.pt")
    print(f"Saved {out}/sae.pt")


# ----------------------------------------------------------------------------
# faithfulness: sae_study's own test (load_sae is patched above)
# ----------------------------------------------------------------------------
def cmd_faithfulness(args):
    S.cmd_faithfulness(args)


# ----------------------------------------------------------------------------
# probe: linear classifier on image-level latent codes
# ----------------------------------------------------------------------------
def _split(labels, test_frac, seed):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    by = defaultdict(list)
    for i, y in enumerate(labels):
        by[y].append(i)
    for y in sorted(by):
        idx = rng.permutation(by[y])
        n_te = max(1, int(round(len(idx) * test_frac)))
        te += idx[:n_te].tolist()
        tr += idx[n_te:].tolist()
    return np.array(tr), np.array(te)


def _macro_f1(pred, y, n_cls):
    f1 = []
    for c in range(n_cls):
        tp = ((pred == c) & (y == c)).sum().item()
        fp = ((pred == c) & (y != c)).sum().item()
        fn = ((pred != c) & (y == c)).sum().item()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1))


def train_probe(Xtr, ytr, Xte, yte, n_cls, dev, steps=300, wd=1e-4, lr=1e-2):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = ((Xtr - mu) / sd).to(dev), ((Xte - mu) / sd).to(dev)
    ytr, yte = ytr.to(dev), yte.to(dev)
    lin = nn.Linear(Xtr.shape[1], n_cls).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = F.cross_entropy(lin(Xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = lin(Xte).argmax(1)
    return {"accuracy": (pred == yte).float().mean().item(), "macro_f1": _macro_f1(pred, yte, n_cls)}


@torch.no_grad()
def cmd_probe(args):
    dev = S.device_name()
    c = S.load_cache(args.cache)
    classes = sorted(set(c["label_ids"].tolist()))
    remap = {y: i for i, y in enumerate(classes)}
    y = torch.tensor([remap[v] for v in c["label_ids"].tolist()])
    tr, te = _split(y.tolist(), args.test_frac, args.seed)
    print(f"Probe: {len(classes)} classes, {len(tr)} train / {len(te)} test images")
    rows = []

    def run(name, X, extra=None):
        with torch.enable_grad():
            r = train_probe(X[tr].float(), y[tr], X[te].float(), y[te], len(classes), dev)
        r = {"name": name, **r, **(extra or {})}
        print(f"  {name:28s} accuracy {r['accuracy']:6.1%}   macro-F1 {r['macro_f1']:6.1%}")
        rows.append(r)

    # reference: the raw layer-11 patch tokens, max-pooled and mean-pooled (768 dims)
    D = c["acts"].shape[-1]
    raw_max = torch.cat([c["acts"][i:i + 256, 1:].float().amax(1) for i in range(0, len(c["acts"]), 256)])
    raw_mean = torch.cat([c["acts"][i:i + 256, 1:].float().mean(1) for i in range(0, len(c["acts"]), 256)])
    run("raw tokens (max-pool)", raw_max)
    run("raw tokens (mean-pool)", raw_mean)
    for name, path in S.parse_sae_args(args.sae):
        sae, scale, info = S.load_sae(path, dev)
        X = S.latent_img_scores(sae, scale, c["acts"], dev).float()
        X = X[:, (X > 0).any(0)]                      # drop latents that never fire here
        run(name, X, {"info": info, "n_features": X.shape[1]})
        del sae
    Path(args.out).mkdir(exist_ok=True, parents=True)
    S.save_json(rows, Path(args.out) / "probe.json")


# ----------------------------------------------------------------------------
# interactions: which latent pairs does the polynomial decoder bind, and how does that
# relate to how often they fire together?
# ----------------------------------------------------------------------------
@torch.no_grad()
def cmd_interactions(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dev = S.device_name()
    c = S.load_cache(args.cache)
    sae, scale, info = S.load_sae(args.sae.partition("=")[2] or args.sae, dev)
    assert isinstance(sae, PolySAE) and sae.order >= 2, "interactions needs a PolySAE of order 2 or 3"
    print(info)
    N, T, D = c["acts"].shape
    d_sae = sae.W_enc.shape[1]

    # 1. co-activation counts and mean interaction contribution, on a sample of patch tokens
    g = torch.Generator().manual_seed(args.seed)
    img_idx = torch.randperm(N, generator=g)[:args.n_images]
    counts = torch.zeros(d_sae, dtype=torch.float64)
    # dense d_sae x d_sae accumulators (6144^2 floats = 150 MB each), indexed by i * d_sae + j, i < j
    pair_count = torch.zeros(d_sae * d_sae, device=dev)
    pair_contrib = torch.zeros(d_sae * d_sae, device=dev)
    ii, jj = torch.triu_indices(sae.k, sae.k, 1, device=dev)
    for s in range(0, len(img_idx), 16):
        x = c["acts"][img_idx[s:s + 16], 1:].reshape(-1, D).to(dev).float() / scale
        z = sae.encode(x)
        vals, ids = z.topk(sae.k, dim=-1)
        counts += (z > 0).sum(0).double().cpu()
        a, b = ids[:, ii].reshape(-1), ids[:, jj].reshape(-1)
        va, vb = vals[:, ii].reshape(-1), vals[:, jj].reshape(-1)
        ok = (va > 0) & (vb > 0)
        a, b, va, vb = a[ok], b[ok], va[ok], vb[ok]
        key = torch.minimum(a, b).long() * d_sae + torch.maximum(a, b).long()
        pair_count.index_add_(0, key, torch.ones_like(va))
        pair_contrib.index_add_(0, key, va * vb)
    n_tok = len(img_idx) * (T - 1)
    n_pairs_seen = int((pair_count > 0).sum())
    keys_t = (pair_count >= args.min_count).nonzero().squeeze(1)
    cnt = pair_count[keys_t].double().cpu().numpy()
    mean_prod = (pair_contrib[keys_t] / pair_count[keys_t]).double().cpu().numpy()
    keys = keys_t.cpu().numpy().astype(np.int64)
    del pair_count, pair_contrib
    print(f"{n_pairs_seen:,} co-firing pairs on {n_tok:,} tokens, {len(keys):,} with >= {args.min_count} co-firings")
    i_idx = torch.from_numpy(keys // d_sae).to(dev)
    j_idx = torch.from_numpy(keys % d_sae).to(dev)
    w = torch.cat([sae.interaction_dirs(i_idx[s:s + 50_000], j_idx[s:s + 50_000]).norm(dim=-1)
                   for s in range(0, len(keys), 50_000)]).cpu().numpy()
    p_i, p_j = counts[keys // d_sae].numpy() / n_tok, counts[keys % d_sae].numpy() / n_tok
    pmi = np.log((cnt / n_tok) / (p_i * p_j + 1e-12) + 1e-12)
    strength = w * mean_prod                            # typical size of the added vector, SAE units
    corr = {"pearson_weight_vs_cofire_count": float(np.corrcoef(w, cnt)[0, 1]),
            "spearman_weight_vs_cofire_count": float(S._spearman(w, cnt)),
            "spearman_weight_vs_pmi": float(S._spearman(w, pmi)),
            "spearman_strength_vs_cofire_count": float(S._spearman(strength, cnt))}
    print("How much do interaction weights follow co-occurrence? (paper on GPT-2: r = 0.06)")
    for k_, v in corr.items():
        print(f"  {k_:38s} {v:+.3f}")

    # 2. strongest pairs, and pictures: images where both fire vs only one fires
    order = np.argsort(-strength)[:args.n_pairs]
    img_scores = S.latent_img_scores(sae, scale, c["acts"], dev).float()      # (N, d_sae) max-pool
    out = Path(args.out)
    (out / "pairs").mkdir(exist_ok=True, parents=True)
    labels = c["labels"]
    pairs = []
    for rank, o in enumerate(order):
        i, j = int(keys[o] // d_sae), int(keys[o] % d_sae)
        both = (img_scores[:, i] * img_scores[:, j])
        only_i = img_scores[:, i] * (img_scores[:, j] == 0)
        only_j = img_scores[:, j] * (img_scores[:, i] == 0)
        rows = [("both", both, None), (f"only {i}", only_i, i), (f"only {j}", only_j, j)]
        fig, axes = plt.subplots(3, args.n_show, figsize=(2 * args.n_show, 6.6))
        rec = {"rank": rank + 1, "latent_i": i, "latent_j": j, "cofire_count": int(cnt[o]),
               "pmi": float(pmi[o]), "weight": float(w[o]), "strength": float(strength[o])}
        for r, (title, score, unit) in enumerate(rows):
            top = score.topk(args.n_show).indices
            rec[title.split()[0] + "_classes"] = [labels[t] for t in top.tolist() if score[t] > 0]
            if unit is None:
                heat = (S.latent_patches(sae, scale, c["acts"], top, i, dev) *
                        S.latent_patches(sae, scale, c["acts"], top, j, dev))
            else:
                heat = S.latent_patches(sae, scale, c["acts"], top, unit, dev)
            for col, t in enumerate(top.tolist()):
                ax = axes[r, col]
                img = (c["pixels"][t].float() * S.STD_PX + S.MEAN_PX).clamp(0, 1).permute(1, 2, 0).numpy()
                ax.imshow(img)
                if score[t] > 0:
                    h = heat[col].reshape(14, 14).numpy()
                    ax.imshow(np.kron(h / (h.max() + 1e-8), np.ones((16, 16))), cmap="jet", alpha=0.4)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(labels[t][:18] if score[t] > 0 else "(none)", fontsize=7)
            axes[r, 0].set_ylabel(title, fontsize=9)
        fig.suptitle(f"pair {rank + 1}: latents {i} x {j}  (co-fire {int(cnt[o])}, strength {strength[o]:.2f})",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "pairs" / f"pair_{rank + 1:02d}_{i}_{j}.png", dpi=90)
        plt.close(fig)
        pairs.append(rec)

    # 3. scatter: interaction weight vs co-firing count
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(cnt, w, s=3, alpha=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("co-firing count (patch tokens)")
    ax.set_ylabel("interaction weight |2 l2 C2 (U_i * U_j)|")
    ax.set_title(f"Spearman {corr['spearman_weight_vs_cofire_count']:+.2f}")
    fig.tight_layout(); fig.savefig(out / "interaction_vs_cooccurrence.png", dpi=110); plt.close(fig)
    S.save_json({"info": info, "n_tokens": n_tok, "n_pairs": int(len(keys)), "correlations": corr,
                 "top_pairs": pairs}, out / "interactions.json")
    print(f"Pictures of the top {len(pairs)} pairs in {out}/pairs/")


# ----------------------------------------------------------------------------
# summary: mean +- std over seeds
# ----------------------------------------------------------------------------
def cmd_summary(args):
    res = Path(args.results)
    faith = json.loads((res / "faithfulness.json").read_text()) if (res / "faithfulness.json").exists() else []
    probe = json.loads((res / "probe.json").read_text()) if (res / "probe.json").exists() else []
    groups = defaultdict(lambda: defaultdict(list))

    def group(name):
        return re.sub(r"_s\d+$", "", name.replace("SAE spliced: ", ""))

    for r in faith:
        if "info" not in r:
            continue
        g = group(r["condition"])
        for k in ("top1", "top5", "kl_to_clean", "variance_explained", "L0"):
            groups[g][k].append(r[k])
    for r in probe:
        g = group(r["name"])
        groups[g]["probe_acc"].append(r["accuracy"])
        groups[g]["probe_f1"].append(r["macro_f1"])
    for r in faith:
        if "info" not in r:
            print(f"  {r['condition']:34s} zero-shot top-1 {r['top1']:6.1%}")

    def f(v, pct=True):
        if not v:
            return f"{'':>14s}"
        m, s = np.mean(v), np.std(v)
        return f"{m:6.1%} ± {s:4.1%}" if pct else f"{m:6.2f} ± {s:5.2f}"

    print(f"\n {'model':24s} | {'n':>2s} | {'zero-shot top-1':>15s} | {'KL to clean':>13s} | "
          f"{'var. expl.':>14s} | {'L0':>13s} | {'probe acc':>14s} | {'probe F1':>14s}")
    table = []
    for g, d in groups.items():
        n = max(len(v) for v in list(d.values()))
        print(f" {g:24s} | {n:2d} | {f(d['top1'])} | {f(d['kl_to_clean'], False)} | "
              f"{f(d['variance_explained'])} | {f(d['L0'], False)} | {f(d['probe_acc'])} | {f(d['probe_f1'])}")
        table.append({"model": g, "n_seeds": n, **{k: [float(np.mean(v)), float(np.std(v))] for k, v in d.items() if v}})
    S.save_json(table, res / "summary.json")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("train")
    s.add_argument("--cache", default="cache_100cls.pt")
    s.add_argument("--order", type=int, default=3, choices=[1, 2, 3])
    s.add_argument("--r1", type=int, default=768)
    s.add_argument("--r2", type=int, default=64)
    s.add_argument("--r3", type=int, default=64)
    s.add_argument("--expansion", type=int, default=8)
    s.add_argument("--k", type=int, default=32)
    s.add_argument("--lr", type=float, default=4e-4)
    s.add_argument("--epochs", type=int, default=10)
    s.add_argument("--batch_size", type=int, default=1024)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="sae_poly3")

    s = sub.add_parser("faithfulness")
    s.add_argument("--cache", default="cache_heldout.pt")
    s.add_argument("--sae", action="append")
    s.add_argument("--out", default="results_poly")

    s = sub.add_parser("probe")
    s.add_argument("--cache", default="cache_heldout.pt")
    s.add_argument("--sae", action="append")
    s.add_argument("--test_frac", type=float, default=0.2)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results_poly")

    s = sub.add_parser("interactions")
    s.add_argument("--cache", default="cache_heldout.pt")
    s.add_argument("--sae", required=True, help="name=path/to/sae.pt (a PolySAE, order 2 or 3)")
    s.add_argument("--n_images", type=int, default=1000, help="images used for co-firing counts")
    s.add_argument("--min_count", type=int, default=5)
    s.add_argument("--n_pairs", type=int, default=20)
    s.add_argument("--n_show", type=int, default=6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results_poly/interactions")

    s = sub.add_parser("summary")
    s.add_argument("--results", default="results_poly")

    args = p.parse_args()
    {"train": cmd_train, "faithfulness": cmd_faithfulness, "probe": cmd_probe,
     "interactions": cmd_interactions, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
