"""Benchmark phase 1: supervised dual-view classifiers (B01-B04).

TopCam -> shared backbone -> f_top;  SideView -> the same backbone -> f_side;  f_top + f_side -> linear head -> type
logits; the type maps to L1 through the frozen taxonomy. No attention or cross-view fusion, no L1 head, no L3 head.

* Backbones (torchvision, ImageNet-1k weights): EfficientNet-B7 (IMAGENET1K_V1; global-average-pooled features before
  the classifier, 2560-d) and ViT-B/16 (IMAGENET1K_V1, trained at 224; the class-token output of the final LayerNorm,
  768-d). ViT runs at 384 x 384 with its position embeddings resized by torchvision's own interpolate_embeddings
  (bicubic), the supported way to change the input size; the network is otherwise unchanged.
* Preprocessing: letterbox to a square canvas filled with the normalisation mean (keeps the aspect ratio and the whole
  instrument; UFG-SIC images are square, so this is a plain resize), ImageNet mean / std of the weights.
* Training augmentation (fine-tuning only): small rotation (+-10 deg), translation (5%), brightness / contrast 0.1, the
  same for both views drawn independently. No crops, flips or strong geometric changes.
* Linear probe: the backbone is frozen and kept in eval mode (BatchNorm statistics never change); features are computed
  once with the deterministic preprocessing and only the linear head is trained (no augmentation, consistent with the
  cache). Fine-tuning: every parameter trains, BatchNorm in train mode.
* Optimiser AdamW (separate backbone / head learning rates), cosine schedule with linear warmup, cross-entropy.
"""
from __future__ import annotations

import contextlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BACKBONES = {
    "efficientnet_b7": {"family": "EfficientNet V1 B7", "weights": "EfficientNet_B7_Weights.IMAGENET1K_V1", "dim": 2560,
                        "feature": "global average pooling of features (before the classifier)", "pretraining": "ImageNet-1k"},
    "vit_b_16": {"family": "ViT-B/16", "weights": "ViT_B_16_Weights.IMAGENET1K_V1", "dim": 768,
                 "feature": "class token after the final encoder LayerNorm (before the head)", "pretraining": "ImageNet-1k"},
}
MODES = ("linear_probe", "finetune")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------- images
def letterbox(im, size: int):
    from PIL import Image
    im = im.convert("RGB")
    w, h = im.size
    s = size / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    canvas = Image.new("RGB", (size, size), tuple(round(255 * m) for m in MEAN))
    canvas.paste(im.resize((nw, nh), Image.Resampling.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    return canvas


def make_transform(train: bool, cfg: dict):
    from torchvision import transforms as T
    fill = tuple(round(255 * m) for m in MEAN)
    ops = []
    if train:
        a = cfg.get("augmentation") or {}
        ops += [T.RandomAffine(degrees=a.get("rotation_deg", 10), translate=(a.get("translate", 0.05),) * 2, fill=fill),
                T.ColorJitter(brightness=a.get("brightness", 0.1), contrast=a.get("contrast", 0.1))]
    ops += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(ops)


def load_pairs(items: list[dict], dataset_root: Path, size: int) -> list[dict]:
    """items: {sample_id, top, side, label}; images are letterboxed once and kept in memory."""
    from PIL import Image
    out = []
    for it in items:
        views = []
        for k in ("top", "side"):
            with Image.open(Path(dataset_root) / it[k]) as im:
                im.load()
                views.append(letterbox(im, size))
        out.append({**it, "images": views})
    return out


class PairDataset:
    def __init__(self, pairs: list[dict], transform):
        self.pairs, self.t = pairs, transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p = self.pairs[i]
        return self.t(p["images"][0]), self.t(p["images"][1]), int(p["label"] if p.get("label") is not None else -1), i


# ----------------------------------------------------------------------------- models
def checkpoint_file(weights) -> dict:
    """The cached torchvision weight file: name, path and sha256 (the URL carries torchvision's hash prefix)."""
    from ..common import sha256_file
    name = weights.url.rsplit("/", 1)[-1]
    path = Path(torch.hub.get_dir()) / "checkpoints" / name
    return {"url": weights.url, "file": name, "sha256": sha256_file(path) if path.exists() else None}


def make_backbone(name: str, pretrained: bool, image_size: int):
    from torchvision.models import efficientnet as ef
    from torchvision.models import vision_transformer as vt
    if name not in BACKBONES:
        raise ValueError(f"backbone must be one of {sorted(BACKBONES)}")
    info = {"name": name, **BACKBONES[name], "pretrained": pretrained, "image_size": image_size}
    if name == "efficientnet_b7":
        w = ef.EfficientNet_B7_Weights.IMAGENET1K_V1
        m = ef.efficientnet_b7(weights=w if pretrained else None)
        bb = nn.Sequential(m.features, m.avgpool, nn.Flatten(1))
    else:
        w = vt.ViT_B_16_Weights.IMAGENET1K_V1
        m = vt.vit_b_16(weights=None, image_size=image_size)
        if pretrained:
            sd = w.get_state_dict(progress=True, check_hash=True)
            if image_size != w.meta["min_size"][0]:
                sd = vt.interpolate_embeddings(image_size, 16, sd, interpolation_mode="bicubic")
                info["position_embedding"] = f"interpolated {w.meta['min_size'][0]} -> {image_size} (torchvision interpolate_embeddings, bicubic)"
            m.load_state_dict(sd)
        bb = ViTFeatures(m)
    if pretrained:
        info["checkpoint"] = checkpoint_file(w)
    return bb, BACKBONES[name]["dim"], info


class ViTFeatures(nn.Module):
    """torchvision VisionTransformer without its head: the class-token output after the final LayerNorm."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        v = self.vit
        x = v._process_input(x)
        x = torch.cat([v.class_token.expand(x.shape[0], -1, -1), x], dim=1)
        return v.encoder(x)[:, 0]


class DualViewClassifier(nn.Module):
    def __init__(self, backbone, dim: int, n_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(dim, n_classes)

    def fused(self, top, side):
        f = self.backbone(torch.cat([top, side], dim=0))          # one shared backbone, identical rule for both views
        return f[: top.shape[0]] + f[top.shape[0]:]

    def forward(self, top, side):
        return self.head(self.fused(top, side))

    def forward_single(self, x):
        """Single-view interface (reserved for external single-view data): the view stands in for both views."""
        return self.head(2 * self.backbone(x))


def configure(model, mode: str) -> dict:
    """linear_probe: backbone frozen and in eval mode; finetune: everything trainable."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    for p in model.backbone.parameters():
        p.requires_grad = mode == "finetune"
    for p in model.head.parameters():
        p.requires_grad = True
    model.train(mode == "finetune")
    if mode == "linear_probe":
        model.backbone.eval()
    return {"total_params": sum(p.numel() for p in model.parameters()),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def optimizer(model, mode: str, cfg: dict):
    lr = cfg["lr"][mode]
    groups = [{"params": list(model.head.parameters()), "lr": float(lr["head"]), "name": "head"}]
    if mode == "finetune":
        groups.append({"params": list(model.backbone.parameters()), "lr": float(lr["backbone"]), "name": "backbone"})
    return torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]))


def cosine_warmup(opt, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _autocast(device: str, precision: str):
    if precision == "bf16" and device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _loader(ds, batch_size: int, shuffle: bool, seed: int, workers: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g, num_workers=workers,
                                       worker_init_fn=lambda w: np.random.seed(seed + w), drop_last=False)


def extract_fused(model, pairs: list[dict], cfg: dict, device: str) -> torch.Tensor:
    ds = PairDataset(pairs, make_transform(False, cfg))
    out = []
    model.backbone.eval()
    with torch.no_grad():
        for top, side, _, _ in _loader(ds, int(cfg["batch_size"]), False, 0, int(cfg.get("workers", 0))):
            with _autocast(device, cfg.get("precision", "fp32")):
                out.append(model.fused(top.to(device), side.to(device)).float().cpu())
    return torch.cat(out)


def fit(model, mode: str, train_pairs: list[dict], cfg: dict, epochs: int, seed: int, device: str,
        val_pairs: list[dict] | None = None, log=None) -> dict:
    """Train for a fixed number of epochs; returns the per-epoch curve (train loss / accuracy, validation accuracy)."""
    seed_everything(seed)
    model.to(device)
    params = configure(model, mode)
    opt = optimizer(model, mode, cfg)
    bs = int(cfg["batch_size"])
    steps_per_epoch = math.ceil(len(train_pairs) / bs)
    sched = cosine_warmup(opt, int(cfg["warmup_epochs"]) * steps_per_epoch, epochs * steps_per_epoch)
    labels = torch.tensor([p["label"] for p in train_pairs])
    feats = extract_fused(model, train_pairs, cfg, device) if mode == "linear_probe" else None
    val_feats = extract_fused(model, val_pairs, cfg, device) if (mode == "linear_probe" and val_pairs) else None
    ds = PairDataset(train_pairs, make_transform(True, cfg)) if mode == "finetune" else None
    curve = []
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for ep in range(epochs):
        losses, correct = [], 0
        if mode == "finetune":
            model.train()
            batches = ((t.to(device), s.to(device), y.to(device)) for t, s, y, _ in _loader(ds, bs, True, seed * 1000 + ep, int(cfg.get("workers", 0))))
        else:
            g = torch.Generator()
            g.manual_seed(seed * 1000 + ep)
            perm = torch.randperm(len(train_pairs), generator=g)
            batches = ((feats[perm[i:i + bs]].to(device), None, labels[perm[i:i + bs]].to(device)) for i in range(0, len(perm), bs))
        for a, b, y in batches:
            with _autocast(device, cfg.get("precision", "fp32")):
                logits = model(a, b) if mode == "finetune" else model.head(a)
                loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()) * len(y))
            correct += int((logits.argmax(1) == y).sum())
        row = {"epoch": ep + 1, "train_loss": round(sum(losses) / len(train_pairs), 6), "train_acc": round(correct / len(train_pairs), 6),
               "lr_head": opt.param_groups[0]["lr"]}
        if val_pairs:
            pv = predict(model, val_pairs, cfg, device, mode, feats=val_feats)
            row["val_acc"] = round(float(np.mean([p["pred"] == v["label"] for p, v in zip(pv, val_pairs)])), 6)
        curve.append(row)
        if log:
            log(row)
    out = {"curve": curve, "train_seconds": round(time.time() - t0, 2), **params}
    if device.startswith("cuda"):
        out["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    return out


def predict(model, pairs: list[dict], cfg: dict, device: str, mode: str, feats=None, timing: bool = False, topk: int = 5) -> list[dict]:
    """Class index, probabilities of the top k; with timing, one pair at a time and its latency in ms."""
    model.eval()
    out = []
    t = make_transform(False, cfg)
    with torch.no_grad():
        if feats is not None:
            probs = torch.softmax(model.head(feats.to(device)).float(), 1).cpu()
            rows = [(probs[i], None) for i in range(len(pairs))]
        else:
            rows = []
            bs = 1 if timing else int(cfg["batch_size"])
            for i in range(0, len(pairs), bs):
                chunk = pairs[i:i + bs]
                top = torch.stack([t(p["images"][0]) for p in chunk]).to(device)
                side = torch.stack([t(p["images"][1]) for p in chunk]).to(device)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with _autocast(device, cfg.get("precision", "fp32")):
                    logits = model(top, side)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000 / len(chunk)
                pr = torch.softmax(logits.float(), 1).cpu()
                rows += [(pr[j], ms if timing else None) for j in range(len(chunk))]
    for (pr, ms), p in zip(rows, pairs):
        k = min(topk, pr.numel())
        v, i = pr.topk(k)
        out.append({"sample_id": p["sample_id"], "pred": int(i[0]), "topk": [[int(a), round(float(b), 6)] for a, b in zip(i, v)],
                    **({"latency_ms": round(ms, 3)} if ms is not None else {})})
    if mode == "linear_probe":
        model.backbone.eval()
    return out


def grouped_folds(dev_rows: list[dict], unit, n_folds: int = 2) -> list[set]:
    """Held-out units of each fold: the i-th unique image unit of every class (units in sample-id order) goes to fold
    i mod n_folds, so every class is held out once per fold and duplicates never straddle folds. Needs n_folds units
    per class."""
    per_class: dict[str, list] = {}
    for r in sorted(dev_rows, key=lambda r: r["sample_id"]):
        units = per_class.setdefault(r["class_id"], [])
        if unit(r) not in units:
            units.append(unit(r))
    short = {c: len(u) for c, u in per_class.items() if len(u) < n_folds}
    if short:
        raise ValueError(f"grouped validation needs {n_folds} units per class: {short}")
    return [{u for units in per_class.values() for i, u in enumerate(units) if i % n_folds == k} for k in range(n_folds)]
