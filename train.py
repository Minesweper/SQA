#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

try:
    import pyiqa
    HAS_PYIQA = True
except ImportError:
    HAS_PYIQA = False

try:
    import open_clip
    HAS_OPEN_CLIP = True
except ImportError:
    HAS_OPEN_CLIP = False

try:
    from transformers import BlipProcessor, BlipModel
    HAS_BLIP = True
except ImportError:
    HAS_BLIP = False


def load_image(path: str, device: torch.device) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    x = np.array(img).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device)
    return x


def _norm_feat(name: str, val: float, lower_better: bool) -> float:
    if lower_better:
        return 1.0 / (1.0 + val)
    if name == "psnr":
        return (val - 15.0) / 35.0
    return float(np.clip(val, 0.0, 1.0))


def extract_features_pyiqa(
    ref_path: str,
    dist_path: str,
    device: torch.device,
    metrics: list[tuple],
    max_size: int | None = None,
) -> list[float]:
    
    ref = load_image(ref_path, device)
    dist = load_image(dist_path, device)
    if max_size is not None and (ref.shape[2] > max_size or ref.shape[3] > max_size):
        h, w = ref.shape[2], ref.shape[3]
        scale = max_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        ref = TF.resize(ref, size=[new_h, new_w], antialias=True)
        dist = TF.resize(dist, size=[new_h, new_w], antialias=True)
    if ref.shape != dist.shape:
        dist = TF.resize(dist, size=[ref.shape[2], ref.shape[3]], antialias=True)
    feats = []
    with torch.no_grad():
        for name, m, lower_better in metrics:
            val = m(dist, ref).item()
            feats.append(_norm_feat(name, val, lower_better))
    return feats


def extract_features_fallback(ref_path: str, dist_path: str) -> list[float]:
    """Fallback: simple PSNR + correlation-based proxy when pyiqa not available."""
    ref_img = Image.open(ref_path).convert("RGB")
    dist_img = Image.open(dist_path).convert("RGB")
    ref = np.array(ref_img).astype(np.float32) / 255.0
    dist = np.array(dist_img).astype(np.float32) / 255.0
    if ref.shape[:2] != dist.shape[:2]:
        dist_img = dist_img.resize((ref.shape[1], ref.shape[0]), Image.BILINEAR)
        dist = np.array(dist_img).astype(np.float32) / 255.0
    mse = np.mean((ref - dist) ** 2)
    psnr_val = 10 * np.log10(1.0 / (mse + 1e-10))
    ref_flat = ref.reshape(-1, 3).mean(axis=1)
    dist_flat = dist.reshape(-1, 3).mean(axis=1)
    ssim_proxy = np.corrcoef(ref_flat, dist_flat)[0, 1] if ref_flat.size else 0.0
    ssim_proxy = float(np.clip(ssim_proxy, 0, 1))
    lpips_proxy = 1.0 - ssim_proxy
    return [
        _norm_feat("lpips", lpips_proxy, True),
        _norm_feat("ssim", ssim_proxy, False),
        _norm_feat("psnr", psnr_val, False),
    ]


def extract_clip_sim(
    ref_path: str,
    dist_path: str,
    device: torch.device,
    model: torch.nn.Module,
    preprocess,
) -> float:
    """CLIP image encoder ref-dist cosine similarity in [0,1], higher = more similar (better)."""
    ref_pil = Image.open(ref_path).convert("RGB")
    dist_pil = Image.open(dist_path).convert("RGB")
    ref_t = preprocess(ref_pil).unsqueeze(0).to(device)
    dist_t = preprocess(dist_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        ref_enc = model.encode_image(ref_t)
        dist_enc = model.encode_image(dist_t)
    ref_enc = torch.nn.functional.normalize(ref_enc, p=2, dim=-1)
    dist_enc = torch.nn.functional.normalize(dist_enc, p=2, dim=-1)
    sim = (ref_enc * dist_enc).sum().item()
    return float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))


def load_open_clip_encoder(device: torch.device, ckpt_path: str | None = None):
    if not HAS_OPEN_CLIP:
        return None
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    if ckpt_path:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        clip_model.load_state_dict(sd, strict=False)
        print(f"Loaded CLIP weights from {ckpt_path}")
    clip_model = clip_model.to(device).eval()
    return clip_model, clip_preprocess


def extract_blip_sim(
    ref_path: str,
    dist_path: str,
    device: torch.device,
    processor,
    model: torch.nn.Module,
) -> float:
    ref_pil = Image.open(ref_path).convert("RGB")
    dist_pil = Image.open(dist_path).convert("RGB")
    ref_in = processor(images=ref_pil, return_tensors="pt").to(device)
    dist_in = processor(images=dist_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_out = model.get_image_features(pixel_values=ref_in["pixel_values"])
        dist_out = model.get_image_features(pixel_values=dist_in["pixel_values"])
    def _pool(out):
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        return out[0][:, 0] if isinstance(out, (tuple, list)) else out
    ref_emb = _pool(ref_out)
    dist_emb = _pool(dist_out)
    ref_emb = torch.nn.functional.normalize(ref_emb, p=2, dim=-1)
    dist_emb = torch.nn.functional.normalize(dist_emb, p=2, dim=-1)
    sim = (ref_emb * dist_emb).sum().item()
    return float(np.clip((sim + 1.0) / 2.0, 0.0, 1.0))


class SemanticHead(torch.nn.Module):
    """MLP: concat(ref_emb, dist_emb) -> score. Load via --blip_head/--clip_head (trained elsewhere)."""
    def __init__(self, embed_dim: int, hidden: int = 256):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(2 * embed_dim, hidden),
            torch.nn.ReLU(inplace=True),
            torch.nn.Dropout(0.0),
            torch.nn.Linear(hidden, 1),
        )

    def forward(self, ref_emb: torch.Tensor, dist_emb: torch.Tensor) -> torch.Tensor:
        x = torch.cat([ref_emb, dist_emb], dim=-1)
        return self.mlp(x).squeeze(-1)


def _pool_blip_out(out):
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0]
    return out[0][:, 0] if isinstance(out, (tuple, list)) else out


def get_blip_embeddings(ref_path: str, dist_path: str, device: torch.device, processor, model: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    ref_pil = Image.open(ref_path).convert("RGB")
    dist_pil = Image.open(dist_path).convert("RGB")
    ref_in = processor(images=ref_pil, return_tensors="pt").to(device)
    dist_in = processor(images=dist_pil, return_tensors="pt").to(device)
    with torch.no_grad():
        ref_out = model.get_image_features(pixel_values=ref_in["pixel_values"])
        dist_out = model.get_image_features(pixel_values=dist_in["pixel_values"])
    ref_emb = _pool_blip_out(ref_out)
    dist_emb = _pool_blip_out(dist_out)
    ref_emb = torch.nn.functional.normalize(ref_emb, p=2, dim=-1)
    dist_emb = torch.nn.functional.normalize(dist_emb, p=2, dim=-1)
    return ref_emb, dist_emb


def get_clip_embeddings(ref_path: str, dist_path: str, device: torch.device, model: torch.nn.Module, preprocess) -> tuple[torch.Tensor, torch.Tensor]:
    ref_pil = Image.open(ref_path).convert("RGB")
    dist_pil = Image.open(dist_path).convert("RGB")
    ref_t = preprocess(ref_pil).unsqueeze(0).to(device)
    dist_t = preprocess(dist_pil).unsqueeze(0).to(device)
    with torch.no_grad():
        ref_emb = model.encode_image(ref_t)
        dist_emb = model.encode_image(dist_t)
    ref_emb = torch.nn.functional.normalize(ref_emb, p=2, dim=-1)
    dist_emb = torch.nn.functional.normalize(dist_emb, p=2, dim=-1)
    return ref_emb, dist_emb


def load_train_scores(scores_path: str) -> list[tuple[str, float]]:
    pairs = []
    with open(scores_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "final" in line and "train" in line:
                continue
            if "\t" not in line or ".png" not in line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            name, score_str = parts[0].strip(), parts[1].strip()
            if not name.endswith(".png"):
                continue
            try:
                score = float(score_str)
            except ValueError:
                continue
            pairs.append((name, score))
    return pairs


def load_extra_from_csv(csv_path: str) -> list[tuple[str, str, float]]:
    base = Path(csv_path).resolve().parent
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            ref = (row.get("ref_path") or row.get("ref", "")).strip()
            dist = (row.get("dist_path") or row.get("dist", "")).strip()
            try:
                score = float((row.get("score") or row.get("mos", "0")).strip())
            except ValueError:
                continue
            if not ref or not dist:
                continue
            ref_p = Path(ref) if Path(ref).is_absolute() else base / ref
            dist_p = Path(dist) if Path(dist).is_absolute() else base / dist
            rows.append((str(ref_p), str(dist_p), score))
    return rows


def load_extra_from_dir(dir_path: str) -> list[tuple[str, str, float]]:
    root = Path(dir_path).resolve()
    ref_dir = root / "Ref"
    dist_dir = root / "Dist"
    for fname in ("scores.txt", "train_scores.txt", "mos.txt"):
        scores_path = root / fname
        if scores_path.exists():
            break
    else:
        return []
    if not ref_dir.is_dir() or not dist_dir.is_dir():
        return []
    pairs = []
    with open(scores_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "\t" not in line:
                continue
            parts = line.split("\t")
            name = parts[0].strip()
            if not name.endswith((".png", ".jpg", ".bmp")):
                continue
            try:
                score = float(parts[1].strip())
            except (ValueError, IndexError):
                continue
            ref_p = ref_dir / name
            dist_p = dist_dir / name
            if ref_p.exists() and dist_p.exists():
                pairs.append((str(ref_p), str(dist_p), score))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Train and predict semantic quality scores")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="submission")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpu", type=int, default=None, help="GPU id (e.g. 0, 1). If set, use cuda:GPU_ID.")
    parser.add_argument("--no_pyiqa", action="store_true")
    parser.add_argument("--eval_train", action="store_true", help="Report SROCC/PLCC on training set")
    parser.add_argument("--no_topiq", action="store_true")
    parser.add_argument("--max_size", type=int, default=448, help="Max side length for input images (resize to save GPU memory, default 448)")
    parser.add_argument("--extra_csv", type=str, default=None, help="CSV with ref_path, dist_path, score for extra training data")
    parser.add_argument("--extra_dir", type=str, nargs="*", default=None)
    parser.add_argument("--clip_sim", action="store_true")
    parser.add_argument("--blip_sim", action="store_true")
    parser.add_argument("--clip_ckpt", type=str, default=None)
    parser.add_argument("--blip_ckpt", type=str, default=None)
    parser.add_argument("--blip_head", type=str, default=None)
    parser.add_argument("--clip_head", type=str, default=None)
    args = parser.parse_args()
    if args.gpu is not None and torch.cuda.is_available():
        args.device = f"cuda:{args.gpu}"

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    train_ref = data_dir / "train" / "Ref"
    train_dist = data_dir / "train" / "Dist"
    train_scores_path = data_dir / "train" / "train_scores.txt"
    val_ref = data_dir / "val" / "Ref"
    val_dist = data_dir / "val" / "Dist"

    train_pairs = load_train_scores(str(train_scores_path))
    all_pairs: list[tuple[str, str, float]] = []
    for name, score in train_pairs:
        ref_p = train_ref / name
        dist_p = train_dist / name
        if ref_p.exists() and dist_p.exists():
            all_pairs.append((str(ref_p), str(dist_p), score))
    if args.extra_csv:
        extra = load_extra_from_csv(args.extra_csv)
        all_pairs.extend(extra)
        print(f"Added {len(extra)} samples from --extra_csv {args.extra_csv}")
    if args.extra_dir:
        for d in args.extra_dir:
            extra = load_extra_from_dir(d)
            all_pairs.extend(extra)
            print(f"Added {len(extra)} samples from --extra_dir {d}")
    print(f"Total training pairs: {len(all_pairs)}")

    val_names = sorted(
        [f.name for f in val_dist.iterdir() if f.suffix.lower() == ".png"],
        key=lambda x: int(x.split(".")[0]),
    )
    print(f"Val images: {len(val_names)}")

    use_pyiqa = HAS_PYIQA and not args.no_pyiqa
    if use_pyiqa:
        metrics_list = [
            ("lpips", pyiqa.create_metric("lpips", device=device), True),
            ("ssim", pyiqa.create_metric("ssim", device=device), False),
            ("psnr", pyiqa.create_metric("psnr", device=device), False),
        ]
        if not args.no_topiq:
            try:
                topiq = pyiqa.create_metric("topiq_fr", device=device)
                metrics_list.append(("topiq_fr", topiq, False))
                print("Using metrics: lpips, ssim, psnr, topiq_fr")
            except Exception as e:
                print(f"TOPIQ_FR not loaded ({e}), using lpips/ssim/psnr only")
        else:
            print("Using metrics: lpips, ssim, psnr")
        extract_fn = lambda r, d: extract_features_pyiqa(r, d, device, metrics_list, max_size=args.max_size)
    else:
        extract_fn = extract_features_fallback

    clip_encoder = None
    if args.clip_sim and HAS_OPEN_CLIP:
        try:
            clip_encoder = load_open_clip_encoder(device, ckpt_path=args.clip_ckpt)
            print("Using CLIP ViT-B-32 ref-dist similarity (--clip_sim)")
        except Exception as e:
            print(f"CLIP not loaded ({e}), skipping --clip_sim")
    elif args.clip_sim and not HAS_OPEN_CLIP:
        print("open_clip not installed, skipping --clip_sim (pip install open_clip_torch)")

    blip_encoder = None
    if args.blip_sim and HAS_BLIP:
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
                blip_model = BlipModel.from_pretrained("Salesforce/blip-image-captioning-base")
                if args.blip_ckpt:
                    ckpt = torch.load(args.blip_ckpt, map_location="cpu")
                    sd = ckpt.get("state_dict", ckpt)
                    blip_model.load_state_dict(sd, strict=False)
                    print(f"Loaded BLIP weights from {args.blip_ckpt}")
                blip_model = blip_model.to(device).eval()
            blip_encoder = (blip_processor, blip_model)
            print("Using BLIP ref-dist semantic similarity (--blip_sim)")
        except Exception as e:
            print(f"BLIP not loaded ({e}), skipping --blip_sim")
    elif args.blip_sim and not HAS_BLIP:
        print("transformers not installed or BLIP not available, skipping --blip_sim (pip install transformers)")

    blip_head_module = None
    if args.blip_head and blip_encoder is not None:
        ckpt = torch.load(args.blip_head, map_location=device, weights_only=True)
        head = SemanticHead(ckpt["embed_dim"]).to(device)
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        blip_head_module = head
        print(f"Using BLIP semantic head from {args.blip_head}")

    clip_head_module = None
    if args.clip_head and clip_encoder is not None:
        ckpt = torch.load(args.clip_head, map_location=device, weights_only=True)
        head = SemanticHead(ckpt["embed_dim"]).to(device)
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        clip_head_module = head
        print(f"Using CLIP semantic head from {args.clip_head}")

    X_train, y_train = [], []
    for ref_p, dist_p, score in tqdm(all_pairs, desc="Train features"):
        feats = list(extract_fn(ref_p, dist_p))
        if clip_encoder is not None:
            if clip_head_module is not None:
                r, d = get_clip_embeddings(ref_p, dist_p, device, clip_encoder[0], clip_encoder[1])
                with torch.no_grad():
                    v = clip_head_module(r, d).item()
                feats.append(float(np.clip(v, 0.0, 5.0) / 5.0))
            else:
                feats.append(extract_clip_sim(ref_p, dist_p, device, clip_encoder[0], clip_encoder[1]))
        if blip_encoder is not None:
            if blip_head_module is not None:
                r, d = get_blip_embeddings(ref_p, dist_p, device, blip_encoder[0], blip_encoder[1])
                with torch.no_grad():
                    v = blip_head_module(r, d).item()
                feats.append(float(np.clip(v, 0.0, 5.0) / 5.0))
            else:
                feats.append(extract_blip_sim(ref_p, dist_p, device, blip_encoder[0], blip_encoder[1]))
        X_train.append(feats)
        y_train.append(score)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    X_train = np.array(X_train, dtype=np.float64)
    y_train = np.array(y_train, dtype=np.float64)
    print(f"Train feature matrix: {X_train.shape}, scores: {y_train.min():.2f} ~ {y_train.max():.2f}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    model = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0], cv=5).fit(X_train_s, y_train)
    print(f"Ridge alpha: {model.alpha_}")

    if args.eval_train:
        from scipy.stats import spearmanr, pearsonr
        y_pred_train = model.predict(X_train_s)
        y_pred_train = np.clip(y_pred_train, 0.0, 5.0)
        srocc, _ = spearmanr(y_train, y_pred_train)
        plcc, _ = pearsonr(y_train, y_pred_train)
        print(f"Train SROCC: {srocc:.4f}, PLCC: {plcc:.4f}")

    model_path = out_dir / "model_params.npz"
    np.savez(
        model_path,
        coef_=model.coef_,
        intercept_=np.atleast_1d(model.intercept_),
        alpha_=np.atleast_1d(model.alpha_),
        scaler_mean_=scaler.mean_,
        scaler_scale_=scaler.scale_,
    )
    print(f"Saved model parameters to {model_path}")


    X_val = []
    for name in tqdm(val_names, desc="Val features"):
        ref_p = val_ref / name
        dist_p = val_dist / name
        if not ref_p.exists() or not dist_p.exists():
            n_f = len(X_train[0]) if X_train else 3
            X_val.append([0.5] * n_f)
            continue
        feats = list(extract_fn(str(ref_p), str(dist_p)))
        if clip_encoder is not None:
            if clip_head_module is not None:
                r, d = get_clip_embeddings(str(ref_p), str(dist_p), device, clip_encoder[0], clip_encoder[1])
                with torch.no_grad():
                    v = clip_head_module(r, d).item()
                feats.append(float(np.clip(v, 0.0, 5.0) / 5.0))
            else:
                feats.append(extract_clip_sim(str(ref_p), str(dist_p), device, clip_encoder[0], clip_encoder[1]))
        if blip_encoder is not None:
            if blip_head_module is not None:
                r, d = get_blip_embeddings(str(ref_p), str(dist_p), device, blip_encoder[0], blip_encoder[1])
                with torch.no_grad():
                    v = blip_head_module(r, d).item()
                feats.append(float(np.clip(v, 0.0, 5.0) / 5.0))
            else:
                feats.append(extract_blip_sim(str(ref_p), str(dist_p), device, blip_encoder[0], blip_encoder[1]))
        X_val.append(feats)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    X_val = np.array(X_val, dtype=np.float64)
    X_val_s = scaler.transform(X_val)
    scores_val = model.predict(X_val_s)
    scores_val = np.clip(scores_val, 0.0, 5.0)

    pred_path = out_dir / "prediction.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["picture_name", "Score"])
        for name, score in zip(val_names, scores_val):
            w.writerow([name, score])
    print(f"Saved {pred_path}")
    print("Done.")


if __name__ == "__main__":
    main()
