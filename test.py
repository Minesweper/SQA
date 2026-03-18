#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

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

def extract_blip_sim(ref_path, dist_path, device, processor, model):
    """BLIP vision encoder ref-dist cosine similarity in [0,1]."""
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


def extract_features_pyiqa(ref_path, dist_path, device, metrics, max_size=None):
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

def extract_features_fallback(ref_path, dist_path):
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

def extract_clip_sim(ref_path, dist_path, device, model, preprocess):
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
    clip_model = clip_model.to(device).eval()
    return clip_model, clip_preprocess

def main():
    parser = argparse.ArgumentParser(description="Test with trained Ridge model on data/test")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="submission")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--no_pyiqa", action="store_true")
    parser.add_argument("--no_topiq", action="store_true")
    parser.add_argument("--max_size", type=int, default=448)
    parser.add_argument("--clip_sim", action="store_true")
    parser.add_argument("--blip_sim", action="store_true")
    parser.add_argument("--clip_ckpt", type=str, default=None)
    parser.add_argument("--blip_ckpt", type=str, default=None)
    parser.add_argument("--model_path", type=str, default="submission/model_params.npz")
    args = parser.parse_args()

    if args.gpu is not None and torch.cuda.is_available():
        args.device = f"cuda:{args.gpu}"
    device = torch.device(args.device)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_ref = data_dir / "test" / "Ref"
    test_dist = data_dir / "test" / "Dist"
    test_names = sorted(
        [f.name for f in test_dist.iterdir() if f.suffix.lower() == ".png"],
        key=lambda x: int(x.split(".")[0]),
    )
    print(f"Test images: {len(test_names)}")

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
        clip_encoder = load_open_clip_encoder(device, ckpt_path=args.clip_ckpt)

    blip_encoder = None
    if args.blip_sim and HAS_BLIP:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            blip_model = BlipModel.from_pretrained("Salesforce/blip-image-captioning-base")
            if args.blip_ckpt:
                ckpt = torch.load(args.blip_ckpt, map_location="cpu")
                sd = ckpt.get("state_dict", ckpt)
                blip_model.load_state_dict(sd, strict=False)
            blip_model = blip_model.to(device).eval()
        blip_encoder = (blip_processor, blip_model)

    t0 = time.perf_counter()
    X_test = []
    for name in tqdm(test_names, desc="Test features"):
        ref_p = test_ref / name
        dist_p = test_dist / name
        if not ref_p.exists() or not dist_p.exists():
            n_f = len(X_test[0]) if X_test else 3
            X_test.append([0.5] * n_f)
            continue
        feats = list(extract_fn(str(ref_p), str(dist_p)))
        if clip_encoder is not None:
            feats.append(extract_clip_sim(str(ref_p), str(dist_p), device, clip_encoder[0], clip_encoder[1]))
        if blip_encoder is not None:
            feats.append(extract_blip_sim(str(ref_p), str(dist_p), device, blip_encoder[0], blip_encoder[1]))
        X_test.append(feats)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    X_test = np.array(X_test, dtype=np.float64)

    model_path = Path(args.model_path)
    ckpt = np.load(model_path)
    coef_ = ckpt["coef_"]
    intercept_ = ckpt["intercept_"][0]
    scaler_mean_ = ckpt["scaler_mean_"]
    scaler_scale_ = ckpt["scaler_scale_"]

    X_test_s = (X_test - scaler_mean_) / scaler_scale_
    scores_test = X_test_s @ coef_ + intercept_
    scores_test = np.clip(scores_test, 0.0, 5.0)
    runtime = time.perf_counter() - t0
    runtime_per_img = runtime / len(test_names) if test_names else 0.0

    out_path = out_dir / "prediction_test.txt"
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["picture_name", "Score"])
        for name, s in zip(test_names, scores_test):
            w.writerow([name, float(s)])
    print(f"Saved {out_path}")

    readme_path = out_dir / "readme_test.txt"
    readme_content = f"""runtime per image [s] : {runtime_per_img:.4f}
CPU[1] / GPU[0] : {0 if device.type == 'cuda' else 1}
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"Saved {readme_path}")

if __name__ == "__main__":
    main()