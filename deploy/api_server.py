"""
FastAPI Inference Server — ForensicLens v2.1.

REST API for:
- Image forgery detection with cm_head + sp_head evidence scores
- Calibrated decision policy (isotonic/Platt)
- Grad-CAM visualization + localization overlay
- Case management, forensic report export
- Serves the single-page frontend

Key v2.1 changes:
    - Two binary evidence heads instead of 3-way classifier
    - CLIP context integration (auto-downloads weights on first run)
    - Calibrated thresholds loaded from thresholds.json
    - No ELA stream
"""

import base64
import hashlib
import io
import json
import os
import pickle
import sys
import time
import uuid
from collections import OrderedDict
from datetime import datetime
import mimetypes
from pathlib import Path
from typing import Optional
import builtins

# Fix Windows registry MIME issues for javascript modules
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from models.forensic_net import ForensicNet
from data.transforms import get_val_transforms, IMAGENET_MEAN, IMAGENET_STD

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_BUILD_DIR = BASE_DIR / "frontend-app" / "dist"   # React (Vite) build output
FRONTEND_LEGACY_DIR = BASE_DIR / "frontend"                # Fallback to old frontend
FRONTEND_DIR = FRONTEND_BUILD_DIR if FRONTEND_BUILD_DIR.exists() else FRONTEND_LEGACY_DIR
CASES_DIR = BASE_DIR / "cases"
CASES_DIR.mkdir(exist_ok=True)

# ── App ────────────────────────────────────────────────────────
app = FastAPI(
    title="ForensicLens — Digital Image Forensic Verification",
    description="Automated detection of Copy-Move and Splicing manipulations with evidence-based analysis.",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global State ───────────────────────────────────────────────
_model = None
_cfg = None
_device = None
_transform = None
_grad_cam = None
_calibrators = None   # {cm_calibrator, sp_calibrator}
_thresholds = None    # {cm_threshold, sp_threshold, ...}

# Inference cache
_cache = OrderedDict()
_CACHE_MAX = 100

# Metrics
_metrics = {
    "start_time": time.time(),
    "total_analyses": 0,
    "total_errors": 0,
    "latencies": [],
}

CHECKPOINT_CONFIG_KEYS = [
    "backbone_name",
    "fusion_dim",
    "dropout_rate",
    "use_bayar",
    "use_self_correlation",
    "use_dct",
    "use_clip",
    "clip_model",
    "clip_pretrained",
    "clip_proj_dim",
    "use_multiscale",
    "use_bn_inception",
    "use_improved_decoder",
    "use_localization",
    "use_tamper_head",
    "use_reliability_head",
    "use_corr_consistency",
]


def apply_model_config(cfg, config_dict):
    """Restore architecture-critical flags from a checkpoint."""
    for key in CHECKPOINT_CONFIG_KEYS:
        if key in config_dict:
            setattr(cfg, key, config_dict[key])


def _sanitize_batchnorm_buffers(model: torch.nn.Module) -> int:
    repaired = 0
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            if module.running_mean is not None:
                bad_mean = ~torch.isfinite(module.running_mean)
                if bad_mean.any():
                    module.running_mean[bad_mean] = 0
                    repaired += int(bad_mean.sum().item())
            if module.running_var is not None:
                bad_var = ~torch.isfinite(module.running_var) | (module.running_var <= 1e-6)
                if bad_var.any():
                    module.running_var[bad_var] = 1
                    repaired += int(bad_var.sum().item())
    return repaired


def _compute_ela_map(image: Image.Image, target_size: tuple[int, int] | None = None, quality: int = 92) -> np.ndarray:
    original = image.convert("RGB")
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    ela = np.abs(np.asarray(original, dtype=np.float32) - np.asarray(recompressed, dtype=np.float32)).mean(axis=2)
    ela = cv2.GaussianBlur(ela, (0, 0), sigmaX=1.2, sigmaY=1.2)
    hi = float(np.percentile(ela, 99.0))
    lo = float(np.percentile(ela, 10.0))
    if hi - lo > 1e-6:
        ela = np.clip((ela - lo) / (hi - lo), 0.0, 1.0)
    else:
        ela = np.zeros_like(ela, dtype=np.float32)

    if target_size is not None and ela.shape[:2] != target_size:
        ela = cv2.resize(ela, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
    return ela.astype(np.float32)


def load_app_model(checkpoint_path: str = None):
    """Initialize model and components for v2.1."""
    global _model, _cfg, _device, _transform, _grad_cam, _calibrators, _thresholds

    _cfg = Config()
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if checkpoint_path is None:
        # Try best_320.pth first (v2.1 trained model), then fallback
        for name in ["best_320.pth", "best_model_v2.pth", "best_384.pth", "best_model.pth"]:
            candidate = os.path.join(_cfg.get_path("checkpoint_dir"), name)
            if os.path.exists(candidate):
                checkpoint_path = candidate
                break
        if checkpoint_path is None:
            checkpoint_path = os.path.join(_cfg.get_path("checkpoint_dir"), "best_320.pth")

    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=_device, weights_only=False)
        apply_model_config(_cfg, ckpt.get("config", {}))
        if "resolution" in ckpt:
            _cfg.image_size = int(ckpt["resolution"])
        # Inference should restore backbone weights from the checkpoint itself
        # instead of attempting a fresh download at server startup.
        _cfg.pretrained_backbones = False
        # The checkpoint already contains CLIP weights, so skip remote pretrained
        # resolution and restore the encoder locally.
        _cfg.clip_pretrained = None

        _model = ForensicNet(_cfg).to(_device)
        _model.load_state_dict(ckpt["model_state_dict"], strict=False)
        repaired = _sanitize_batchnorm_buffers(_model)
        _model.eval()
        print(f"[OK] Model loaded from {checkpoint_path}")
        if repaired:
            print(f"[OK] Repaired {repaired} invalid BatchNorm buffers for inference")

        if "metrics" in ckpt:
            print(f"  Checkpoint metrics: {json.dumps(ckpt['metrics'], indent=2)}")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Load calibrators
    cal_path = os.path.join(os.path.dirname(checkpoint_path), "calibrators.pkl")
    if os.path.exists(cal_path):
        with open(cal_path, "rb") as f:
            _calibrators = pickle.load(f)
        print(f"[OK] Calibrators loaded ({_calibrators.get('cm_method')}/{_calibrators.get('sp_method')})")
    else:
        print("[WARN] No calibrators found. Using raw sigmoid probabilities.")

    # Load thresholds
    thresh_path = os.path.join(os.path.dirname(checkpoint_path), "thresholds.json")
    if os.path.exists(thresh_path):
        with open(thresh_path) as f:
            _thresholds = json.load(f)
        print(f"[OK] Thresholds loaded: CM>={_thresholds.get('cm_threshold', 0.5):.3f} "
              f"SP>={_thresholds.get('sp_threshold', 0.5):.3f}")
    else:
        _thresholds = {"cm_threshold": 0.5, "sp_threshold": 0.5, "cm_delta": 0.0, "sp_delta": 0.0}
        print("[WARN] No thresholds.json found. Using default 0.5")

    # Transforms (v2.1 dual transform)
    _transform = get_val_transforms(_cfg.image_size, use_clip=_cfg.use_clip)

    # Initialize Grad-CAM
    try:
        from utils.grad_cam import GradCAM
        _grad_cam = GradCAM(_model)  # Auto-selects optimal layers
        print("[OK] Attribution engine initialized (EigenCAM+HiResCAM)")
    except Exception as e:
        print(f"[WARN] Attribution engine init failed: {e}")
        _grad_cam = None


def decide(cm_prob, sp_prob):
    """
    Calibrated two-head decision policy.

    Rules:
        1. A head must exceed its probability threshold.
        2. It must also exceed the competing head by its calibrated delta margin.
        3. If neither head clears both criteria → Authentic.
    """
    cm_t = _thresholds.get("cm_threshold", 0.5)
    sp_t = _thresholds.get("sp_threshold", 0.5)
    cm_delta = _thresholds.get("cm_delta", 0.0)
    sp_delta = _thresholds.get("sp_delta", 0.0)

    cm_margin = cm_prob - sp_prob
    sp_margin = sp_prob - cm_prob

    cm_pos = cm_prob >= cm_t and cm_margin >= cm_delta
    sp_pos = sp_prob >= sp_t and sp_margin >= sp_delta

    if not cm_pos and not sp_pos:
        return "Authentic", max(1 - cm_prob, 1 - sp_prob)
    elif cm_pos and not sp_pos:
        return "CopyMove", cm_prob
    elif sp_pos and not cm_pos:
        return "Splicing", sp_prob
    else:
        # Both positive — pick stronger evidence
        if cm_prob > sp_prob:
            return "CopyMove", cm_prob
        else:
            return "Splicing", sp_prob


def decide_v2(
    cm_prob,
    sp_prob,
    tamper_prob=None,
    copy_move_area=0.0,
    copy_move_cluster=0,
    splicing_area=0.0,
):
    """
    Clean decision policy — trusts the model's calibrated probabilities
    but accounts for threshold asymmetry.

    Key insight: CM threshold (0.20) << SP threshold (0.42), so comparing
    raw cm_prob vs sp_prob is unfair. Instead we compare how far each head
    exceeds its own threshold (normalized margin).

    Rules:
        1. A head must exceed its probability threshold to be considered positive.
        2. When both heads fire, compare threshold-normalized margins.
        3. Structural evidence (area, clusters) only breaks ties.
        4. Tamper head provides corroboration, never overrides.
    """
    cm_t = _thresholds.get("cm_threshold", 0.5)
    sp_t = _thresholds.get("sp_threshold", 0.5)

    cm_pos = cm_prob >= cm_t
    sp_pos = sp_prob >= sp_t

    # Log decision context
    print(f"[DECIDE] cm_prob={cm_prob:.4f}(t={cm_t}) sp_prob={sp_prob:.4f}(t={sp_t}) "
          f"cm_pos={cm_pos} sp_pos={sp_pos}")

    # Tamper head corroboration: low tamper + both heads low → authentic
    if tamper_prob is not None and tamper_prob < 0.25:
        if cm_prob < 0.6 and sp_prob < 0.6:
            return "Authentic", max(1 - cm_prob, 1 - sp_prob)

    if not cm_pos and not sp_pos:
        return "Authentic", max(1 - cm_prob, 1 - sp_prob)

    if cm_pos and not sp_pos:
        return "CopyMove", cm_prob

    if sp_pos and not cm_pos:
        return "Splicing", sp_prob

    # Both positive — compare threshold-normalized margins
    # This accounts for the CM threshold being much lower than SP threshold.
    # cm_norm: how far above its threshold, relative to available range
    cm_norm = (cm_prob - cm_t) / max(1.0 - cm_t, 0.01)
    sp_norm = (sp_prob - sp_t) / max(1.0 - sp_t, 0.01)

    print(f"[DECIDE] Both positive: cm_norm={cm_norm:.4f} sp_norm={sp_norm:.4f}")

    # Structural evidence as additional signal
    cm_structural = copy_move_cluster >= 25 and copy_move_area <= 0.2
    sp_structural = splicing_area >= 0.03

    if cm_structural and not sp_structural:
        cm_norm *= 1.15  # slight structural boost
    if sp_structural and not cm_structural:
        sp_norm *= 1.15

    if sp_norm >= cm_norm:
        return "Splicing", sp_prob
    return "CopyMove", cm_prob


def calibrate_prob(raw_logit, head="cm"):
    """Apply calibrator to raw logit, return calibrated probability."""
    if _calibrators is None:
        return float(torch.sigmoid(torch.tensor(raw_logit)).item())

    raw_prob = float(torch.sigmoid(torch.tensor(raw_logit)).item())
    cal_key = f"{head}_calibrator"
    calibrator = _calibrators.get(cal_key)

    if calibrator is None:
        return raw_prob

    method = _calibrators.get(f"{head}_method", "isotonic")
    try:
        if method == "isotonic":
            return float(calibrator.predict([raw_prob])[0])
        else:  # platt
            return float(calibrator.predict_proba([[raw_logit]])[0, 1])
    except Exception:
        return raw_prob


def _normalize_numpy_map(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    peak = float(arr.max())
    if peak <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    arr = arr / peak
    lo = float(np.percentile(arr, 8.0))
    hi = float(np.percentile(arr, 99.0))
    if hi - lo > 1e-6:
        arr = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.clip(arr, 0.0, 1.0)


def _upsample_feature_map(feature_map: torch.Tensor, viz_size: tuple[int, int]) -> np.ndarray:
    upsampled = F.interpolate(
        feature_map,
        size=viz_size,
        mode="bilinear",
        align_corners=False,
    ).squeeze().float().cpu().numpy()
    return _normalize_numpy_map(upsampled)


def _compute_feature_energy_map(feature_map: Optional[torch.Tensor], viz_size: tuple[int, int]) -> Optional[np.ndarray]:
    if feature_map is None:
        return None
    energy = feature_map.detach().float().pow(2).mean(dim=1, keepdim=True).sqrt()
    return _upsample_feature_map(energy, viz_size)


def _compute_classical_copy_move_map(image: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(
        nfeatures=1600,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=21,
        patchSize=31,
        fastThreshold=8,
    )
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 12:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = matcher.knnMatch(descriptors, descriptors, k=min(6, len(descriptors)))

    min_spatial = max(min(image.shape[:2]) * 0.045, 18.0)
    matches = []
    for group in knn:
        best = None
        runner_up = None
        for match in group:
            if match.queryIdx == match.trainIdx:
                continue
            if best is None:
                best = match
            elif runner_up is None and match.trainIdx != best.trainIdx:
                runner_up = match
                break

        if best is None:
            continue

        if runner_up is not None and best.distance >= runner_up.distance * 0.92:
            continue
        if best.distance > 42:
            continue

        query_pt = np.array(keypoints[best.queryIdx].pt, dtype=np.float32)
        train_pt = np.array(keypoints[best.trainIdx].pt, dtype=np.float32)
        spatial = float(np.linalg.norm(query_pt - train_pt))
        if spatial < min_spatial:
            continue

        translation = train_pt - query_pt
        matches.append((query_pt, train_pt, translation))

    if len(matches) < 6:
        return None

    bin_size = max(min(image.shape[:2]) * 0.055, 20.0)
    bins: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for query_pt, train_pt, translation in matches:
        key = (
            int(np.round(float(translation[0]) / bin_size)),
            int(np.round(float(translation[1]) / bin_size)),
        )
        bins.setdefault(key, []).append((query_pt, train_pt))

    if not bins:
        return None

    best_key = max(bins, key=lambda key: len(bins[key]))
    best_cluster = bins[best_key]
    if len(best_cluster) < 4:
        return None

    evidence = np.zeros(gray.shape, dtype=np.float32)
    radius = max(int(min(image.shape[:2]) * 0.035), 10)
    for query_pt, train_pt in best_cluster:
        qx, qy = int(round(float(query_pt[0]))), int(round(float(query_pt[1])))
        tx, ty = int(round(float(train_pt[0]))), int(round(float(train_pt[1])))
        cv2.circle(evidence, (qx, qy), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(evidence, (tx, ty), radius, 1.0, thickness=-1, lineType=cv2.LINE_AA)
        cv2.line(evidence, (qx, qy), (tx, ty), 0.25, thickness=2, lineType=cv2.LINE_AA)

    evidence = cv2.GaussianBlur(evidence, (0, 0), sigmaX=9.0, sigmaY=9.0)
    return _normalize_numpy_map(evidence)


def _compute_dense_copy_move_map(image: np.ndarray) -> tuple[Optional[np.ndarray], dict[str, float | int]]:
    h0, w0 = image.shape[:2]
    max_side = 320
    scale = min(1.0, max_side / max(h0, w0))
    if scale < 1.0:
        small = cv2.resize(image, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    else:
        small = image.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    patch = 16
    stride = 8
    topk = 3
    h, w = gray.shape

    descriptors = []
    coords = []
    for y in range(0, max(h - patch + 1, 1), stride):
        for x in range(0, max(w - patch + 1, 1), stride):
            crop = gray[y : y + patch, x : x + patch]
            if crop.shape != (patch, patch):
                continue
            dct = cv2.dct(crop)
            vec = dct[:6, :6].flatten()[1:16]
            vec = vec - vec.mean()
            vec = vec / (np.linalg.norm(vec) + 1e-6)
            descriptors.append(vec)
            coords.append((x, y))

    meta = {
        "matches": 0,
        "best_cluster": 0,
        "translation_mag": 0.0,
        "area_06": 0.0,
    }
    if len(descriptors) < 20:
        return None, meta

    desc = np.stack(descriptors, axis=0)
    sims = desc @ desc.T
    np.fill_diagonal(sims, -1.0)

    coord_arr = np.array(coords, dtype=np.float32)
    offsets = coord_arr[:, None, :] - coord_arr[None, :, :]
    spatial = np.sqrt((offsets**2).sum(axis=-1))
    sims[spatial < patch * 1.25] = -1.0

    matches: list[tuple[int, int, float, float, float]] = []
    for idx in range(sims.shape[0]):
        nearest = np.argpartition(-sims[idx], range(topk))[:topk]
        for neighbor in nearest:
            score = float(sims[idx, neighbor])
            if score < 0.93:
                continue
            dx = float(coord_arr[neighbor, 0] - coord_arr[idx, 0])
            dy = float(coord_arr[neighbor, 1] - coord_arr[idx, 1])
            matches.append((idx, int(neighbor), score, dx, dy))

    meta["matches"] = len(matches)
    if len(matches) < 6:
        return None, meta

    bin_size = max(patch * 1.2, 12.0)
    bins: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for idx, neighbor, score, dx, dy in matches:
        key = (
            int(np.round(dx / bin_size)),
            int(np.round(dy / bin_size)),
        )
        bins.setdefault(key, []).append((idx, neighbor, score))

    if not bins:
        return None, meta

    best_key = max(bins, key=lambda key: len(bins[key]))
    best_cluster = bins[best_key]
    if len(best_cluster) < 4:
        return None, meta

    evidence = np.zeros(gray.shape, dtype=np.float32)
    for idx, neighbor, _ in best_cluster:
        x1, y1 = coords[idx]
        x2, y2 = coords[neighbor]
        cv2.rectangle(evidence, (x1, y1), (x1 + patch, y1 + patch), 1.0, thickness=-1)
        cv2.rectangle(evidence, (x2, y2), (x2 + patch, y2 + patch), 1.0, thickness=-1)

    evidence = cv2.GaussianBlur(evidence, (0, 0), sigmaX=5.0, sigmaY=5.0)
    evidence = _normalize_numpy_map(evidence)
    if scale < 1.0:
        evidence = cv2.resize(evidence, (w0, h0), interpolation=cv2.INTER_CUBIC)
        evidence = _normalize_numpy_map(evidence)

    meta["best_cluster"] = len(best_cluster)
    meta["translation_mag"] = float(np.linalg.norm(np.array(best_key, dtype=np.float32) * bin_size))
    meta["area_06"] = float((evidence > 0.6).mean())
    return evidence, meta


def _compute_splicing_support_map(
    image: np.ndarray,
    ela_map: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, float]]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_luma = np.sqrt(gx * gx + gy * gy)

    a = lab[..., 1] / 255.0
    b = lab[..., 2] / 255.0
    gax = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gay = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    gbx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gby = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    grad_chroma = np.sqrt(gax * gax + gay * gay + gbx * gbx + gby * gby)

    grad_luma = cv2.GaussianBlur(grad_luma, (0, 0), sigmaX=1.4, sigmaY=1.4)
    grad_chroma = cv2.GaussianBlur(grad_chroma, (0, 0), sigmaX=1.4, sigmaY=1.4)
    grad_luma = grad_luma / (grad_luma.max() + 1e-6)
    grad_chroma = grad_chroma / (grad_chroma.max() + 1e-6)
    seam = np.abs(grad_chroma - grad_luma)
    seam = cv2.GaussianBlur(seam, (0, 0), sigmaX=2.0, sigmaY=2.0)
    seam = seam / (seam.max() + 1e-6)

    smooth = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2, sigmaY=1.2)
    residual = gray - smooth
    noise = cv2.GaussianBlur(residual * residual, (0, 0), sigmaX=6.0, sigmaY=6.0)
    noise = np.abs(noise - cv2.GaussianBlur(noise, (0, 0), sigmaX=18.0, sigmaY=18.0))
    noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=2.4, sigmaY=2.4)
    noise = noise / (noise.max() + 1e-6)

    edges = cv2.Canny((gray * 255).astype(np.uint8), 80, 180).astype(np.float32) / 255.0
    edges = cv2.GaussianBlur(edges, (0, 0), sigmaX=1.2, sigmaY=1.2)

    if ela_map is not None:
        ela_map = _normalize_numpy_map(ela_map)
    else:
        ela_map = np.zeros_like(seam, dtype=np.float32)

    support = seam * 0.44 + noise * 0.22 + ela_map * 0.28 + edges * 0.06
    support = cv2.GaussianBlur(support, (0, 0), sigmaX=2.6, sigmaY=2.6)
    support = _normalize_numpy_map(support)
    meta = {
        "area_06": float((support > 0.6).mean()),
        "area_08": float((support > 0.8).mean()),
        "p99": float(np.percentile(support, 99.0)),
        "ela_p99": float(np.percentile(ela_map, 99.0)),
        "seam_p99": float(np.percentile(seam, 99.0)),
    }
    return support, meta


def _compute_copy_move_support_map(
    image: np.ndarray,
    viz_size: tuple[int, int],
    dense_map: Optional[np.ndarray] = None,
    ela_map: Optional[np.ndarray] = None,
    semantic_feat: Optional[torch.Tensor] = None,
    corr_feat: Optional[torch.Tensor] = None,
    fused_feat: Optional[torch.Tensor] = None,
) -> Optional[np.ndarray]:
    structure = _compute_copy_move_structure_map(
        semantic_feat,
        corr_feat,
        image,
        viz_size,
        dense_map=dense_map,
    )
    fused_map = _compute_feature_energy_map(fused_feat, viz_size)
    maps: list[np.ndarray] = []
    weights: list[float] = []

    if structure is not None:
        maps.append(structure)
        weights.append(0.46)
    if fused_map is not None:
        maps.append(fused_map)
        weights.append(0.32)
    if ela_map is not None:
        maps.append(_normalize_numpy_map(ela_map))
        weights.append(0.22)

    if not maps:
        return None

    total = np.zeros_like(maps[0], dtype=np.float32)
    weight_sum = max(sum(weights), 1e-6)
    for current_map, weight in zip(maps, weights):
        total += current_map * (weight / weight_sum)
    total = cv2.GaussianBlur(total, (0, 0), sigmaX=1.8, sigmaY=1.8)
    return _normalize_numpy_map(total)


def _compute_copy_move_structure_map(
    semantic_feat: Optional[torch.Tensor],
    corr_feat: Optional[torch.Tensor],
    image: np.ndarray,
    viz_size: tuple[int, int],
    dense_map: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    maps = []
    classical_map = _compute_classical_copy_move_map(image)
    if dense_map is not None:
        maps.append(_normalize_numpy_map(dense_map))

    if semantic_feat is not None:
        feat = semantic_feat.detach().float()
        _, _, height, width = feat.shape
        flat = F.normalize(feat.view(feat.shape[0], feat.shape[1], -1), dim=1)
        corr = torch.bmm(flat.transpose(1, 2), flat)[0]

        if corr.shape[0] > 1:
            corr.fill_diagonal_(0.0)
            yy, xx = torch.meshgrid(
                torch.arange(height, device=feat.device),
                torch.arange(width, device=feat.device),
                indexing="ij",
            )
            coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1).float()
            dist = torch.cdist(coords, coords, p=2)
            corr = corr.masked_fill(dist <= 1.75, 0.0)

            topk = min(max(4, corr.shape[0] // 12), corr.shape[0] - 1)
            if topk > 0:
                topk_vals = corr.topk(k=topk, dim=-1).values
                semantic_map = 0.64 * topk_vals[:, 0] + 0.36 * topk_vals.mean(dim=-1)
                semantic_map = semantic_map.view(1, 1, height, width)
                maps.append(_upsample_feature_map(semantic_map, viz_size))

    if corr_feat is not None:
        corr_energy = corr_feat.detach().float().pow(2).mean(dim=1, keepdim=True).sqrt()
        maps.append(_upsample_feature_map(corr_energy, viz_size))

    if classical_map is not None:
        maps.insert(0, classical_map)

    if not maps:
        return None

    if len(maps) == 1:
        return maps[0]

    weights = [0.38, 0.24, 0.22, 0.16]
    combined = np.zeros_like(maps[0], dtype=np.float32)
    for idx, current_map in enumerate(maps[: len(weights)]):
        combined += current_map * weights[idx]
    return _normalize_numpy_map(combined)


# ═══════════════════════════════════════════════════════════════
#   ROUTES
# ═══════════════════════════════════════════════════════════════

@app.on_event("startup")
async def startup():
    """Load model on server startup."""
    try:
        load_app_model(getattr(builtins, "_cli_checkpoint", None))
    except FileNotFoundError as e:
        print(f"[WARN] {e}. Server started without model.")


# ── Frontend SPA ──────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def serve_app():
    """Serve the React SPA index.html."""
    html_path = FRONTEND_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>ForensicLens v2.1</h1><p>Frontend not found. Run <code>npm run build</code> in frontend-app/. API available at /docs</p>",
        status_code=200,
    )


# Serve Vite build assets (JS/CSS/images)
assets_dir = FRONTEND_DIR / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

# Serve other static files from the build directory
if FRONTEND_DIR.exists():
    # Mount the entire build dir for favicon, manifest, etc.
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None, "version": "2.1.0"}


# ── Core Analysis Endpoint ────────────────────────────────────

@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Full forensic analysis: evidence heads + calibrated decision + visualization.
    """
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    t_start = time.perf_counter()

    # Read uploaded file
    try:
        contents = await file.read()
    except Exception as e:
        _metrics["total_errors"] += 1
        raise HTTPException(status_code=400, detail=f"Failed to read: {e}")

    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Max file size is 50 MB")

    sha256 = hashlib.sha256(contents).hexdigest()

    # Cache check
    if sha256 in _cache:
        _cache.move_to_end(sha256)
        cached = _cache[sha256].copy()
        cached["cached"] = True
        return JSONResponse(content=cached)

    # Open image
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception as e:
        _metrics["total_errors"] += 1
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {e}")

    if image.mode != "RGB":
        try:
            image = image.convert("RGB")
        except Exception:
            raise HTTPException(status_code=400, detail="Cannot convert to RGB")

    w, h = image.size
    if w > _cfg.max_resolution or h > _cfg.max_resolution:
        raise HTTPException(
            status_code=400,
            detail=f"Resolution {w}×{h} exceeds max {_cfg.max_resolution}px",
        )

    # Thumbnail for browser display
    thumb = None
    thumb_np = None
    try:
        thumb = image.copy()
        thumb.thumbnail((960, 960), Image.LANCZOS)
        thumb_np = np.array(thumb)
        thumb_buf = io.BytesIO()
        thumb.save(thumb_buf, format="PNG")
        original_b64 = base64.b64encode(thumb_buf.getvalue()).decode("utf-8")
    except Exception:
        original_b64 = None

    # Preprocess (v2.1 dual transform)
    try:
        x_forensic, x_clip = _transform(image)
        x_forensic = x_forensic.unsqueeze(0).to(_device)
        if x_clip is not None:
            x_clip = x_clip.unsqueeze(0).to(_device)
        if _cfg.use_channels_last:
            x_forensic = x_forensic.contiguous(memory_format=torch.channels_last)
            if x_clip is not None:
                x_clip = x_clip.contiguous(memory_format=torch.channels_last)
    except Exception as e:
        _metrics["total_errors"] += 1
        raise HTTPException(status_code=500, detail=f"Preprocessing failed: {e}")

    # Inference
    try:
        with torch.no_grad():
            with torch.amp.autocast(device_type=_device.type, enabled=_cfg.use_amp and _device.type == "cuda"):
                cm_logit, sp_logit, tamper_logit, mask_pred, extras = _model(
                    x_forensic, x_clip
                )
    except Exception as e:
        _metrics["total_errors"] += 1
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    # Calibrate probabilities
    cm_raw = cm_logit.squeeze().item()
    sp_raw = sp_logit.squeeze().item()
    cm_prob = calibrate_prob(cm_raw, "cm")
    sp_prob = calibrate_prob(sp_raw, "sp")
    cm_sigmoid = float(torch.sigmoid(torch.tensor(cm_raw)).item())
    sp_sigmoid = float(torch.sigmoid(torch.tensor(sp_raw)).item())
    print(f"[RAW] cm_logit={cm_raw:.4f} sp_logit={sp_raw:.4f} "
          f"cm_sigmoid={cm_sigmoid:.4f} sp_sigmoid={sp_sigmoid:.4f} "
          f"cm_calib={cm_prob:.4f} sp_calib={sp_prob:.4f}")
    tamper_prob = None
    tamper_raw = None
    if tamper_logit is not None:
        tamper_raw = tamper_logit.squeeze().item()
        tamper_prob = float(torch.sigmoid(torch.tensor(tamper_raw)).item())

    viz_image = thumb_np if thumb_np is not None else np.array(image)
    viz_size = (viz_image.shape[0], viz_image.shape[1])
    ela_map = _compute_ela_map(thumb if thumb is not None else image, target_size=viz_size)
    copy_move_dense_map, copy_move_meta = _compute_dense_copy_move_map(viz_image)
    splicing_support_map, splicing_meta = _compute_splicing_support_map(viz_image, ela_map=ela_map)
    copy_move_support_map = _compute_copy_move_support_map(
        viz_image,
        viz_size,
        dense_map=copy_move_dense_map,
        ela_map=ela_map,
        semantic_feat=getattr(_model, "_cached_semantic", None),
        corr_feat=getattr(_model, "_cached_corr", None),
        fused_feat=getattr(_model, "_cached_fused", None),
    )

    # Decision
    pred_label, raw_confidence = decide_v2(
        cm_prob,
        sp_prob,
        tamper_prob=tamper_prob,
        copy_move_area=float(copy_move_meta.get("area_06", 0.0)),
        copy_move_cluster=int(copy_move_meta.get("best_cluster", 0)),
        splicing_area=float(splicing_meta.get("area_06", 0.0)),
    )

    # Reliability score from reliability head
    reliability_score = extras.get("reliability", None)
    if reliability_score is not None:
        reliability_score = float(reliability_score.squeeze().item())
    else:
        reliability_score = None

    # Compute meaningful confidence (not just raw probability)
    from utils.runtime_v2 import compute_confidence
    confidence = compute_confidence(
        pred_label, cm_prob, sp_prob,
        thresholds=_thresholds,
        reliability=reliability_score,
    )

    inference_ms = (time.perf_counter() - t_start) * 1000

    # Confidence tier based on computed confidence
    if confidence >= 0.75:
        confidence_tier = "high"
    elif confidence >= 0.45:
        confidence_tier = "medium"
    else:
        confidence_tier = "low"

    # Generate explanation
    if pred_label == "Authentic":
        explanation = (
            f"Both evidence heads report low manipulation probability. "
            f"Copy-move evidence: {cm_prob*100:.1f}%. "
            f"Splicing evidence: {sp_prob*100:.1f}%. "
            f"Image appears authentic."
        )
    elif pred_label == "CopyMove":
        explanation = (
            f"The duplicate-structure evidence is strong enough to support a copy-move verdict "
            f"({cm_prob*100:.1f}% copy-move probability). "
            f"This suggests content was likely duplicated within the same image."
        )
    else:
        explanation = (
            f"The image shows tamper evidence consistent with a splice or inserted-content edit. "
            f"Splicing evidence: {sp_prob*100:.1f}%. "
            f"The duplicate-geometry signal was not strong enough to justify a copy-move verdict."
        )

    if confidence_tier == "low":
        explanation += (
            f" NOTE: The model's confidence is low ({confidence*100:.0f}%). "
            f"This result should be treated with caution."
        )

    summary = f"{pred_label} — CM: {cm_prob*100:.1f}%, SP: {sp_prob*100:.1f}%"

    # Grad-CAM visualization
    gradcam_b64 = None
    mask_b64 = None
    try:
        if _grad_cam is not None and pred_label != "Authentic":
            from utils.visualization import (
                draw_forensic_bounding_boxes,
                generate_spotlight_cam,
                refine_evidence_region,
            )

            structure_np = None

            mask_np = None
            if mask_pred is not None:
                raw_mask_np = F.interpolate(
                    mask_pred.detach(),
                    size=viz_size,
                    mode="bilinear",
                    align_corners=False,
                ).squeeze().float().cpu().numpy()
                raw_mask_np = np.nan_to_num(raw_mask_np.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if (
                    np.isfinite(raw_mask_np).all()
                    and float(np.std(raw_mask_np)) > 1e-5
                    and float(np.percentile(raw_mask_np, 99.0) - np.percentile(raw_mask_np, 50.0)) > 1e-5
                ):
                    mask_np = raw_mask_np

            if pred_label == "CopyMove":
                structure_np = copy_move_support_map
            elif pred_label == "Splicing":
                structure_np = splicing_support_map

            with torch.enable_grad():
                x_f = x_forensic.detach().clone().requires_grad_(True)
                cam_np = _grad_cam.generate(
                    x_f,
                    x_clip=x_clip,
                    target_head="cm" if pred_label == "CopyMove" else "sp",
                    image_size=viz_size,
                )

            # The ForensicAttributionEngine already fuses EigenCAM + HiResCAM,
            # so cam_np is the primary evidence map.
            cam_support = cam_np

            localization_support = cam_support
            if structure_np is not None:
                if pred_label == "Splicing":
                    localization_support = np.maximum(structure_np * 0.86, cam_support * 0.66).astype(np.float32)
                else:
                    localization_support = np.maximum(structure_np * 0.92, cam_support * 0.48).astype(np.float32)

            refined_region = refine_evidence_region(
                viz_image,
                localization_support,
                prediction=pred_label,
            )
            if refined_region is not None:
                if mask_np is None:
                    mask_np = refined_region
                else:
                    mask_np = np.maximum(mask_np, refined_region.astype(np.float32))

            blended = generate_spotlight_cam(
                viz_image,
                cam_support,
                mask=mask_np,
                structure=structure_np,
                prediction=pred_label,
            )

            buf = io.BytesIO()
            Image.fromarray(blended).save(buf, format="PNG")
            gradcam_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            label = f"SUSPECTED {pred_label.upper()}"
            overlay = draw_forensic_bounding_boxes(
                viz_image,
                cam_support,
                label=label,
                mask=mask_np,
                structure=structure_np,
                prediction=pred_label,
            )
            buf2 = io.BytesIO()
            Image.fromarray(overlay).save(buf2, format="PNG")
            mask_b64 = base64.b64encode(buf2.getvalue()).decode("utf-8")
    except Exception as e:
        import traceback
        print(f"[WARN] Grad-CAM failed: {e}")
        print(traceback.format_exc())

    # Build response
    analysis_id = str(uuid.uuid4())
    response = {
        "analysis_id": analysis_id,
        "sha256": sha256,
        "prediction": pred_label,
        "confidence": round(confidence, 4),
        "calibrated": _calibrators is not None,
        "confidence_tier": confidence_tier,
        "probabilities": {
            "Authentic": round(1.0 - max(cm_prob, sp_prob), 4),
            "CopyMove": round(cm_prob, 4),
            "Splicing": round(sp_prob, 4),
        },
        "evidence": {
            "cm_probability": round(cm_prob, 4),
            "sp_probability": round(sp_prob, 4),
            "tamper_probability": None if tamper_prob is None else round(tamper_prob, 4),
            "cm_raw_logit": round(cm_raw, 4),
            "sp_raw_logit": round(sp_raw, 4),
            "tamper_raw_logit": None if tamper_raw is None else round(tamper_raw, 4),
            "cm_threshold": _thresholds.get("cm_threshold", 0.5),
            "sp_threshold": _thresholds.get("sp_threshold", 0.5),
            "cm_delta": _thresholds.get("cm_delta", 0.0),
            "sp_delta": _thresholds.get("sp_delta", 0.0),
            "copy_move_area": round(float(copy_move_meta.get("area_06", 0.0)), 4),
            "copy_move_cluster": int(copy_move_meta.get("best_cluster", 0)),
            "splicing_area": round(float(splicing_meta.get("area_06", 0.0)), 4),
        },
        "explanation": explanation,
        "summary": summary,
        "inference_time_ms": round(inference_ms, 1),
        "input_resolution": [w, h],
        "model_version": "2.1.0",
        "ela_base64": None,      # ELA removed in v2.1
        "gradcam_base64": gradcam_b64,
        "original_base64": original_b64,
        "mask_base64": mask_b64,
        "cached": False,
    }

    # Cache
    _cache[sha256] = response.copy()
    if len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)

    _metrics["total_analyses"] += 1
    _metrics["latencies"].append(inference_ms)
    if len(_metrics["latencies"]) > 1000:
        _metrics["latencies"] = _metrics["latencies"][-500:]

    return JSONResponse(content=response)


# ── Legacy predict endpoint ───────────────────────────────────

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    return await analyze(file=file)


# ═══════════════════════════════════════════════════════════════
#   CASE MANAGEMENT (unchanged from v1)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/cases")
async def create_case(request: Request):
    data = await request.json()
    case_id = data.get("id", "").strip()
    if not case_id:
        raise HTTPException(status_code=400, detail="Case ID is required")

    case_file = CASES_DIR / f"{case_id}.json"
    if case_file.exists():
        raise HTTPException(status_code=409, detail="Case already exists")

    case = {
        "id": case_id,
        "investigator": data.get("investigator", ""),
        "department": data.get("department", ""),
        "notes": data.get("notes", ""),
        "created": datetime.utcnow().isoformat() + "Z",
        "analyses": [],
    }
    case_file.write_text(json.dumps(case, indent=2))
    return JSONResponse(content=case)


@app.get("/api/cases")
async def list_cases():
    cases = []
    for f in sorted(CASES_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            cases.append(json.loads(f.read_text()))
        except Exception:
            pass
    return JSONResponse(content=cases)


@app.get("/api/cases/{case_id}")
async def get_case(case_id: str):
    case_file = CASES_DIR / f"{case_id}.json"
    if not case_file.exists():
        raise HTTPException(status_code=404, detail="Case not found")
    return JSONResponse(content=json.loads(case_file.read_text()))


# ═══════════════════════════════════════════════════════════════
#   SYSTEM INFO & METRICS
# ═══════════════════════════════════════════════════════════════

@app.get("/api/system/info")
async def system_info():
    return JSONResponse(content={
        "model_version": "2.1.0",
        "calibration_method": (
            f"{_thresholds.get('cm_method', 'N/A')}/{_thresholds.get('sp_method', 'N/A')}"
            if _thresholds else "Uncalibrated"
        ),
        "dataset_sources": ["VISION", "DEFACTo CM", "DEFACTo SP", "CASIA v2", "CoMoFoD"],
        "input_resolution": f"{_cfg.image_size} × {_cfg.image_size}" if _cfg else "N/A",
        "feature_fusion": "CBAM Attention (Channel + Spatial) + BN-Inception",
        "backbone": "EfficientNet-B0 (Semantic) + MobileNetV3 (Texture) + CLIP ViT-B/16 (Context)",
        "architecture": "Two-head evidence (cm_head + sp_head) + calibrated decision",
        "model_loaded": _model is not None,
    })


@app.get("/api/metrics")
async def get_metrics():
    latencies = _metrics["latencies"]
    sorted_lat = sorted(latencies) if latencies else [0]
    return JSONResponse(content={
        "uptime_seconds": round(time.time() - _metrics["start_time"], 1),
        "total_analyses": _metrics["total_analyses"],
        "total_errors": _metrics["total_errors"],
        "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
        "p95_latency_ms": round(sorted_lat[int(len(sorted_lat) * 0.95)] if latencies else 0, 1),
        "cache_size": len(_cache),
        "model_loaded": _model is not None,
        "gpu_available": torch.cuda.is_available(),
    })


# ═══════════════════════════════════════════════════════════════
#   REPORT EXPORT (updated for v2.1)
# ═══════════════════════════════════════════════════════════════

@app.post("/api/report")
async def export_report(request: Request):
    data = await request.json()
    case = data.get("case", {})
    result = data.get("result", {})
    sha_hash = data.get("hash", "N/A")
    filename = data.get("filename", "Unknown")

    try:
        from fpdf import FPDF
        return _generate_pdf_report(case, result, sha_hash, filename)
    except ImportError:
        return _generate_text_report(case, result, sha_hash, filename)


def _generate_text_report(case, result, sha_hash, filename):
    evidence = result.get("evidence", {})
    lines = [
        "=" * 60,
        "  DIGITAL IMAGE FORENSIC VERIFICATION REPORT",
        "  ForensicLens v2.1 — Evidence-Based Analysis",
        "=" * 60,
        "",
        "CASE INFORMATION",
        f"  Case ID:        {case.get('id', 'N/A')}",
        f"  Investigator:   {case.get('investigator', 'N/A')}",
        f"  Department:     {case.get('department', 'N/A')}",
        f"  Date:           {datetime.utcnow().isoformat()}Z",
        "",
        "IMAGE METADATA",
        f"  Filename:       {filename}",
        f"  SHA-256:        {sha_hash}",
        "",
        "FORENSIC DECISION",
        f"  Result:         {result.get('prediction', 'N/A')}",
        f"  Confidence:     {(result.get('confidence', 0) * 100):.1f}%",
        "",
        "EVIDENCE SCORES",
        f"  Copy-Move Evidence: {evidence.get('cm_probability', 0)*100:.1f}% "
        f"(threshold: {evidence.get('cm_threshold', 0.5)*100:.0f}%)",
        f"  Splicing Evidence:  {evidence.get('sp_probability', 0)*100:.1f}% "
        f"(threshold: {evidence.get('sp_threshold', 0.5)*100:.0f}%)",
        "",
        "EXPLANATION",
        f"  {result.get('explanation', 'N/A')}",
        "",
        "=" * 60,
    ]
    report_text = "\n".join(lines)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="wb")
    tmp.write(report_text.encode("utf-8"))
    tmp.close()
    return FileResponse(tmp.name, media_type="text/plain",
                        filename=f"forensic_report_{case.get('id', 'report')}.txt")


def _generate_pdf_report(case, result, sha_hash, filename):
    from fpdf import FPDF
    evidence = result.get("evidence", {})

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 12, "DIGITAL IMAGE FORENSIC VERIFICATION REPORT", ln=True, align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, "ForensicLens v2.1 — Evidence-Based Analysis", ln=True, align="C")
    pdf.ln(4)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(8)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "CASE INFORMATION", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for label, val in [
        ("Case ID", case.get("id", "N/A")),
        ("Investigator", case.get("investigator", "N/A")),
        ("Department", case.get("department", "N/A")),
        ("Date", datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")),
    ]:
        pdf.cell(50, 6, f"  {label}:", ln=False)
        pdf.cell(0, 6, str(val), ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "IMAGE METADATA", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(50, 6, "  Filename:", ln=False)
    pdf.cell(0, 6, filename, ln=True)
    pdf.cell(50, 6, "  SHA-256:", ln=False)
    pdf.set_font("Courier", "", 8)
    pdf.cell(0, 6, sha_hash, ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, f"DECISION: {result.get('prediction', 'N/A')}", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(50, 6, "  Confidence:", ln=False)
    pdf.cell(0, 6, f"{(result.get('confidence', 0) * 100):.1f}%", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "EVIDENCE SCORES", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(50, 6, "  Copy-Move:", ln=False)
    pdf.cell(0, 6,
             f"{evidence.get('cm_probability', 0)*100:.1f}% "
             f"(threshold: {evidence.get('cm_threshold', 0.5)*100:.0f}%)", ln=True)
    pdf.cell(50, 6, "  Splicing:", ln=False)
    pdf.cell(0, 6,
             f"{evidence.get('sp_probability', 0)*100:.1f}% "
             f"(threshold: {evidence.get('sp_threshold', 0.5)*100:.0f}%)", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 8, "EXPLANATION", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, f"  {result.get('explanation', 'N/A')}")
    pdf.ln(6)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.cell(0, 6, f"Generated: {datetime.utcnow().isoformat()}Z | ForensicLens v2.1", ln=True, align="C")

    import tempfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf", mode="wb")
    pdf.output(tmp.name)
    tmp.close()
    return FileResponse(tmp.name, media_type="application/pdf",
                        filename=f"forensic_report_{case.get('id', 'report')}.pdf")


# ═══════════════════════════════════════════════════════════════
#   MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="ForensicLens v2.1 Server")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.checkpoint:
        builtins._cli_checkpoint = args.checkpoint

    uvicorn.run(app, host=args.host, port=args.port)
