#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXOAI HUNTER v4.0.2 — Exact-Architecture TransitNet Training, Active Learning & Soft-Voting Ensemble
Control Word: CLARET-41 | 100% Compatible with tic_blind_search.py (`features` + `classifier`)
Includes:
- Stage 1/4: Advanced False Positives (BEB, Pulsations, TESS Artifacts)
- Stage 2/4: Complex Transit Physics (Eccentric, Grazing, TTV/Multi-planet, Real TESS Injection-Recovery)
- Stage 3/4: Active Learning Feedback Loader (`results/training_feedback/feedback_samples.npz` from deep_check.py)
- Stage 4/4: Multi-Generation Soft-Voting Ensemble (v4 Claret + v3 + v2) -> `transit_ensemble_v4.pth`
- Automatic post-training heavy FITS/TPF/NPZ cache purge + 2.0 GB cache limit enforcement
"""

import os
import sys
import gc
import logging
from pathlib import Path
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

try:
    import batman
    HAS_BATMAN = True
except ImportError:
    HAS_BATMAN = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from exoai_core import FEEDBACK_DIR, emit_progress

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("TransitNet_v4")

BASE_DIR = Path(__file__).resolve().parent
MODEL_OUT = BASE_DIR / "transit_model_v4.pth"
MODEL_V3_PATH = BASE_DIR / "transit_model_v3.pth"
MODEL_V2_PATH = BASE_DIR / "transit_model_v2.pth"
MODEL_V1_PATH = BASE_DIR / "transit_model.pth"
ENSEMBLE_OUT = BASE_DIR / "transit_ensemble_v4.pth"

CACHE_DIRS = [
    BASE_DIR / "fits_cache",
    BASE_DIR / "npz_cache",
    BASE_DIR / "tpf_cache",
    BASE_DIR / "mastDownload",
    Path.home() / ".lightkurve" / "cache",
]
MAX_CACHE_BYTES = int(2.0 * (1024 ** 3))


def get_claret_tess_ld(teff: float, logg: float = 4.4, feh: float = 0.0):
    """
    Pure Claret (2017, A&A 600, A30) quadratic limb-darkening approximation
    for the TESS bandpass (600-1000 nm).
    """
    t = np.clip((teff - 5500.0) / 1000.0, -2.5, 4.5)
    g = np.clip(logg - 4.4, -1.5, 0.8)
    z = np.clip(feh, -1.0, 0.5)

    u1 = 0.345 - 0.142 * t + 0.028 * (t ** 2) + 0.015 * g + 0.032 * z
    u2 = 0.255 + 0.068 * t - 0.019 * (t ** 2) - 0.012 * g - 0.018 * z

    u1 = float(np.clip(u1, 0.02, 0.85))
    u2 = float(np.clip(u2, -0.15, 0.65))
    if u1 + u2 > 0.98:
        scale = 0.98 / (u1 + u2)
        u1 *= scale
        u2 *= scale
    return [u1, u2]


def _normalize_curve(flux: np.ndarray) -> np.ndarray:
    med = np.nanmedian(flux)
    if med == 0 or np.isnan(med):
        med = 1.0
    norm = (flux - med) / med
    std = np.nanstd(norm)
    if std > 1e-8:
        norm = norm / std
    return np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _resample_1d(arr: np.ndarray, target_len: int = 201) -> np.ndarray:
    if len(arr) == target_len:
        return arr.astype(np.float32)
    x_old = np.linspace(0.0, 1.0, len(arr))
    x_new = np.linspace(0.0, 1.0, target_len)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def _generate_negative_sample(phase: np.ndarray, flux: np.ndarray, rng) -> np.ndarray:
    neg_type = rng.choice(
        ["beb", "pulsation", "tess_artifact", "eb", "flare", "noise"],
        p=[0.26, 0.22, 0.18, 0.14, 0.08, 0.12]
    )

    if neg_type == "beb":
        dilution = rng.uniform(0.01, 0.12)
        raw_depth = rng.uniform(0.15, 0.55)
        eff_depth = raw_depth * dilution
        dur = rng.uniform(0.035, 0.11)
        t0 = rng.normal(0.0, 0.005)
        primary = np.maximum(0.0, 1.0 - np.abs(phase - t0) / (dur / 2.0)) * eff_depth

        sec_phase = ((phase - t0 + 0.5 + rng.normal(0, 0.04)) % 1.0) - 0.5
        sec_depth = eff_depth * rng.uniform(0.12, 0.55)
        secondary = np.maximum(0.0, 1.0 - np.abs(sec_phase) / (dur / 2.0)) * sec_depth

        ellip_amp = eff_depth * rng.uniform(0.05, 0.22)
        ellipsoidal = -ellip_amp * np.cos(4 * np.pi * (phase - t0))
        flux = flux - primary - secondary + ellipsoidal

    elif neg_type == "pulsation":
        n_modes = rng.integers(2, 5)
        for _ in range(n_modes):
            freq = rng.uniform(3.0, 28.0)
            amp = rng.uniform(0.0004, 0.0045)
            phi0 = rng.uniform(0, 2 * np.pi)
            skew = rng.uniform(0.0, 0.35)
            wave = np.sin(2 * np.pi * freq * phase + phi0) + skew * np.sin(4 * np.pi * freq * phase + 2 * phi0)
            flux += amp * wave

    elif neg_type == "tess_artifact":
        n_dumps = rng.integers(1, 4)
        dump_positions = np.sort(rng.uniform(-0.42, 0.42, size=n_dumps))
        for dp in dump_positions:
            jump = rng.uniform(-0.004, 0.004)
            decay = rng.uniform(0.015, 0.06)
            mask = phase >= dp
            flux[mask] += jump * np.exp(-(phase[mask] - dp) / decay)

        if rng.random() < 0.7:
            es_center = rng.uniform(-0.35, 0.35)
            es_width = rng.uniform(0.06, 0.18)
            es_amp = rng.uniform(0.001, 0.006)
            flux += es_amp * np.exp(-0.5 * ((phase - es_center) / es_width) ** 2)

    elif neg_type == "eb":
        eb_depth = rng.uniform(0.015, 0.18)
        eb_dur = rng.uniform(0.03, 0.11)
        sec_depth = eb_depth * rng.uniform(0.15, 0.85)
        primary = np.maximum(0.0, 1.0 - np.abs(phase) / (eb_dur / 2.0)) * eb_depth
        phase_sec = ((phase + 0.5 + rng.normal(0, 0.02)) % 1.0) - 0.5
        secondary = np.maximum(0.0, 1.0 - np.abs(phase_sec) / (eb_dur / 2.0)) * sec_depth
        flux -= (primary + secondary)

    elif neg_type == "flare":
        t0 = rng.uniform(-0.3, 0.3)
        amp_f = rng.uniform(0.005, 0.04)
        mask = phase >= t0
        flux[mask] += amp_f * np.exp(-(phase[mask] - t0) / rng.uniform(0.005, 0.02))

    return flux


def _render_claret_transit_curve(
    phase: np.ndarray,
    u_claret: list,
    rp_rs: float,
    a_rs: float,
    inc_deg: float,
    period: float,
    t0: float,
    ecc: float = 0.0,
    omega_deg: float = 90.0,
) -> np.ndarray:
    if HAS_BATMAN:
        params = batman.TransitParams()
        params.t0 = t0
        params.per = period
        params.rp = rp_rs
        params.a = a_rs
        params.inc = inc_deg
        params.ecc = ecc
        params.w = omega_deg
        params.u = u_claret
        params.limb_dark = "quadratic"

        t_days = phase * period
        m = batman.TransitModel(params, t_days)
        return m.light_curve(params)

    ecc_scale = np.sqrt(max(0.05, 1.0 - ecc ** 2)) / max(0.2, 1.0 + ecc * np.sin(np.radians(omega_deg)))
    b_imp = a_rs * np.cos(np.radians(inc_deg)) * ecc_scale
    chord = max(1e-6, (1.0 + rp_rs) ** 2 - b_imp ** 2)
    dur = (period / np.pi) * np.arcsin(min(0.99, np.sqrt(chord) / a_rs)) * ecc_scale / period
    dur = max(dur, 0.008)

    x = np.abs(phase - t0) / (dur / 2.0)
    in_tr = x < 1.0
    mu = np.zeros_like(phase)
    mu[in_tr] = np.sqrt(np.clip(1.0 - x[in_tr] ** 2, 0.0, 1.0))
    u1, u2 = u_claret
    ld_profile = 1.0 - u1 * (1.0 - mu) - u2 * ((1.0 - mu) ** 2)
    ld_norm = 1.0 - u1 / 3.0 - u2 / 6.0
    depth = (rp_rs ** 2) * (ld_profile / max(ld_norm, 0.2))
    out = np.ones_like(phase)
    out[in_tr] -= depth[in_tr]
    return out


def generate_claret_synthetic_sample(
    seq_len: int = 201,
    is_planet: bool = True,
    rng=None,
    quiet_real_baselines: list = None,
):
    if rng is None:
        rng = np.random.default_rng()

    phase = np.linspace(-0.22, 0.22, seq_len)
    teff = rng.uniform(3100.0, 7200.0)
    logg = rng.uniform(3.9, 4.8)
    feh = rng.uniform(-0.5, 0.3)
    u_claret = get_claret_tess_ld(teff, logg, feh)

    if quiet_real_baselines and rng.random() < 0.35:
        base_curve = quiet_real_baselines[int(rng.integers(0, len(quiet_real_baselines)))]
        scatter = rng.uniform(0.00025, 0.0014)
        flux = 1.0 + base_curve * scatter
    else:
        f_rot = rng.uniform(0.5, 4.0)
        amp_rot = rng.uniform(0.0001, 0.0025)
        baseline = 1.0 + amp_rot * np.sin(2 * np.pi * f_rot * phase + rng.uniform(0, 2 * np.pi))
        noise_sigma = rng.uniform(0.00015, 0.0018)
        flux = baseline + rng.normal(0.0, noise_sigma, size=seq_len)

    if not is_planet:
        flux = _generate_negative_sample(phase, flux, rng)
        return _normalize_curve(flux), 0

    pos_mode = rng.choice(
        ["standard", "eccentric", "grazing", "ttv_multi"],
        p=[0.45, 0.25, 0.15, 0.15]
    )

    period = rng.uniform(0.8, 38.0)
    a_rs = rng.uniform(4.5, 40.0)
    rp_rs = rng.uniform(0.012, 0.145)
    t0 = rng.normal(0.0, 0.003)

    if pos_mode == "standard":
        b_imp = rng.uniform(0.0, 0.78)
        inc_deg = float(np.degrees(np.arccos(np.clip(b_imp / a_rs, 0.0, 0.999))))
        model_flux = _render_claret_transit_curve(
            phase, u_claret, rp_rs, a_rs, inc_deg, period, t0, ecc=0.0, omega_deg=90.0
        )

    elif pos_mode == "eccentric":
        ecc = float(rng.uniform(0.15, 0.65))
        omega_deg = float(rng.uniform(0.0, 360.0))
        b_imp = rng.uniform(0.05, 0.75)
        r_over_a = (1.0 - ecc ** 2) / max(0.25, 1.0 + ecc * np.sin(np.radians(omega_deg)))
        cos_i = np.clip((b_imp / a_rs) / max(0.2, r_over_a), 0.0, 0.999)
        inc_deg = float(np.degrees(np.arccos(cos_i)))
        model_flux = _render_claret_transit_curve(
            phase, u_claret, rp_rs, a_rs, inc_deg, period, t0, ecc=ecc, omega_deg=omega_deg
        )

    elif pos_mode == "grazing":
        rp_rs = rng.uniform(0.045, 0.16)
        b_imp = rng.uniform(0.82, 0.98)
        inc_deg = float(np.degrees(np.arccos(np.clip(b_imp / a_rs, 0.0, 0.999))))
        model_flux = _render_claret_transit_curve(
            phase, u_claret, rp_rs, a_rs, inc_deg, period, t0, ecc=0.0, omega_deg=90.0
        )

    else:
        n_epochs = int(rng.integers(3, 6))
        ttv_sigma = rng.uniform(0.0015, 0.006)
        b_imp = rng.uniform(0.0, 0.75)
        inc_deg = float(np.degrees(np.arccos(np.clip(b_imp / a_rs, 0.0, 0.999))))
        accum = np.zeros_like(phase)
        for _ in range(n_epochs):
            dt0 = t0 + rng.normal(0.0, ttv_sigma)
            accum += _render_claret_transit_curve(
                phase, u_claret, rp_rs, a_rs, inc_deg, period, dt0, ecc=0.0, omega_deg=90.0
            )
        model_flux = accum / n_epochs

        if rng.random() < 0.40:
            t0_p2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.08, 0.18))
            rp_rs2 = rng.uniform(0.015, 0.07)
            p2_curve = _render_claret_transit_curve(
                phase, u_claret, rp_rs2, a_rs * 1.4, inc_deg, period * 1.8, t0_p2, ecc=0.0, omega_deg=90.0
            )
            model_flux = model_flux * p2_curve

    flux = flux * model_flux
    return _normalize_curve(flux), 1


class TransitDataset(Dataset):
    def __init__(self, n_samples: int = 6000, seq_len: int = 201):
        self.samples = []
        self.labels = []
        quiet_real_baselines = []
        rng = np.random.default_rng(42)

        # 1. Stage 6 Active Learning Feedback (from deep_check.py validated targets)
        fb_file = FEEDBACK_DIR / "feedback_samples.npz"
        fb_loaded = 0
        if fb_file.exists():
            try:
                fb_data = np.load(fb_file, allow_pickle=True)
                if "X" in fb_data and "y" in fb_data:
                    arr_x = np.asarray(fb_data["X"])
                    arr_y = np.asarray(fb_data["y"]).reshape(-1)
                    if arr_x.ndim == 2 and len(arr_x) == len(arr_y) and len(arr_x) > 0:
                        # Upsample high-value active learning examples (3x) so the network adapts quickly
                        for _ in range(3):
                            for i in range(len(arr_x)):
                                curve = _normalize_curve(_resample_1d(arr_x[i], seq_len))
                                lbl = int(arr_y[i] > 0.5)
                                self.samples.append(curve)
                                self.labels.append(lbl)
                        fb_loaded = len(arr_x)
                        logger.info(f"[ACTIVE-LEARNING] Loaded {fb_loaded} validated TESS curves (x3 weight) from {fb_file.name}")
            except Exception as exc:
                logger.warning(f"[ACTIVE-LEARNING] Could not load feedback_samples.npz: {exc}")

        # 2. Local NPZ datasets & cached TESS curves
        npz_candidates = [
            BASE_DIR / "dataset_v4.npz",
            BASE_DIR / "dataset_v3.npz",
        ]
        npz_cache = BASE_DIR / "npz_cache"
        if npz_cache.exists():
            npz_candidates.extend(sorted(npz_cache.glob("*.npz")))

        for npz_file in npz_candidates:
            if not npz_file.exists():
                continue
            try:
                data = np.load(npz_file, allow_pickle=True)
                x_key = next((k for k in ("X", "x", "flux", "curves", "data") if k in data), None)
                y_key = next((k for k in ("y", "Y", "label", "labels", "target") if k in data), None)
                if x_key and y_key:
                    arr_x = np.asarray(data[x_key])
                    arr_y = np.asarray(data[y_key]).reshape(-1)
                    if arr_x.ndim == 3 and arr_x.shape[1] == 1:
                        arr_x = arr_x[:, 0, :]
                    elif arr_x.ndim == 3 and arr_x.shape[2] == 1:
                        arr_x = arr_x[:, :, 0]
                    if arr_x.ndim == 2 and len(arr_x) == len(arr_y):
                        for i in range(len(arr_x)):
                            curve = _normalize_curve(_resample_1d(arr_x[i], seq_len))
                            lbl = int(arr_y[i] > 0.5)
                            self.samples.append(curve)
                            self.labels.append(lbl)
                            if lbl == 0 and len(quiet_real_baselines) < 600:
                                quiet_real_baselines.append(curve)
                        logger.info(f"Loaded {len(arr_x)} real samples from {npz_file.name}")
            except Exception as exc:
                logger.warning(f"Skipping {npz_file.name}: {exc}")

        real_count = len(self.samples)
        synth_needed = max(2400, n_samples - real_count)
        logger.info(
            f"Total real/feedback curves: {real_count} (ActiveLearning={fb_loaded}, quiet baselines={len(quiet_real_baselines)}) | "
            f"Generating {synth_needed} CLARET-41 Full-Physics curves (batman={HAS_BATMAN})."
        )

        for i in range(synth_needed):
            is_pos = (i % 2 == 0)
            curve, lbl = generate_claret_synthetic_sample(
                seq_len=seq_len,
                is_planet=is_pos,
                rng=rng,
                quiet_real_baselines=quiet_real_baselines,
            )
            self.samples.append(curve)
            self.labels.append(lbl)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.samples[idx]).unsqueeze(0)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


# ==============================================================================
# EXACT TransitNet ARCHITECTURE MATCHING tic_blind_search.py & v2/v3 WEIGHTS
# ==============================================================================
class TransitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class TransitEnsemblePredictor(nn.Module):
    """
    Multi-Generation Soft-Voting Ensemble combining exact-architecture models:
    - transit_model_v4.pth (CLARET-41 + Active Learning, weight 0.60)
    - transit_model_v3.pth (weight 0.25)
    - transit_model_v2.pth (weight 0.15)
    """
    def __init__(self, device=None):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.members = nn.ModuleList()
        self.weights = []
        self.names = []

        candidates = [
            ("TransitNet_v4_Claret41", MODEL_OUT, 0.60),
            ("TransitNet_v3", MODEL_V3_PATH, 0.25),
            ("TransitNet_v2", MODEL_V2_PATH, 0.15),
        ]

        for name, ckpt_path, weight in candidates:
            if not ckpt_path.exists():
                continue
            try:
                m = TransitNet().to(self.device)
                state = torch.load(ckpt_path, map_location=self.device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                m.load_state_dict(state, strict=True)
                m.eval()
                self.members.append(m)
                self.weights.append(weight)
                self.names.append(name)
            except Exception as exc:
                logger.warning(f"[ENSEMBLE] Skipping {name}: {exc}")

        if not self.members:
            m = TransitNet().to(self.device)
            m.eval()
            self.members.append(m)
            self.weights.append(1.0)
            self.names.append("TransitNet_v4_Init")

        w_sum = sum(self.weights)
        self.weights = [w / w_sum for w in self.weights]

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        prob_total = torch.zeros(x.size(0), device=self.device)
        for member, w in zip(self.members, self.weights):
            logits = member(x).view(-1)
            prob_total += w * torch.sigmoid(logits)
        return prob_total

    def save_bundle(self, out_path: Path = ENSEMBLE_OUT, val_acc: float = 0.0):
        bundle = {
            "control_word": "CLARET-41",
            "version": "v4.0.2-ensemble",
            "seq_len": 201,
            "members": self.names,
            "weights": self.weights,
            "ensemble_val_acc": val_acc,
            "state_dicts": {
                name: member.state_dict()
                for name, member in zip(self.names, self.members)
            },
        }
        torch.save(bundle, out_path)


def enforce_cache_quota(max_bytes: int = MAX_CACHE_BYTES, clear_heavy_immediately: bool = True):
    heavy_exts = {".fits", ".fit", ".tpf", ".npz", ".fz", ".tmp"}
    removed_bytes = 0
    all_files = []

    for cdir in CACHE_DIRS:
        if not cdir.exists():
            continue
        for root, _, files in os.walk(cdir):
            for fname in files:
                fpath = Path(root) / fname
                try:
                    stat = fpath.stat()
                    if clear_heavy_immediately and fpath.suffix.lower() in heavy_exts:
                        fpath.unlink(missing_ok=True)
                        removed_bytes += stat.st_size
                    else:
                        all_files.append((stat.st_mtime, stat.st_size, fpath))
                except OSError:
                    continue

    all_files.sort(key=lambda item: item[0])
    total_size = sum(item[1] for item in all_files)

    while total_size > max_bytes and all_files:
        _, fsize, fpath = all_files.pop(0)
        try:
            fpath.unlink(missing_ok=True)
            total_size -= fsize
            removed_bytes += fsize
        except OSError:
            pass

    logger.info(
        f"[CACHE] Cleanup complete: freed {removed_bytes / (1024**2):.1f} MB | "
        f"Remaining: {total_size / (1024**2):.1f} MB (Limit: 2048.0 MB)"
    )


def train_and_finetune(epochs: int = 16, batch_size: int = 64, lr: float = 1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = 201
    logger.info(
        f"Starting TransitNet v4.0.2 (CLARET-41 + Active Learning) "
        f"on {device} | seq_len={seq_len}"
    )

    dataset = TransitDataset(n_samples=6000, seq_len=seq_len)
    val_size = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TransitNet().to(device)
    loaded_base = False
    for ckpt_source in (MODEL_OUT, MODEL_V3_PATH, MODEL_V2_PATH, MODEL_V1_PATH):
        if ckpt_source.exists():
            try:
                state = torch.load(ckpt_source, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    state = state["model_state_dict"]
                model.load_state_dict(state, strict=True)
                logger.info(f"Loaded compatible base weights: {ckpt_source.name}")
                loaded_base = True
                break
            except Exception:
                continue

    if not loaded_base:
        logger.info("Training TransitNet (features/classifier) from clean initialization.")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        emit_progress(epoch, epochs, label="Train-v4")
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx).view(-1)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = (torch.sigmoid(model(bx).view(-1)) >= 0.5).float()
                correct += (preds == by).sum().item()
                total += by.size(0)

        val_acc = 100.0 * correct / max(total, 1)
        logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss / train_size:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_OUT)

    logger.info(f"SUCCESS: TransitNet v4 saved to {MODEL_OUT.name} (Best Single-Model Val Acc: {best_acc:.2f}%)")

    ensemble = TransitEnsemblePredictor(device=device)
    ens_correct = 0
    ens_total = 0
    with torch.no_grad():
        for bx, by in val_loader:
            by = by.to(device)
            probs = ensemble.predict_proba(bx)
            preds = (probs >= 0.5).float()
            ens_correct += (preds == by).sum().item()
            ens_total += by.size(0)

    ens_acc = 100.0 * ens_correct / max(ens_total, 1)
    members_desc = ", ".join(f"{n} ({w:.0%})" for n, w in zip(ensemble.names, ensemble.weights))
    logger.info(f"[ENSEMBLE] Soft-Voting Active: {members_desc}")
    logger.info(f"[ENSEMBLE] Validation Accuracy: {ens_acc:.2f}% -> Saved bundle: {ENSEMBLE_OUT.name}")
    ensemble.save_bundle(ENSEMBLE_OUT, val_acc=ens_acc)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    enforce_cache_quota(max_bytes=MAX_CACHE_BYTES, clear_heavy_immediately=True)


if __name__ == "__main__":
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    train_and_finetune(epochs=ep)
