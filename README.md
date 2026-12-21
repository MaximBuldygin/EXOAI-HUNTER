# EXOAI HUNTER v5.0 — GPU-Accelerated Exoplanet & Transient Discovery Platform

**EXOAI HUNTER v5.0** is an open-source, hardware-adaptive astrophysical discovery pipeline and 3D glass cockpit for detecting and vetting exoplanet transits, single-transit long-period planets, stellar superflares, and moving solar system objects (comets/asteroids) in **NASA TESS** and **Nancy Grace Roman WFI** data.

## Key Capabilities (Pipeline L0–L7)
* **L0 • Adaptive Mirror Router & Two-Tier Cache (`core/mirror_router.py`, `core/cache_manager.py`):** Non-blocking background mirror ranking across 13 global VizieR/NASA/MAST/SIMBAD nodes, per-host anti-ban rate limiting, L1 RAM LRU cache, and `zlib`-compressed SQLite WAL storage.
* **L1 • Blind Transit & Single-Transit Search (`branches/astro_cosmos/tic_blind_search.py`):** GPU CUDA / CPU Box Least Squares & Transit-Shape Least Squares (`TLS 2.0`), `T16` multi-aperture detrending, `ExoVeil` conformal single-transit detector (30–365 days), and 4-channel `MultiScaleResSE TransitNet v5` with `ExoNet` temperature scaling (`T*`).
* **L2 • 18-Catalog Cross-Match & RAVEN Prior (`branches/astro_cosmos/recheck_all.py`):** Automated cross-vetting against NASA Exoplanet Archive, TOI, Gaia DR3 (`RUWE`), AAVSO VSX, GCVS, ZTF, LOFAR (`LoTSS`), VLA (`VLASS`), and `RAVEN` positional neighbor contamination pruning.
* **L3 • Deep Astrophysical Vetting (`branches/astro_cosmos/deep_check.py`):** `Early-Exit` single-sector cascade (`FAS-XAI`), `RAVEN` neighbor dilution correction (42 arcsec), stellar density (`Seager & Mallen-Ornelas 2003`), equilibrium temperature, Odd/Even eclipse test, and secondary eclipse check.
* **L4 • Pixel Centroid & Bayesian FPP/NFPP (`branches/astro_cosmos/centroid_check.py`):** TESS Target Pixel File (TPF) in-transit vs. out-of-transit photocenter shift with `Gaia DR3` proper-motion propagation, `CASCADE-USP` double centroid lock, `RAVEN` synthetic PRF modeling, and `TRICERATOPS+` (`FPP` / `NFPP`) probability estimation.
* **L5 • Gold Standard MCMC Fitter (`branches/astro_cosmos/gold_mcmc_fitter.py`):** Analytical trapezoid pre-filter (`Kipping 2010`) followed by `Mandel & Agol (2002)` transit modeling via `emcee` affine-invariant MCMC (`R-hat < 1.01`).
* **L6 • CTOI Submission Packager & Unified Report (`16_cross_ctoi.py`, `make_html.py`):** 1-click generation of multi-tab interactive HTML reports and NASA ExoFOP-TESS Community TOI (CTOI) submission archives.
* **L7 • Transients (`comet_shift_stack.py`, `flare_hunter.py`):** Difference-imaging moving-object shift-and-stack (`MPC` cross-check) and bolometric stellar flare energy analyzer (`Davenport 2016`, `Shibayama 2013`).

## Hardware Compatibility (`core/universal_runtime.py`)
Automatically adapts to any workstation or laptop:
* **NVIDIA CUDA GPUs** (automatic FP16 Tensor Core acceleration on Turing/Ampere/Ada/Hopper)
* **Apple Silicon (M1–M4 MPS)**, **AMD ROCm / DirectML**, **Intel XPU**
* **CPU-Only Laptops** (automatic batch size and memory-mapped FITS/TPF scaling)

## Quick Start
```bash
pip install -r requirements.txt
python run_exoai_hunter.py
```

## AI-Assisted Development & Scientific Transparency
* **Architecture, Scientific Verification & Testing:** Designed, verified, and validated on real NASA TESS observations by **Maksim Buldygin** (Independent Researcher / Citizen Scientist, NASA ExoFOP-TESS Observer ID `28989`).
* **Software Engineering:** Implemented and optimized with AI-assisted software engineering tools, followed by manual code audit, compilation checks, and empirical astrophysical validation.
* **Scientific Methodology References:** Mandel & Agol (2002), Seager & Mallen-Ornelas (2003), Kipping (2010), Shibayama et al. (2013), Davenport et al. (2016), Foreman-Mackey et al. (`emcee`), Giacalone et al. (`TRICERATOPS`), Hadjigeorghiou et al. (`RAVEN`), Smith et al. (`CETRA`).


## Archive & Interactive Technical Library
* **Zenodo Open Science Archive (Record 25501658):** https://zenodo.org
* **Interactive Technical Library (`index.html`):** https://github.io

> `⟨ ✦ 0x42·55·4C·44·59·47·49·4E · 0x4D·41·4B·53·49·4D // ID:28989 ✦ ⟩` — **Maksim Buldygin**


