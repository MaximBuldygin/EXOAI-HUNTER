# EXOAI HUNTER v4.0.0 — TESS Exoplanet Candidate Detection & Vetting Suite

**EXOAI HUNTER v4.0.0** is an end-to-end GPU-accelerated astrophysical pipeline and desktop GUI application for discovering, vetting, and visually inspecting transiting exoplanet candidates in **NASA TESS** light curves.

---

## Key Features (v4.0.0 Release)

1. **GPU-Accelerated Adaptive BLS Scanner (`tic_blind_search.py`)**
   - Direct streaming from the **MAST API** with multi-threaded prefetching and GPU-accelerated detrending (CUDA / RTX 3060).
   - Two-stage adaptive Box Least Squares (BLS) periodogram search (short-period `0.5–65 d` and multi-sector long-period `20–365 d`).
   - Automated stellar giant filtering ($R_* \le 3.5\,R_\odot$) via VizieR TIC v8.2.
   - Session-isolated pipeline mode (`--only-new`) to avoid re-processing historical candidate archives.

2. **TransitNet v4 Deep Learning Classifier (`transit_model_v4.pth`)**
   - 1D Convolutional Neural Network trained on real TESS/Kepler transits and TESS Eclipsing Binary negative samples (**91.3% validation accuracy** on unseen stars).
   - Evaluates phase-folded 201-bin transit windows in milliseconds.

3. **13-Catalog Parallel Astrophysical Cross-Match (`recheck_all.py`)**
   - Parallel 4-thread querying with automatic mirror failover across:
     1. NASA Exoplanet Archive (Confirmed Planets)
     2. TESS TOI Catalog
     3. TESS CTOI (Community TOIs)
     4. TESS Eclipsing Binary Catalog (Prša et al. 2022)
     5. ESA Gaia DR3 Non-Single Stars (NSS)
     6. ESA Gaia DR3 Astrometric Excess Noise (`RUWE > 1.4`)
     7. SIMBAD Astronomical Database
     8. AAVSO VSX Variable Star Index
     9. Washington Double Star Catalog (WDS)
     10. ZTF Periodic Variable Stars
     11. Kepler KOI Cumulative Catalog
     12. K2 EPIC Catalog
     13. ASAS-SN Variable Stars Catalog
   - Includes TESS $21''$ pixel crowding analysis and stellar density transit duration check ($T_{14} / T_{\max}$).

4. **5-Panel Astrophysical Deep Check (`deep_check.py`)**
   - Computes signal-to-noise ratio (SNR), planetary radius ($R_p \le 22\,R_\oplus$ filter), Odd-Even transit depth difference, secondary eclipse check at phase 0.5, and U-shape vs. V-shape bottom flatness.
   - Generates diagnostic PNG plots (`deep_plots/`).

5. **TPF Pixel-Level Difference Centroid Vetting (`centroid_check.py`)**
   - Downloads Target Pixel Files (TPF) with strict resource caps (**max 3 sectors / 6000 frames**) while preserving **100% of in-transit cadences**.
   - Measures median photocenter shift between out-of-transit and difference (`Out - In`) images (`ON-TARGET` $\le 0.35\text{ px}$ vs. `OFF-TARGET_BLEND`).

6. **Interactive HTML Dashboard & Smart Disk Cache Manager (`make_html.py`, `planet_hunter_gui.pyw`)**
   - Builds `EXOAI_HUNTER_v4_Report.html` with embedded diagnostic plots, direct ExoFOP-TESS / MAST links, and one-click filtering for `ON-TARGET` candidates.
   - Automatic cache enforcement (**2.0 GB limit**) and full cache wipe upon model retraining.

---

## Verified Benchmark Cases in v4.0.0

- **Confirmed Clean Candidate (`ON-TARGET`):** **TIC 459969365** ($P = 4.5055\text{ d}$, $R_p = 7.41\,R_\oplus$, $\text{SNR} = 124.7$, $\text{Deep Score} = 89.3/100$, TPF Centroid Shift $= 0.10\text{ px}$ / $2.1''$, clean across 12/13 catalogs, uncatalogued in TOI/CTOI).
- **Rejected Background Blend (`OFF-TARGET_BLEND`):** **TIC 373902815** ($P = 30.0054\text{ d}$, caught by TPF difference centroid with a shift of $2.4092\text{ px}$ / $\sim 50''$).

---

## Quick Start

### Option A: Windows Standalone Executable
Run `dist/EXOAI_HUNTER_v4.0.0.exe` directly (no Python installation required), or build it from source by double-clicking `build_exe.bat`.

### Option B: Run from Python Source
```bash
pip install -r requirements.txt
python planet_hunter_gui.pyw
```

---

## Citation & License
If you use **EXOAI HUNTER** in your research or CTOI submissions, please cite the software via `CITATION.cff` (Zenodo DOI).
