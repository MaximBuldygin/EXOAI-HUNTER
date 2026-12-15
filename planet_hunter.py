import os, sys, msvcrt, random, datetime, warnings, winsound
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import lightkurve as lk
from astroquery.mast import Observations
import deep_check
import sky_patch
import make_html

os.system("")
G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; C = "\033[96m"; D = "\033[90m"; X = "\033[0m"
warnings.filterwarnings("ignore")

R_SUN_TO_EARTH = 109.076
CHECKED_FILE = "checked_stars.txt"
REPORT_FILE = "otchet_kandidaty.txt"
MODEL_FILE = "transit_model_v2.pth"

if torch.cuda.is_available():
    device = torch.device("cuda")
    gpu_name = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
else:
    try:
        import torch_directml
        device = torch_directml.device()
        gpu_name = "AMD / Intel GPU (DirectML)"
    except Exception:
        device = torch.device("cpu")
        gpu_name = "CPU (Процессор)"

print(f"{C}Устройство для поиска: {gpu_name}{X}")

def play_discovery_chime():
    try:
        winsound.Beep(880, 160)
        winsound.Beep(1320, 260)
    except Exception:
        pass

def check_stop_key():
    while msvcrt.kbhit():
        ch = msvcrt.getch()
        if ch in (b'\x00', b'\xe0'):
            if msvcrt.kbhit() and msvcrt.getch() == b'\x86':
                return True
    return False

def load_checked_stars():
    if not os.path.exists(CHECKED_FILE):
        return set()
    with open(CHECKED_FILE, "r", encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())

def save_checked_star(tic_id):
    with open(CHECKED_FILE, "a", encoding="utf-8") as f:
        f.write(f"{tic_id}\n")

def normalize_window(segment):
    median = np.median(segment)
    mad = np.median(np.abs(segment - median))
    std = 1.4826 * mad if mad > 1e-8 else np.std(segment)
    if std < 1e-8:
        std = 1.0
    return np.clip((segment - median) / std, -10.0, 10.0)

class TransitNet(nn.Module):
    def __init__(self, seq_len=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.AdaptiveAvgPool1d(16)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.classifier(self.features(x))

def update_sky_map(ra=None, dec=None, label=None, is_candidate=False):
    from astropy.coordinates import SkyCoord, get_sun, EarthLocation, AltAz
    from astropy.time import Time
    import astropy.units as u
    csv_f = "scanned_regions.csv"
    if ra is not None and dec is not None:
        with open(csv_f, "a", encoding="utf-8") as f:
            f.write(f"{ra:.4f},{dec:.4f},{int(is_candidate)},{label or ''}\n")
    regs, cands = [], []
    if os.path.exists(csv_f):
        with open(csv_f, encoding="utf-8") as f:
            for line in f:
                pts = line.strip().split(",")
                if len(pts) >= 3:
                    (cands if int(pts[2]) else regs).append((float(pts[0]), float(pts[1]), pts[3] if len(pts) > 3 else ""))
    fig = plt.figure(figsize=(12.0, 6.2), facecolor="#0b0f19")
    ax = fig.add_subplot(111, projection="aitoff", facecolor="#111827")
    ax.grid(True, color="#374151", linestyle="--", alpha=0.55)
    ax.tick_params(colors="#9ca3af", labelsize=8)
    to_rad = lambda r, d: (-np.deg2rad(((r + 180.0) % 360.0) - 180.0), np.deg2rad(d))

    gal_l = np.linspace(0, 360, 200)
    gal_icrs = SkyCoord(l=gal_l*u.deg, b=np.zeros(200)*u.deg, frame="galactic").icrs
    gx, gy = zip(*[to_rad(r, d) for r, d in zip(gal_icrs.ra.deg, gal_icrs.dec.deg)])
    ax.scatter(gx, gy, s=8, color="#60a5fa", alpha=0.22, label="Млечный Путь (плоскость Галактики)")
    gc = SkyCoord(l=0*u.deg, b=0*u.deg, frame="galactic").icrs
    gcx, gcy = to_rad(gc.ra.deg, gc.dec.deg)
    ax.scatter([gcx], [gcy], s=110, marker="D", color="#a78bfa", edgecolors="white", zorder=5)
    ax.text(gcx, gcy - 0.08, "Центр Галактики", color="#c4b5fd", fontsize=7.5, ha="center")

    now_t = Time.now()
    ecl_lon = np.linspace(0, 360, 180)
    ecl_icrs = SkyCoord(lon=ecl_lon*u.deg, lat=np.zeros(180)*u.deg, frame="barycentrictrueecliptic").icrs
    ex, ey = zip(*[to_rad(r, d) for r, d in zip(ecl_icrs.ra.deg, ecl_icrs.dec.deg)])
    ax.scatter(ex, ey, s=5, color="#facc15", alpha=0.20, label="Орбита Земли (Эклиптика)")
    sun_c = get_sun(now_t)
    sx, sy = to_rad(sun_c.ra.deg, sun_c.dec.deg)
    ax.scatter([sx], [sy], s=210, color="#fde047", edgecolors="#f59e0b", linewidths=1.5, zorder=6, label="Солнце (текущее)")
    ax.text(sx, sy + 0.07, "Солнце", color="#fde047", fontsize=8, fontweight="bold", ha="center")

    bright_stars = [
        (101.29, -16.72, "Сириус"), (95.99, -52.70, "Канопус"), (219.90, -60.83, "α Центавра"),
        (213.92, 19.18, "Арктур"), (279.23, 38.78, "Вега"), (79.17, 46.00, "Капелла"),
        (78.63, -8.20, "Ригель"), (114.83, 5.23, "Процион"), (24.43, -57.24, "Ахернар"),
        (88.79, 7.41, "Бетельгейзе"), (297.70, 8.87, "Альтаир"), (68.98, 16.51, "Альдебаран"),
        (201.30, -11.16, "Спика"), (247.35, -26.43, "Антарес"), (116.33, 28.03, "Поллукс"),
        (344.41, -29.62, "Фомальгаут"), (310.36, 45.28, "Денеб"), (152.09, 11.97, "Регул"),
        (47.04, 40.96, "Алголь"), (31.79, 23.46, "Хамаль"), (37.95, 89.26, "Полярная"),
        (165.93, 61.75, "Дубхе"), (206.89, 49.31, "Бенетнаш"), (141.90, -8.66, "Альфард")
    ]
    bx, by = zip(*[to_rad(r, d) for r, d, _ in bright_stars])
    ax.scatter(bx, by, s=42, marker="o", color="#fef08a", alpha=0.85, edgecolors="#ca8a04", linewidths=0.5, zorder=4, label="Яркие звёзды-ориентиры")
    for r, d, nm in bright_stars:
        px, py = to_rad(r, d)
        ax.text(px, py - 0.045, nm, color="#fef9c3", fontsize=6.5, alpha=0.85, ha="center", va="top", zorder=4)

    msk = EarthLocation(lat=55.7558*u.deg, lon=37.6173*u.deg, height=150*u.m)
    zenith = SkyCoord(alt=90*u.deg, az=0*u.deg, obstime=now_t, location=msk, frame=AltAz).icrs
    zx, zy = to_rad(zenith.ra.deg, zenith.dec.deg)
    ax.scatter([zx], [zy], s=170, marker="P", color="#38bdf8", edgecolors="white", linewidths=1.0, zorder=7, label="Мы здесь: Зенит (Москва)")
    ax.text(zx, zy + 0.07, "Над головой (Москва)", color="#7dd3fc", fontsize=8, fontweight="bold", ha="center")

    if regs:
        rx, ry = zip(*[to_rad(r, d) for r, d, _ in regs])
        ax.scatter(rx, ry, s=160, color="#38bdf8", alpha=0.40, edgecolors="#0284c7", zorder=5, label=f"Области TESS ({len(regs)})")
    if cands:
        cx, cy = zip(*[to_rad(r, d) for r, d, _ in cands])
        ax.scatter(cx, cy, s=150, marker="*", color="#4ade80", edgecolors="white", linewidths=0.8, zorder=8, label=f"Кандидаты ({len(cands)})")
        for r, d, lbl in cands[-15:]:
            ax.text(*to_rad(r, d), " " + lbl, color="#86efac", fontsize=7.5, fontweight="bold", zorder=9)

    plt.title("Карта неба TESS: Главные звёзды, Солнце, Зенит (Москва) и области поиска", color="white", pad=15, fontsize=11.5)
    plt.legend(loc="lower right", facecolor="#1f2937", edgecolor="#374151", labelcolor="white", fontsize=7.5)
    plt.tight_layout()
    plt.savefig("sky_map.png", dpi=140, facecolor=fig.get_facecolor())
    plt.close()

def fetch_random_tess_targets(checked_set, count=20):
    if "--sector" in sys.argv:
        s=int(sys.argv[sys.argv.index("--sector")+1])
        print(f"\\n[SECTOR {s}] Запрос кривых блеска TESS в секторе {s}...")
        obs=Observations.query_criteria(obs_collection="TESS",dataproduct_type="timeseries",provenance_name="SPOC",sequence_number=s)
        all_tics=set(str(row["target_name"]) for row in obs if str(row["target_name"]).isdigit())
        new_tics=list(all_tics-checked_set);random.shuffle(new_tics)
        print(f"    * Всего в секторе: {len(all_tics)} | Новых: {len(new_tics)}");import datetime;open("sectors_log.txt","a",encoding="utf-8").write(f"{str(datetime.datetime.now())[:16]} {chr(124)} Сектор TESS {s} {chr(124)} Всего в секторе: {len(all_tics)} {chr(124)} Осталось непроверенных: {len(new_tics)}\n");return new_tics[:count]
    def _old():
        pass
    ra = random.uniform(0, 360)
    dec = random.uniform(-80, 80)
    print(f"{Y}\nЗапрос кривых блеска TESS в области неба RA={ra:.2f}°, Dec={dec:.2f}° (радиус 2.5°)...{X}")
    try:
        obs = Observations.query_criteria(
            coordinates=f"{ra} {dec}", radius="2.5 deg",
            obs_collection="TESS", dataproduct_type="timeseries", provenance_name="SPOC"
        )
        if len(obs) == 0:
            print(f"{D}  Нет данных SPOC в этой точке, берём другую область...{X}")
            return []
        all_tics = set(str(row["target_name"]) for row in obs if str(row["target_name"]).isdigit())
        new_tics = list(all_tics - checked_set)
        random.shuffle(new_tics)
        print(f"  Всего в области: {len(all_tics)} | Новых: {len(new_tics)}. Берём {min(count, len(new_tics))} шт.")
        update_sky_map(ra, dec, is_candidate=False)
        return new_tics[:count]
    except Exception as e:
        print(f"{R}  Ошибка запроса к архиву MAST: {e}{X}")
        return []


def analyze_planet_physics(target_name, lc):
    import deep_check, datetime
    print(f"\n    [+] Запуск астрофизического анализатора для { target_name }...")
    flux = normalize_window(normalize_window(np.asarray(lc.flux.value, dtype=float)))
    bls = lc.to_periodogram(method="bls", period=np.linspace(0.5, 15, 1500))
    period = float(bls.period_at_max_power.value)
    t0 = float(bls.transit_time_at_max_power.value)
    dur = float(bls.duration_at_max_power.value)
    depth = float(bls.depth_at_max_power.value)
    in_tr = normalize_window(in_tr)[0:0] if False else lc.fold(period=period, epoch_time=t0).time.value
    mask = np.abs(in_tr) < (dur * 0.6)
    out_mask = ~mask
    cx = getattr(lc, "mom_centr1", getattr(lc, "pos_corr1", None))
    cy = getattr(lc, "mom_centr2", getattr(lc, "pos_corr2", None))
    dr = 0.0
    if cx is not None and cy is not None:
        xv = np.asarray(cx.value, dtype=float); yv = np.asarray(cy.value, dtype=float)
        val = np.isfinite(xv) & np.isfinite(yv)
        if (mask & val).sum() > 5:
            dr = float(np.hypot(np.nanmedian(xv[mask & val]) - np.nanmedian(xv[out_mask & val]), np.nanmedian(yv[mask & val]) - np.nanmedian(yv[out_mask & val])))
    tag = "[ОТСЕЧКА] Засветка от соседней звезды!"  if dr > 0.15 else "[OK] Сигнал строго на координатах цели"
    print(f"    * Период: {period:.4f} сут. | Глубина: {depth*100:.2f}% | Центроид (свиг): {dr:.3f} пикс. ({tag})")

    if dr<=0.15:
        ra=float(lc.meta.get("RA_OBJ",0.0));dec=float(lc.meta.get("DEC_OBJ",0.0));d_s=str(datetime.datetime.now())[:16]
        open("otchet_kandidaty.txt","a",encoding="utf-8").write(f"\nКАНДИДАТ: {target_name} {p} TESS Multi-Sector\n- Дата: {d_s}\n- Период: {period:.4f} сут.\n- Глубина: {depth*100:.2f}%\n- Центроид (сдвиг): {dr:.3f} пикс.\n- RA (Прямое восхождение): {ra:.5f}\n- Dec (Склонение): {dec:.5f}\n")
        print("    [+] Карточка с координатами записана в otchet_kandidaty.txt!")

if __name__=="__main__":
 import sys,tkinter as tk,subprocess
 if "--tic" in sys.argv:
  m=TransitNet(128).to(device);m.load_state_dict(torch.load("transit_model_v2.pth",map_location=device));m.eval()
  t="TIC "+sys.argv[sys.argv.index("--tic")+1].upper().replace("TIC","").strip()
  sr=lk.search_lightcurve(t,mission="TESS")
  if len(sr)==0: sys.exit(0)
  lcs=sr[:10].download_all();lc=lcs.stitch().remove_nans() if len(lcs)>1 else lcs[0].remove_nans().normalize()
  arr=np.asarray(lc.flux.value,dtype=np.float32);n=(len(arr)//128)*128;sl=torch.tensor(np.array([normalize_window(w) for w in arr[:n].reshape(-1,128)])).unsqueeze(1)
  if int((m(sl.to(device)).detach().cpu().numpy()>0.8).sum())>0: analyze_planet_physics(t,lc)
 else:
  r=tk.Tk();r.withdraw();w=tk.Toplevel(r);w.title("TESS Sector");w.geometry("300x110");w.attributes("-topmost",True)
  tk.Label(w,text="Enter TESS Sector (e.g. 85):").pack(pady=5);e=tk.Entry(w,width=20);e.pack();e.focus_set()
  v=tk.StringVar();tk.Button(w,text="Start",width=12,command=lambda:[v.set(e.get()),w.destroy(),r.destroy()]).pack(pady=6);r.mainloop()
  s=v.get().strip()
  if s.isdigit(): subprocess.run([sys.executable,"-u","tic_blind_search.py","--sector",s])
