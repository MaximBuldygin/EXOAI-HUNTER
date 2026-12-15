import os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from astropy.coordinates import SkyCoord, get_constellation
import astropy.units as u
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad

SUPER_STARS = [
    (101.287, -16.716, "Сириус", "Главная посл."), (95.988, -52.696, "Канопус", "Сверхгигант"),
    (219.902, -60.834, "Альфа Центавра", "Ближайшая"), (213.915, 19.182, "Арктур", "Красный гигант"),
    (279.235, 38.784, "Вега", "Белый гигант"), (79.172, 45.998, "Капелла", "Гигант"),
    (78.634, -8.202, "Ригель", "Голубой сверхгигант"), (114.825, 5.225, "Процион", "Субгигант"),
    (24.429, -57.237, "Ахернар", "Голубой гигант"), (88.793, 7.407, "Бетельгейзе", "Красный сверхгигант"),
    (210.956, -60.373, "Хадар", "Голубой гигант"), (297.696, 8.868, "Альтаир", "Белая звезда"),
    (68.980, 16.509, "Альдебаран", "Оранжевый гигант"), (201.298, -11.161, "Спика", "Голубой гигант"),
    (247.352, -26.432, "Антарес", "Красный сверхгигант"), (116.329, 28.026, "Поллукс", "Оранжевый гигант"),
    (344.413, -29.622, "Фомальгаут", "Белая звезда"), (310.358, 45.280, "Денеб", "Белый сверхгигант"),
    (152.093, 11.967, "Регул", "Голубой субгигант"), (31.793, 23.462, "Хамаль", "Оранжевый гигант"),
    (47.042, 40.956, "Алголь", "Затменная звезда"), (17.433, 35.621, "Мирах", "Красный гигант"),
    (30.975, 42.330, "Аламак", "Оранжевый гигант"), (2.097, 29.091, "Альферац", "Голубой субгигант"),
    (345.944, 28.083, "Шеат", "Красный гигант"), (346.190, 15.205, "Маркаб", "Голубой гигант"),
    (37.955, 89.264, "Полярная звезда", "Жёлтый сверхгигант"), (10.127, 56.537, "Шедар", "Оранжевый гигант"),
    (141.897, -8.659, "Альфард", "Оранжевый гигант"), (292.680, 27.960, "Альбирео", "Двойной гигант")
]

def make_star_sky_patch(tic_id, ra=None, dec=None, out_dir="new_planet_candidates"):
    print(f"  Строим 3-уровневую карту (Небо + Солнце + Млечный Путь) для TIC {tic_id}...", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"sky_TIC_{tic_id}.png")
    dist_ly = None
    try:
        cat = Catalogs.query_criteria(catalog="TIC", ID=int(tic_id))
        if len(cat) > 0:
            if ra is None: ra = float(cat[0]["ra"])
            if dec is None: dec = float(cat[0]["dec"])
            d_pc = cat[0]["d"]
            if d_pc is not None and not np.isnan(float(d_pc)) and float(d_pc) > 0:
                dist_ly = float(d_pc) * 3.26156
    except Exception:
        pass
    if ra is None or dec is None:
        return None

    coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame="icrs")
    const_name = get_constellation(coord)
    gal_coord = coord.galactic
    ecl_coord = coord.barycentrictrueecliptic

    near_super = sorted([(coord.separation(SkyCoord(s_ra*u.deg, s_dec*u.deg)).deg, s_ra, s_dec, s_name, s_type)
                         for s_ra, s_dec, s_name, s_type in SUPER_STARS], key=lambda x: x[0])
    in_field = [x for x in near_super if x[0] <= 11.5][:4]
    closest_3 = near_super[:3]

    bg_ra, bg_dec, bg_sz = [], [], []
    try:
        sb = Simbad()
        sb.TIMEOUT = 10
        sb.add_votable_fields("V")
        res = sb.query_region(coord, radius=8.0*u.deg)
        if res is not None and len(res) > 0:
            for row in res:
                vmag = row["V"]
                v_val = float(vmag) if (vmag is not None and str(vmag) != "--") else 10.0
                if v_val <= 8.5:
                    c_lm = SkyCoord(ra=row["RA"], dec=row["DEC"], unit=(u.hourangle, u.deg))
                    bg_ra.append(c_lm.ra.deg); bg_dec.append(c_lm.dec.deg); bg_sz.append(max(5, (9.5 - v_val) * 9))
    except Exception:
        pass

    fig = plt.figure(figsize=(6.2, 9.6), facecolor="#0b0f19")
    gs = gridspec.GridSpec(3, 1, height_ratios=[2.8, 1.25, 1.85], hspace=0.28)

    # --- ЯРУС 1: ШИРОКАЯ КАРТА СОЗВЕЗДИЙ ---
    ax = fig.add_subplot(gs[0], facecolor="#0f172a")
    span = 11.0
    if bg_ra:
        ax.scatter(bg_ra, bg_dec, s=bg_sz, color="#94a3b8", alpha=0.55, edgecolors="none")

    for d_ra, d_dec in [(-7.5, 7.2), (7.5, 7.2), (-7.5, -7.2), (7.5, -7.2)]:
        c_neb = get_constellation(SkyCoord(ra=((ra + d_ra) % 360.0)*u.deg, dec=max(-89.0, min(89.0, dec + d_dec))*u.deg))
        ax.text(ra + d_ra, dec + d_dec, f"[{c_neb}]", color="#475569", fontsize=8, fontweight="bold", ha="center", va="center", clip_on=True)

    for sep, s_ra, s_dec, s_name, s_type in in_field:
        ax.plot([ra, s_ra], [dec, s_dec], color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.65, zorder=5)
        ax.scatter([s_ra], [s_dec], s=160, marker="D", color="#fbbf24", edgecolors="#fffbeb", linewidths=0.8, zorder=6)
        t_y = s_dec - 1.1 if s_dec > dec + 5.5 else s_dec + 0.75
        ax.text(s_ra, t_y, f"* {s_name}\n({s_type}, {sep:.1f}°)", color="#fde68a", fontsize=7.2, fontweight="bold", ha="center", zorder=7, clip_on=True)

    if not in_field:
        for sep, s_ra, s_dec, s_name, s_type in closest_3:
            dx, dy = s_ra - ra, s_dec - dec
            norm = np.hypot(dx, dy) or 1.0
            ux, uy = dx / norm, dy / norm
            ax.annotate(f"Направление на {s_name}\n({s_type}, {sep:.1f}°)", xy=(ra + ux*8.8, dec + uy*8.8),
                        xytext=(ra + ux*3.8, dec + uy*3.8), color="#fde68a", fontsize=7.2, fontweight="bold", ha="center",
                        arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.4), zorder=7, clip_on=True)

    ax.scatter([ra], [dec], s=290, marker="*", color="#4ade80", edgecolors="white", linewidths=1.1, zorder=8)
    ax.add_patch(plt.Circle((ra, dec), 0.9, color="#ef4444", fill=False, linewidth=1.6, zorder=7))
    ax.annotate(f"Кандидат TIC {tic_id}", xy=(ra, dec), xytext=(ra + 2.4, dec + 2.2), color="#fca5a5", fontweight="bold", fontsize=9,
                arrowprops=dict(facecolor="#ef4444", edgecolor="#ef4444", shrink=0.1, width=1.8, headwidth=7), zorder=9)

    ax.text(ra + span - 0.7, dec + span - 0.9, "Сверху: Север (N)\nСлева: Восток (E)", color="#94a3b8", fontsize=7.2, ha="left", va="top")
    ax.set_xlim(ra + span, ra - span); ax.set_ylim(dec - span, dec + span)
    ax.grid(True, color="#1e293b", linestyle="-", alpha=0.9); ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.set_xlabel("Прямое восхождение RA (град.)", color="#cbd5e1", fontsize=8); ax.set_ylabel("Склонение Dec (град.)", color="#cbd5e1", fontsize=8)
    ax.set_title(f"1. Созвездие: {const_name} | TIC {tic_id} (RA={ra:.2f}°, Dec={dec:.2f}°)", color="white", fontsize=9.5, fontweight="bold", pad=10)

    # --- ЯРУС 2: ДВА ОТДЕЛЬНЫХ ЛУЧА (ОТ СОЛНЦА И ОТ ЗЕМЛИ) ---
    ax2 = fig.add_subplot(gs[1], facecolor="#090d16")
    ax2.set_xlim(0, 10); ax2.set_ylim(0, 4.0); ax2.axis("off")

    sun_x, sun_y = 1.1, 1.8
    ax2.scatter([sun_x], [sun_y], s=550, color="#facc15", alpha=0.22, zorder=2)
    ax2.scatter([sun_x], [sun_y], s=240, color="#fde047", edgecolors="#f59e0b", linewidths=1.5, zorder=3)
    ax2.text(sun_x, 0.78, "Солнце\n(Центр системы)", color="#fde047", fontsize=7.5, fontweight="bold", ha="center")

    orb_r = 0.82
    ax2.add_patch(plt.Circle((sun_x, sun_y), orb_r, color="#38bdf8", fill=False, linestyle=":", alpha=0.65))
    earth_x, earth_y = sun_x + 0.35, sun_y + 0.74
    ax2.scatter([earth_x], [earth_y], s=70, color="#38bdf8", edgecolors="white", linewidths=0.9, zorder=4)
    ax2.text(earth_x + 0.1, 3.18, "Земля (Телескоп TESS)", color="#7dd3fc", fontsize=7.8, fontweight="bold", ha="center")

    target_x, target_y = 8.9, 1.8
    ax2.annotate("", xy=(target_x - 0.35, target_y - 0.05), xytext=(sun_x + 0.25, sy := sun_y - 0.05),
                 arrowprops=dict(arrowstyle="->", color="#facc15", lw=1.7, ls="--"), zorder=3)
    ax2.text(5.1, 1.15, "Луч от Солнца (Гелиоцентрическая ось)", color="#fde047", fontsize=7.4, fontweight="bold", ha="center")

    ax2.annotate("", xy=(target_x - 0.35, target_y + 0.12), xytext=(earth_x + 0.15, earth_y),
                 arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.8, ls="-"), zorder=4)
    ax2.text(5.2, 2.65, "Луч наблюдения с Земли (TESS)", color="#7dd3fc", fontsize=7.4, fontweight="bold", ha="center")

    dist_txt = f"Дистанция: ~{dist_ly:,.0f} св. лет".replace(",", " ") if dist_ly else "Дистанция: уточняется"
    ecl_lat = ecl_coord.lat.deg
    hemi = "к Северу" if ecl_lat >= 0 else "к Югу"
    dir_txt = f"{dist_txt}  |  От орбиты Земли: {abs(ecl_lat):.1f}° {hemi}"
    ax2.text(5.0, 0.20, dir_txt, color="#cbd5e1", fontsize=7.4, fontweight="bold", ha="center")

    ax2.scatter([target_x], [target_y], s=230, marker="*", color="#4ade80", edgecolors="white", zorder=5)
    ax2.add_patch(plt.Circle((target_x, target_y), 0.44, color="#4ade80", fill=False, linestyle="--", alpha=0.5))
    ax2.scatter([target_x + 0.44], [target_y], s=34, color="#f97316", edgecolors="white", linewidths=0.6, zorder=6)
    ax2.text(target_x, 0.78, f"TIC {tic_id}\n+ Кандидат", color="#a7f3d0", fontsize=7.8, fontweight="bold", ha="center")

    # --- ЯРУС 3: ПОЛОЖЕНИЕ В ГАЛАКТИКЕ МЛЕЧНЫЙ ПУТЬ (ВИД СВЕРХУ) ---
    ax3 = fig.add_subplot(gs[2], facecolor="#070a12")
    ax3.set_xlim(-55, 55); ax3.set_ylim(-55, 55)
    ax3.set_aspect("equal")
    ax3.axis("off")

    # Галактический диск и спиральные рукава (схематично, радиус ~50 тыс. св. лет)
    for r_disk, alpha_d in [(50, 0.08), (38, 0.10), (24, 0.12), (10, 0.25)]:
        ax3.add_patch(plt.Circle((0, 0), r_disk, color="#60a5fa", alpha=alpha_d, zorder=1))

    theta_arm = np.linspace(0.3, 3.6 * np.pi, 300)
    for offset_ang in [0, np.pi/2, np.pi, 3*np.pi/2]:
        r_arm = 4.5 * np.exp(0.22 * theta_arm)
        mask = r_arm <= 48
        ax3.plot(r_arm[mask] * np.cos(theta_arm[mask] + offset_ang),
                 r_arm[mask] * np.sin(theta_arm[mask] + offset_ang),
                 color="#93c5fd", linewidth=2.2, alpha=0.16, zorder=2)

    # Центр Галактики (0, 0)
    ax3.scatter([0], [0], s=180, color="#fbbf24", edgecolors="#f59e0b", zorder=4)

    ax3.text(0, -6.5, "Центр Млечного Пути", color="#fde68a", fontsize=7.2, ha="center")
    sun_gx, sun_gy = 0.0, -26.0
    ax3.scatter([sun_gx], [sun_gy], s=110, color="#38bdf8", edgecolors="white", linewidths=1.0, zorder=6)
    ax3.text(sun_gx, sun_gy - 6.8, "МЫ ЗДЕСЬ\n(Солнечная система)", color="#7dd3fc", fontsize=7.5, fontweight="bold", ha="center", zorder=7)

    l_rad = np.deg2rad(gal_coord.l.deg)
    dir_x, dir_y = np.sin(l_rad), np.cos(l_rad)
    ray_len = 36.0
    end_gx, end_gy = sun_gx + dir_x * ray_len, sun_gy + dir_y * ray_len
    ax3.annotate("", xy=(end_gx, end_gy), xytext=(sun_gx, sun_gy),
                 arrowprops=dict(arrowstyle="->", color="#4ade80", lw=2.2, ls="-"), zorder=5)

    vis_dist = max(6.5, min(32.0, (dist_ly / 1000.0) * 6.0)) if dist_ly else 10.0
    ax3.scatter([sun_gx + dir_x * vis_dist], [sun_gy + dir_y * vis_dist], s=140, marker="*", color="#4ade80", edgecolors="white", zorder=7)

    lbl_x = end_gx + (4.0 if dir_x >= 0 else -4.0)
    lbl_y = end_gy + (3.0 if dir_y >= 0 else -4.0)
    ax3.text(lbl_x, lbl_y, f"Луч на TIC {tic_id}\n(l={gal_coord.l.deg:.1f}°, b={gal_coord.b.deg:+.1f}°)",
             color="#86efac", fontsize=7.5, fontweight="bold", ha="left" if dir_x >= 0 else "right", zorder=8)

    ax3.set_title("3. Наше место и направление луча в Галактике Млечный Путь", color="white", fontsize=9.2, fontweight="bold", pad=4)
    plt.savefig(out_path, dpi=135, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.15)
    plt.close()
    print(f"  [OK] 3-уровневая карта готова: {out_path}", flush=True)
    return out_path
