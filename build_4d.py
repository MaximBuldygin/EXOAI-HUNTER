import os
import re
import json
import numpy as np
from astroquery.mast import Catalogs

BRIGHT_3D = [
    ("Сириус", 101.29, -16.72, 8.6, "#93c5fd", 6),
    ("Процион", 114.83, 5.23, 11.5, "#fef08a", 5),
    ("Альтаир", 297.70, 8.87, 16.7, "#e0f2fe", 5),
    ("Вега", 279.23, 38.78, 25.0, "#bae6fd", 6),
    ("Арктур", 213.92, 19.18, 36.7, "#fdba74", 7),
    ("Капелла", 79.17, 46.00, 42.9, "#fde047", 6),
    ("Альдебаран", 68.98, 16.51, 65.3, "#fb923c", 7),
    ("Регул", 152.09, 11.97, 79.3, "#93c5fd", 5),
    ("Алголь", 47.04, 40.96, 90.0, "#c4b5fd", 5),
    ("Дубхе", 165.93, 61.75, 123.0, "#fdba74", 6),
    ("Мерак", 165.46, 56.38, 79.7, "#e0f2fe", 5),
    ("Фекда", 178.46, 53.69, 83.2, "#e0f2fe", 5),
    ("Мегрец", 183.86, 57.03, 80.5, "#e0f2fe", 5),
    ("Алиот", 193.51, 55.96, 82.6, "#bae6fd", 6),
    ("Мицар", 200.98, 54.93, 82.9, "#bae6fd", 5),
    ("Бенетнаш", 206.89, 49.31, 103.9, "#93c5fd", 6),
    ("Спика", 201.30, -11.16, 250.0, "#60a5fa", 6),
    ("Полярная", 37.95, 89.26, 433.0, "#fef08a", 6),
    ("Бетельгейзе", 88.79, 7.41, 548.0, "#f87171", 9),
    ("Антарес", 247.35, -26.43, 550.0, "#ef4444", 9),
    ("Ригель", 78.63, -8.20, 860.0, "#38bdf8", 8),
    ("Денеб", 310.36, 45.28, 1411.0, "#e0f2fe", 9)
]

NEBULAE_3D = [
    ("Туманность Ориона (M42)", 83.82, -5.39, 1344.0, "rgba(232, 121, 249, 0.32)", 65),
    ("Плеяды (M45)", 56.75, 24.12, 444.0, "rgba(56, 189, 248, 0.34)", 45),
    ("Туманность Кольцо (M57)", 283.40, 33.03, 2300.0, "rgba(129, 140, 248, 0.30)", 58),
    ("Туманность Лагуна (M8)", 270.90, -24.38, 4100.0, "rgba(244, 114, 182, 0.28)", 75),
    ("Крабовидная туманность (M1)", 83.63, 22.01, 6500.0, "rgba(168, 85, 247, 0.30)", 70)
]


def to_xyz(ra_deg, dec_deg, dist_ly):
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    x = dist_ly * np.cos(dec) * np.cos(ra)
    y = dist_ly * np.cos(dec) * np.sin(ra)
    z = dist_ly * np.sin(dec)
    return round(float(x), 2), round(float(y), 2), round(float(z), 2)


def build_4d_map():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    report_path = os.path.join(base_dir, "otchet_kandidaty.txt")
    cache_path = os.path.join(base_dir, "tic_coords_cache.json")
    out_html_path = os.path.join(base_dir, "sky_4d.html")

    coords_cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as cf:
                coords_cache = json.load(cf)
        except Exception:
            coords_cache = {}

    stars_data = []
    for name, ra, dec, dist, col, sz in BRIGHT_3D:
        x, y, z = to_xyz(ra, dec, dist)
        stars_data.append({"name": name, "x": x, "y": y, "z": z, "dist": dist, "color": col, "size": sz, "type": "star", "period": 0})
    for name, ra, dec, dist, col, sz in NEBULAE_3D:
        x, y, z = to_xyz(ra, dec, dist)
        stars_data.append({"name": name, "x": x, "y": y, "z": z, "dist": dist, "color": col, "size": sz, "type": "nebula", "period": 0})

    cache_updated = False
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8", errors="ignore") as rf:
            txt = rf.read()

        seen_tics = set()
        for b in txt.split("КАНДИДАТ: TIC ")[1:]:
            tid = b.split("|")[0].strip()
            if not tid.isdigit() or tid in seen_tics:
                continue
            seen_tics.add(tid)

            m_per = re.search(r"Период.*?:\s*([0-9.]+)", b)
            period = float(m_per.group(1)) if m_per else 3.0

            m_rad = re.search(r"Расчётный радиус планеты:\s*([^
]+)", b)
            rad_info = m_rad.group(1).strip() if m_rad else "н/д"

            m_dep = re.search(r"Глубина провала.*?:\s*([^
]+)", b)
            dep_info = m_dep.group(1).strip() if m_dep else "н/д"

            ra, dec, dist = None, None, 350.0
            if tid in coords_cache:
                ra = coords_cache[tid].get("ra")
                dec = coords_cache[tid].get("dec")
                dist = coords_cache[tid].get("dist", 350.0)
            else:
                try:
                    cat = Catalogs.query_criteria(catalog="TIC", ID=int(tid))
                    if len(cat) > 0:
                        ra, dec = float(cat[0]["ra"]), float(cat[0]["dec"])
                        d_pc = cat[0]["d"]
                        if d_pc is not None and not np.isnan(float(d_pc)) and float(d_pc) > 0:
                            dist = round(float(d_pc) * 3.26156, 1)
                        coords_cache[tid] = {"ra": ra, "dec": dec, "dist": dist}
                        cache_updated = True
                except Exception:
                    pass

            if ra is not None and dec is not None:
                x, y, z = to_xyz(ra, dec, dist)
                stars_data.append({
                    "name": f"TIC {tid}",
                    "tid": tid,
                    "x": x,
                    "y": y,
                    "z": z,
                    "dist": dist,
                    "color": "#4ade80",
                    "size": 9,
                    "type": "candidate",
                    "period": period,
                    "radius": rad_info,
                    "depth": dep_info
                })

    if cache_updated:
        try:
            with open(cache_path, "w", encoding="utf-8") as cf:
                json.dump(coords_cache, cf, ensure_ascii=False, indent=2)
        except Exception:
            pass

    data_json = json.dumps(stars_data, ensure_ascii=False)
    html_template = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>4D Карта Космоса — PlanetHunter</title>
<style>
body { margin:0; background:#09061a; color:#f1f5f9; font-family:Segoe UI,sans-serif; overflow:hidden; }
#ui { position:absolute; top:15px; left:15px; background:rgba(15,12,41,0.84); border:1px solid rgba(139,92,246,0.45); padding:14px 18px; border-radius:12px; max-width:355px; pointer-events:auto; backdrop-filter:blur(8px); z-index:10; }
h2 { margin:0 0 8px 0; color:#c084fc; font-size:17px; }
p { margin:4px 0; font-size:13px; color:#e2e8f0; }
#candRow { margin-top:8px; display:flex; gap:6px; align-items:center; }
#candSelect { flex:1; background:#1e1b4b; color:#f8fafc; border:1px solid rgba(139,92,246,0.5); padding:5px 8px; border-radius:6px; font-size:12px; }
#infoCard { display:none; margin-top:10px; padding:10px; background:rgba(30,27,75,0.9); border:1px solid rgba(74,222,128,0.45); border-radius:8px; font-size:12px; line-height:1.45; }
#infoCard a { color:#38bdf8; text-decoration:none; font-weight:bold; }
#controls { position:absolute; bottom:16px; left:50%; transform:translateX(-50%); background:rgba(15,12,41,0.88); border:1px solid rgba(139,92,246,0.45); padding:8px 16px; border-radius:30px; display:flex; gap:10px; align-items:center; backdrop-filter:blur(8px); white-space:nowrap; font-size:12px; z-index:10; }
input[type=range] { width:140px; accent-color:#c084fc; }
#fsBtn { position:absolute; top:12px; right:12px; background:rgba(37,99,235,0.88); color:#fff; border:1px solid rgba(147,197,253,0.5); padding:6px 12px; border-radius:8px; cursor:pointer; font-size:12px; font-weight:bold; z-index:10; backdrop-filter:blur(6px); }
#fsBtn:hover { background:#1d4ed8; }
body.embed #ui { top:8px; left:8px; padding:6px 10px; max-width:none; background:rgba(15,12,41,0.72); }
body.embed #ui h2, body.embed #ui p, body.embed #candRow, body.embed #infoCard { display:none; }
body.embed #ui div.btn-row { margin-top:0 !important; }
body.embed #ui button { padding:4px 8px !important; font-size:11px !important; }
body.embed #controls { bottom:8px; padding:5px 12px; gap:8px; font-size:11px; }
body.embed input[type=range] { width:95px; }
body.embed #fsBtn { top:8px; right:8px; padding:4px 8px; font-size:11px; }
</style></head><body>
<button id="fsBtn" onclick="toggleFull()">⛶ На весь экран</button>
<div id="ui">
  <h2>4D Карта Космоса (Глубокий космос)</h2>
  <p>• <b>Вращение 3D:</b> зажмите левую кнопку мыши</p>
  <p>• <b>Масштаб:</b> колёсико мыши (вплотную до орбиты Земли)</p>
  <p>• <span style="color:#fde047">● Солнце</span> и <span style="color:#38bdf8">● Земля</span> в центре (0,0,0)</p>
  <p>• <span style="color:#4ade80">★ Зелёные системы</span> — ваши кандидаты с орбитами</p>
  <div id="candRow">
    <select id="candSelect" onchange="selectCandidate(this.value)">
      <option value="">-- Выбрать кандидата --</option>
    </select>
  </div>
  <div id="infoCard"></div>
  <div class="btn-row" style="margin-top:10px;display:flex;gap:6px">
    <button onclick="focusTargetObj()" style="background:#16a34a;color:white;border:none;padding:6px 10px;border-radius:6px;cursor:pointer;font-weight:bold">К планете</button>
    <button onclick="focusEarthClose()" style="background:#2563eb;color:white;border:none;padding:6px 10px;border-radius:6px;cursor:pointer;font-weight:bold">К Земле</button>
    <button onclick="resetView()" style="background:#334155;color:white;border:none;padding:6px 10px;border-radius:6px;cursor:pointer">Космос</button>
  </div>
</div>
<div id="controls">
  <span>4D:</span>
  <input id="speed" type="range" min="0" max="5" step="0.1" value="1.5">
  <span id="tlabel">+0 сут.</span>
</div>
<canvas id="c"></canvas>
<script>
if (window.self !== window.top) document.body.classList.add('embed');
const data = __DATA_JSON__;
const urlP = new URLSearchParams(window.location.search);
let activeTargetName = urlP.get('focus') || '';
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let W, H;
function resize() { W = canvas.width = window.innerWidth; H = canvas.height = window.innerHeight; }
window.onresize = resize; resize();

const candSel = document.getElementById('candSelect');
const infoCard = document.getElementById('infoCard');
data.filter(s => s.type === 'candidate').forEach(c => {
  const opt = document.createElement('option');
  opt.value = c.name;
  opt.textContent = c.name + ' (' + c.dist + ' св.л.)';
  candSel.appendChild(opt);
});

function showCandidateInfo(obj) {
  if (!obj || obj.type !== 'candidate') {
    infoCard.style.display = 'none';
    return;
  }
  const exoUrl = 'https://exofop.ipac.caltech.edu/tess/target.php?id=' + (obj.tid || '');
  infoCard.innerHTML =
    '<b style="color:#4ade80;font-size:13px">' + obj.name + '</b><br>' +
    'Расстояние: <b>' + obj.dist + ' св. лет</b><br>' +
    'Период: <b>' + obj.period + ' сут.</b><br>' +
    'Глубина: <b>' + (obj.depth || 'н/д') + '</b><br>' +
    'Радиус: <b>' + (obj.radius || 'н/д') + '</b><br>' +
    '<a href="' + exoUrl + '" target="_blank">Открыть на ExoFOP-TESS ↗</a>';
  infoCard.style.display = 'block';
}

function selectCandidate(name) {
  if (!name) return;
  activeTargetName = name;
  candSel.value = name;
  focusTargetObj();
}

function toggleFull() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {
      window.open(window.location.href, '_blank');
    });
  } else {
    document.exitFullscreen();
  }
}

document.addEventListener('fullscreenchange', () => {
  const btn = document.getElementById('fsBtn');
  if (document.fullscreenElement) {
    document.body.classList.remove('embed');
    btn.innerText = '✕ Свернуть';
  } else {
    if (window.self !== window.top) document.body.classList.add('embed');
    btn.innerText = '⛶ На весь экран';
  }
});

const dustClouds = [];
for (let i = 0; i < 45; i++) {
  let t = (i / 45) * Math.PI * 2;
  let r = 350 + (i % 5) * 480;
  dustClouds.push({
    x: r * Math.cos(t),
    y: (Math.sin(t * 2) * 160),
    z: r * Math.sin(t),
    rad: 220 + (i % 4) * 90,
    col: i % 2 === 0 ? 'rgba(139, 92, 246, 0.085)' : 'rgba(56, 189, 248, 0.075)'
  });
}

const bgStars = [];
const palette = ['rgba(255,255,255,0.75)', 'rgba(186,230,253,0.7)', 'rgba(216,180,254,0.65)', 'rgba(254,240,138,0.6)', 'rgba(147,197,253,0.55)'];
for (let i = 0; i < 3200; i++) {
  let isBand = i < 2400;
  let ang = Math.random() * Math.PI * 2;
  let rad = isBand ? (60 + Math.pow(Math.random(), 0.65) * 3400) : (300 + Math.random() * 4800);
  let spreadY = isBand ? (Math.random() - 0.5) * 260 : (Math.random() - 0.5) * 4000;
  bgStars.push({
    x: rad * Math.cos(ang),
    y: spreadY,
    z: rad * Math.sin(ang),
    sz: Math.random() * 1.9 + 0.5,
    col: palette[i % palette.length]
  });
}

const asterisms = [
  ["Дубхе", "Мерак"], ["Мерак", "Фекда"], ["Фекда", "Мегрец"], ["Мегрец", "Дубхе"],
  ["Мегрец", "Алиот"], ["Алиот", "Мицар"], ["Мицар", "Бенетнаш"],
  ["Вега", "Денеб"], ["Денеб", "Альтаир"], ["Альтаир", "Вега"],
  ["Бетельгейзе", "Ригель"], ["Бетельгейзе", "Альдебаран"], ["Сириус", "Процион"]
];

let followEarth = false;
let camX = 0, camY = 0, camZ = 0;
let rotX = 0.45, rotY = -0.58, zoom = 0.95;

function getFocusObj() {
  if (activeTargetName) {
    const found = data.find(s => s.name === activeTargetName);
    if (found) return found;
  }
  return data.find(s => s.type === 'candidate') || null;
}

function focusTargetObj() {
  const target = getFocusObj();
  if (!target) return;
  activeTargetName = target.name;
  candSel.value = target.name;
  followEarth = false;
  camX = target.x; camY = target.y; camZ = target.z;
  rotX = 0.45; rotY = -0.58; zoom = 18.0;
  showCandidateInfo(target);
}

function focusEarthClose() {
  followEarth = true;
  rotX = 0.48;
  rotY = -0.45;
  zoom = 240.0;
}

function resetView() {
  followEarth = false;
  camX = 0; camY = 0; camZ = 0;
  zoom = 0.95; rotX = 0.48; rotY = -0.58;
}

if (activeTargetName) {
  focusTargetObj();
}

let dragging = false, lx = 0, ly = 0, simDays = 0;
canvas.onmousedown = e => { dragging = true; lx = e.clientX; ly = e.clientY; };
window.onmouseup = () => dragging = false;
window.onmousemove = e => {
  if (!dragging) return;
  rotY += (e.clientX - lx) * 0.007;
  rotX += (e.clientY - ly) * 0.007;
  lx = e.clientX; ly = e.clientY;
};
canvas.onwheel = e => {
  e.preventDefault();
  zoom *= (e.deltaY > 0 ? 0.88 : 1.15);
  zoom = Math.max(0.12, Math.min(2500.0, zoom));
};

function proj(x, y, z) {
  x -= camX; y -= camY; z -= camZ;
  let cy = Math.cos(rotY), sy = Math.sin(rotY);
  let x1 = x * cy - z * sy, z1 = x * sy + z * cy;
  let cx = Math.cos(rotX), sx = Math.sin(rotX);
  let y2 = y * cx - z1 * sx, z2 = y * sx + z1 * cx;
  let fov = 720 * zoom;
  let zOffset = Math.max(0.5, 520 / zoom);
  if (z2 + zOffset <= 0.1) return { px: 0, py: 0, sc: -1, z: z2 };
  let scale = fov / (fov + z2 + zOffset);
  return { px: W/2 + x1 * scale, py: H/2 + y2 * scale, sc: scale, z: z2 };
}

function draw() {
  let bgGrad = ctx.createRadialGradient(W*0.5, H*0.45, 50, W*0.5, H*0.5, Math.max(W, H)*0.8);
  bgGrad.addColorStop(0, '#1e1b4b');
  bgGrad.addColorStop(0.55, '#0f0c29');
  bgGrad.addColorStop(1, '#050412');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, W, H);

  let spd = parseFloat(document.getElementById('speed').value);
  simDays += spd * 0.08;
  document.getElementById('tlabel').innerText = '+' + Math.floor(simDays) + ' сут.';

  let earthOrbitR = 8.0;
  let curEAng = (simDays / 365.25) * Math.PI * 2;
  let curEx = earthOrbitR * Math.cos(curEAng), curEz = earthOrbitR * Math.sin(curEAng);
  if (followEarth) {
    camX = curEx; camY = 0; camZ = curEz;
  }

  dustClouds.forEach(dc => {
    let p = proj(dc.x, dc.y, dc.z);
    if (p.sc <= 0) return;
    let r = Math.max(30, dc.rad * p.sc);
    let g = ctx.createRadialGradient(p.px, p.py, 5, p.px, p.py, r);
    g.addColorStop(0, dc.col);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.beginPath(); ctx.arc(p.px, p.py, r, 0, Math.PI*2); ctx.fill();
  });

  bgStars.forEach(bs => {
    let p = proj(bs.x, bs.y, bs.z);
    if (p.sc <= 0 || p.px < 0 || p.px > W || p.py < 0 || p.py > H) return;
    ctx.fillStyle = bs.col;
    let sz = Math.max(1.1, bs.sz * p.sc);
    ctx.beginPath(); ctx.arc(p.px, p.py, sz*0.6, 0, Math.PI*2); ctx.fill();
  });

  [100, 300, 600, 1200].forEach(r => {
    ctx.beginPath();
    for (let a = 0; a <= 64; a++) {
      let ang = (a / 64) * Math.PI * 2;
      let p = proj(r * Math.cos(ang), 0, r * Math.sin(ang));
      if (a === 0) ctx.moveTo(p.px, p.py); else ctx.lineTo(p.px, p.py);
    }
    ctx.strokeStyle = 'rgba(167, 139, 250, 0.18)';
    ctx.stroke();
  });

  const byName = {};
  data.forEach(s => byName[s.name] = s);
  ctx.strokeStyle = 'rgba(196, 181, 253, 0.28)';
  ctx.lineWidth = 1;
  asterisms.forEach(pair => {
    let a = byName[pair[0]], b = byName[pair[1]];
    if (a && b) {
      let pa = proj(a.x, a.y, a.z), pb = proj(b.x, b.y, b.z);
      if (pa.sc > 0 && pb.sc > 0) {
        ctx.beginPath(); ctx.moveTo(pa.px, pa.py); ctx.lineTo(pb.px, pb.py); ctx.stroke();
      }
    }
  });

  ctx.beginPath();
  for (let a = 0; a <= 64; a++) {
    let ang = (a / 64) * Math.PI * 2;
    let p = proj(earthOrbitR * Math.cos(ang), 0, earthOrbitR * Math.sin(ang));
    if (p.sc > 0) {
      if (a === 0) ctx.moveTo(p.px, p.py); else ctx.lineTo(p.px, p.py);
    }
  }
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.48)';
  ctx.setLineDash([3, 3]);
  ctx.stroke();
  ctx.setLineDash([]);

  let sunP = proj(0, 0, 0);
  if (sunP.sc > 0) {
    let sunGlowR = Math.min(85, Math.max(10, 26 * sunP.sc));
    let sunCoreR = Math.min(28, Math.max(4.5, 5.5 * sunP.sc));
    let gradSun = ctx.createRadialGradient(sunP.px, sunP.py, 1, sunP.px, sunP.py, sunGlowR);
    gradSun.addColorStop(0, 'rgba(253, 224, 71, 0.95)');
    gradSun.addColorStop(1, 'rgba(253, 224, 71, 0)');
    ctx.fillStyle = gradSun; ctx.beginPath(); ctx.arc(sunP.px, sunP.py, sunGlowR, 0, Math.PI*2); ctx.fill();
    ctx.beginPath(); ctx.arc(sunP.px, sunP.py, sunCoreR, 0, Math.PI*2); ctx.fillStyle = '#fef08a'; ctx.fill();
    ctx.fillStyle = '#fef08a'; ctx.font = 'bold 12px Segoe UI';
    ctx.fillText('Солнце (0 св. лет)', sunP.px + sunCoreR + 6, sunP.py + 4);
  }

  let earthP = proj(curEx, 0, curEz);
  if (earthP.sc > 0) {
    let eCoreR = Math.min(22, Math.max(4.5, 4.2 * earthP.sc));
    let eGlow = ctx.createRadialGradient(earthP.px, earthP.py, 1, earthP.px, earthP.py, eCoreR * 3);
    eGlow.addColorStop(0, 'rgba(56, 189, 248, 0.85)');
    eGlow.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = eGlow; ctx.beginPath(); ctx.arc(earthP.px, earthP.py, eCoreR * 3, 0, Math.PI*2); ctx.fill();

    ctx.beginPath(); ctx.arc(earthP.px, earthP.py, eCoreR, 0, Math.PI*2);
    ctx.fillStyle = '#38bdf8'; ctx.fill();
    ctx.strokeStyle = '#e0f2fe'; ctx.lineWidth = 1.5; ctx.stroke();

    if (zoom > 35) {
      let moonAng = (simDays / 27.32) * Math.PI * 2;
      let moonR = 1.3;
      let mp = proj(curEx + moonR * Math.cos(moonAng), 0.15 * Math.sin(moonAng), curEz + moonR * Math.sin(moonAng));
      if (mp.sc > 0) {
        ctx.beginPath(); ctx.arc(mp.px, mp.py, Math.min(8, Math.max(2.5, 1.4 * mp.sc)), 0, Math.PI*2);
        ctx.fillStyle = '#cbd5e1'; ctx.fill();
        ctx.fillStyle = '#94a3b8'; ctx.font = '10px Segoe UI';
        ctx.fillText('Луна', mp.px + 7, mp.py + 3);
      }
    }

    ctx.fillStyle = '#7dd3fc'; ctx.font = 'bold 12px Segoe UI';
    ctx.fillText('Земля (1 а.е.)', earthP.px + eCoreR + 7, earthP.py + 4);
  }

  data.forEach(s => {
    let p = proj(s.x, s.y, s.z);
    if (p.sc <= 0) return;
    if (s.type === 'nebula') {
      let rad = Math.max(18, s.size * p.sc);
      let g = ctx.createRadialGradient(p.px, p.py, 2, p.px, p.py, rad);
      g.addColorStop(0, s.color);
      g.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(p.px, p.py, rad, 0, Math.PI*2); ctx.fill();
      ctx.fillStyle = 'rgba(240, 171, 252, 0.85)'; ctx.font = '10.5px Segoe UI';
      ctx.fillText(s.name, p.px + rad*0.35, p.py);
      return;
    }
    let isFoc = (activeTargetName && s.name === activeTargetName);
    if (s.type === 'candidate') {
      if (sunP.sc > 0) {
        ctx.beginPath(); ctx.moveTo(sunP.px, sunP.py); ctx.lineTo(p.px, p.py);
        ctx.strokeStyle = isFoc ? 'rgba(253, 224, 71, 0.65)' : 'rgba(74, 222, 128, 0.42)';
        ctx.setLineDash([4, 4]); ctx.stroke(); ctx.setLineDash([]);
      }
      let orbR = 12;
      ctx.beginPath();
      for (let a = 0; a <= 48; a++) {
        let oa = (a / 48) * Math.PI * 2;
        let op = proj(s.x + orbR * Math.cos(oa), s.y, s.z + orbR * Math.sin(oa));
        if (a === 0) ctx.moveTo(op.px, op.py); else ctx.lineTo(op.px, op.py);
      }
      ctx.strokeStyle = 'rgba(251, 146, 60, 0.45)';
      ctx.stroke();

      let pAng = (simDays / (s.period || 3)) * Math.PI * 2;
      let plP = proj(s.x + orbR * Math.cos(pAng), s.y, s.z + orbR * Math.sin(pAng));
      ctx.beginPath(); ctx.arc(plP.px, plP.py, Math.min(18, Math.max(3.5, 2.2 * plP.sc)), 0, Math.PI*2); ctx.fillStyle = '#fb923c'; ctx.fill();
    }
    let starR = Math.min(26, isFoc ? 11 : Math.max(2.8, s.size * p.sc));
    let halo = ctx.createRadialGradient(p.px, p.py, 1, p.px, p.py, starR * 2.6);
    halo.addColorStop(0, s.color); halo.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(p.px, p.py, starR * 2.6, 0, Math.PI*2); ctx.fill();

    ctx.beginPath(); ctx.arc(p.px, p.py, starR, 0, Math.PI*2);
    ctx.fillStyle = isFoc ? '#fde047' : s.color; ctx.fill();
    ctx.fillStyle = isFoc ? '#fde047' : (s.type === 'candidate' ? '#86efac' : '#e2e8f0');
    ctx.font = (s.type === 'candidate' ? 'bold 12px' : '11px') + ' Segoe UI';
    ctx.fillText(s.name + ' (' + s.dist + ' св.л.)', p.px + starR + 5, p.py + 4);
  });
  requestAnimationFrame(draw);
}
draw();
</script></body></html>"""
    html_out = html_template.replace("__DATA_JSON__", data_json)
    with open(out_html_path, "w", encoding="utf-8") as wf:
        wf.write(html_out)
    print("FIOLETOVO_SINIY_KOSMOS_GOTOV!", flush=True)


if __name__ == "__main__":
    build_4d_map()
