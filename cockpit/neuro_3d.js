(function () {
  function bootNeuro3D() {
    const cv = document.getElementById("brainMainCvs");
    if (!cv) {
      setTimeout(bootNeuro3D, 100);
      return;
    }
    if (cv._exoInitialized) return;
    cv._exoInitialized = true;

    const ctx = cv.getContext("2d");

    function safeEmit(name, payload) {
      try {
        if (typeof emitEvent === "function") {
          emitEvent(name, payload);
        }
      } catch (e) {}
    }

    const Z = [
      { id: "bls", i: 1, t: "ПОИСК TESS TLS 2.0", d: "0.55–365д • TLS 2.0 + GP + ExoVeil", p: [0.54, -0.32, 0.42], c: "#f59e0b", rgb: "245,158,11" },
      { id: "hub", i: 0, t: "ХАБ 18 БАЗ + RAVEN", d: "18 архивов • RAVEN Prior + WAL-кэш", p: [-0.52, -0.35, 0.45], c: "#38bdf8", rgb: "56,189,248" },
      { id: "phys", i: 2, t: "ФИЗИКА + EXONET", d: "Early-Exit • Seager ρ* • ExoNet T*", p: [-0.58, 0.08, -0.32], c: "#00f0ff", rgb: "0,240,255" },
      { id: "tpf", i: 3, t: "ЦЕНТРОИД + FPP/NFPP", d: "TRICERATOPS+ FPP < 1.5% • PRF + DSS2", p: [0.56, 0.12, -0.28], c: "#34d399", rgb: "52,211,153" },
      { id: "mcmc", i: 4, t: "GOLD MCMC + SBI", d: "SBI Pre-Filter • Mandel-Agol • CTOI", p: [0, -0.48, -0.48], c: "#fbbf24", rgb: "251,191,36" },
      { id: "rom", i: 6, t: "ROMAN WFI + ЛИНЗЫ", d: "MAST ИК + Микролинзирование", p: [-0.36, -0.12, 0.58], c: "#a855f7", rgb: "168,85,247" },
      { id: "shf", i: 7, t: "SHIFT-STACK MPC", d: "TESSELLATE • Кометы, астероиды и MPC", p: [-0.28, 0.45, 0.35], c: "#2dd4bf", rgb: "45,212,191" },
      { id: "ast", i: 8, t: "ВСПЫШКИ / M-DWARF", d: "Супервспышки • Энергия Каррингтона", p: [0.38, 0.18, 0.52], c: "#fb7185", rgb: "251,113,133" },
      { id: "ldr", i: 9, t: "ПЛАГИН LIDAR", d: "DTM • SVF • U-Net", p: [0.34, 0.44, 0.32], c: "#60a5fa", rgb: "96,165,250" },
      { id: "sei", i: 9, t: "ПЛАГИН СЕЙСМО", d: "1D-волны IRIS/USGS", p: [-0.42, 0.38, -0.42], c: "#38bdf8", rgb: "56,189,248" },
      { id: "dxf", i: 9, t: "ПЛАГИН DXF CAD", d: "AutoCAD DXF R2018", p: [0.42, -0.18, -0.52], c: "#38bdf8", rgb: "56,189,248" },
      { id: "cls", i: 9, t: "СКОПЛЕНИЯ GAIA DR3", d: "Вириальная масса M_vir", p: [0, 0.15, 0.62], c: "#38bdf8", rgb: "56,189,248" }
    ];

    const ST = [
      { t: "SIRIUS", d: "8.6 св. лет", x: 0.12, y: 0.20, r: 3.0 },
      { t: "BETELGEUSE", d: "~550 св. лет", x: 0.86, y: 0.16, r: 3.4 },
      { t: "TRAPPIST-1", d: "7 экзопланет", x: 0.22, y: 0.13, r: 2.6 },
      { t: "CYGNUS", d: "Поле TESS", x: 0.76, y: 0.26, r: 2.6 }
    ];

    const cl = [];
    for (let h of [-1, 1]) {
      for (let i = 0; i < 90; i++) {
        const u = Math.acos(1 - 2 * ((i + 0.5) / 90));
        const v = i * 2.399963;
        const gy = 1 + 0.065 * Math.sin(u * 13 + v * 6) * Math.cos(v * 8 - u * 5);
        let x = h * (0.07 + Math.abs(Math.sin(u) * Math.cos(v)) * 0.68 * gy);
        let y = -Math.cos(u) * 0.72 * gy - 0.06;
        let z = Math.sin(u) * Math.sin(v) * 1.06 * gy;
        if (i % 4 === 0) {
          x *= 0.64;
          y *= 0.64;
          z *= 0.64;
        }
        let bestZ = Z[0], bestD = 999;
        for (const zn of Z) {
          const d = Math.hypot(x - zn.p[0], y - zn.p[1], z - zn.p[2]);
          if (d < bestD) { bestD = d; bestZ = zn; }
        }
        cl.push({ x, y, z, zone: bestZ });
      }
    }

    let rY = 0.42, rX = 0.14, zm = 1, pX = 0, pY = 0;
    let collapsed = true;
    let sT = 0;
    let dr = null, lx = 0, ly = 0, ht = [], hov = null, sel = null, tm = 0;
    let fillPct = Number(window._exoBrainCharge || 0);
    let autoPopped = false;
    let activeStage = "idle";
    let doneFlash = 0;
    let lastDrawTs = 0;
    let cachedW = 0, cachedH = 0;

    window._exoEco = Boolean(window._exoEco);

    function syncSize() {
      const W = cv.clientWidth || 900;
      const H = cv.clientHeight || 490;
      if (cv.width !== W || cv.height !== H) {
        cv.width = W;
        cv.height = H;
      }
      cachedW = W;
      cachedH = H;
      return { W, H };
    }

    if (typeof ResizeObserver !== "undefined") {
      try {
        new ResizeObserver(syncSize).observe(cv);
      } catch (e) {}
    }

    window._exoSetEcoMode = function (flag) {
      window._exoEco = Boolean(flag);
      const btns = Array.from(document.querySelectorAll("button"));
      for (const b of btns) {
        const txt = (b.innerText || "").trim();
        if (txt === "ECO" || txt.startsWith("ECO:")) {
          b.innerText = window._exoEco ? "ECO: ВКЛ" : "ECO";
        }
      }
      if (window._exoEco) {
        const { W, H } = syncSize();
        ctx.clearRect(0, 0, W, H);
        ctx.font = "300 12px Segoe UI";
        ctx.fillStyle = "rgba(125,211,252,0.75)";
        ctx.fillText("РЕЖИМ ECO АКТИВЕН • 3D-РЕНДЕР ПРИОСТАНОВЛЕН ДЛЯ ЭКОНОМИИ GPU", 24, 36);
      }
    };
    window._exoSetEco = window._exoSetEcoMode;

    window._exoSynth = function () {
      collapsed = false;
      sT = 0;
      if (window._exoEco) window._exoSetEcoMode(false);
    };

    window._exoToggleBrain = function () {
      collapsed = !collapsed;
    };

    window._exoSetActiveStage = function (st) {
      const prev = activeStage;
      activeStage = st || "idle";
      if (prev !== "idle" && activeStage === "idle") {
        doneFlash = 1.0;
      }
    };

    window._exoSetBrainFill = function (pct) {
      const newPct = Math.max(0, Math.min(100, Number(pct) || 0));
      if (newPct >= 100 && fillPct < 100 && collapsed && !window._exoEco && !autoPopped) {
        collapsed = false;
        autoPopped = true;
        safeEmit("exo_neuro_pick", { title: "ЗАРЯД ИИ 100% (250/250)", desc: "Мозг вырос до максимума и развернулся • Готов к дообучению", idx: -1 });
      }
      if (newPct < 100) autoPopped = false;
      fillPct = newPct;
    };

    cv.oncontextmenu = (e) => e.preventDefault();
    cv.onmousedown = (e) => {
      const r = cv.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const my = e.clientY - r.top;
      lx = e.clientX;
      ly = e.clientY;
      const W = cachedW || cv.clientWidth || 900;
      const H = cachedH || cv.clientHeight || 490;
      const socX = W - 122;
      const socY = H - 52;
      const chg = Math.max(0, Math.min(1, fillPct / 100));
      const miniCy = socY - (44 + chg * 22);

      if (collapsed) {
        if (Math.hypot(socX - mx, miniCy - my) < 52 || Math.hypot(socX - mx, socY - my) < 46) {
          collapsed = false;
          safeEmit("exo_neuro_pick", { title: "NEURO-CORE U РАЗВЁРНУТ", desc: "Клик по сокету MAX-CORE — вернуть в режим парения над чипом", idx: -1 });
        }
        return;
      }
      if (Math.hypot(socX - mx, socY - my) < 42) {
        collapsed = true;
        safeEmit("exo_neuro_pick", { title: "NEURO-CORE U НАД ПРОЦЕССОРОМ", desc: "Мини-мозг парит над MAX-CORE и растёт с зарядом ИИ • Клик — развернуть", idx: -1 });
        return;
      }
      const hz = ht.find((h) => Math.hypot(h.sx - mx, h.sy - my) < 15);
      if (hz) {
        sel = hz.z.id;
        safeEmit("exo_neuro_pick", { title: hz.z.t, desc: hz.z.d, idx: hz.z.i });
        return;
      }
      const hs = ST.find((s) => Math.hypot(s.x * r.width - mx, s.y * r.height - my) < 15);
      if (hs) {
        safeEmit("exo_neuro_pick", { title: hs.t, desc: hs.d, idx: -1 });
        return;
      }
      dr = e.button === 2 ? "pan" : "rot";
    };

    cv.onmousemove = (e) => {
      if (collapsed) {
        hov = null;
        return;
      }
      const r = cv.getBoundingClientRect();
      const mx = e.clientX - r.left;
      const my = e.clientY - r.top;
      hov = (ht.find((h) => Math.hypot(h.sx - mx, h.sy - my) < 15) || {}).z?.id || null;
    };

    window.addEventListener("mousemove", (e) => {
      if (!dr) return;
      const dx = e.clientX - lx;
      const dy = e.clientY - ly;
      lx = e.clientX;
      ly = e.clientY;
      if (dr === "rot") {
        rY += dx * 0.006;
        rX = Math.max(-1, Math.min(1, rX + dy * 0.006));
      } else {
        pX += dx;
        pY += dy;
      }
    });

    window.addEventListener("mouseup", () => {
      dr = null;
    });

    cv.addEventListener(
      "wheel",
      (e) => {
        if (collapsed) return;
        e.preventDefault();
        zm = Math.max(0.6, Math.min(2.2, zm - e.deltaY * 0.0008));
      },
      { passive: false }
    );

    function frame(nowTs) {
      requestAnimationFrame(frame);
      if (window._exoEco || document.hidden) return;

      // Адаптивный FPS: 30 FPS в простое и свёрнутом состоянии (экономия GPU для CUDA), 60 FPS при активном вращении/развёрнутом 3D
      const targetInterval = (collapsed && activeStage === "idle" && !dr) ? 32 : 15;
      if (nowTs && (nowTs - lastDrawTs) < targetInterval) return;
      lastDrawTs = nowTs || performance.now();

      const { W, H } = cachedW && cachedH ? { W: cachedW, H: cachedH } : syncSize();

      tm += 0.03;
      if (doneFlash > 0) doneFlash = Math.max(0, doneFlash - 0.012);

      if (collapsed) {
        sT = Math.max(0, sT - 0.025);
      } else {
        sT = Math.min(1, sT + 0.02);
      }
      const ez = 1 - Math.pow(1 - sT, 3);
      if (!dr) rY += activeStage !== "idle" ? 0.0085 : 0.0038;
      ctx.clearRect(0, 0, W, H);

      const chg = Math.max(0, Math.min(1, fillPct / 100));
      const isFull = fillPct >= 100;
      const isTrain = activeStage === "train";
      const isBusy = activeStage !== "idle";
      const fillThresholdY = 0.72 - chg * 1.50;
      const activeZone = Z.find((z) => z.id === activeStage) || null;

      let themeHex = "#00f0ff",
        themeRgb = "0,240,255",
        sparkHex = "#fef08a";
      if (doneFlash > 0.05) {
        themeHex = "#34d399";
        themeRgb = "52,211,153";
        sparkHex = "#a7f3d0";
      } else if (isTrain) {
        themeHex = "#c084fc";
        themeRgb = "192,132,252";
        sparkHex = "#fde047";
      } else if (activeZone) {
        themeHex = activeZone.c;
        themeRgb = activeZone.rgb;
        sparkHex = "#fef08a";
      } else if (isFull) {
        themeHex = "#34d399";
        themeRgb = "52,211,153";
        sparkHex = "#fef08a";
      }

      ST.forEach((s) => {
        const sx = s.x * W;
        const sy = s.y * H;
        ctx.fillStyle = "rgba(186,230,253,0.75)";
        ctx.beginPath();
        ctx.arc(sx, sy, s.r * 0.58, 0, 6.28);
        ctx.fill();
        ctx.font = "300 9px Segoe UI";
        ctx.fillStyle = "rgba(148,163,184,0.72)";
        ctx.fillText(s.t, sx + 7, sy + 3);
      });

      const socX = W - 122;
      const socY = H - 52;
      for (let l = 0; l < 3; l++) {
        const sy = socY - l * 8;
        const rx = 68 - l * 10;
        const ry = 24 - l * 3;
        ctx.fillStyle = "rgba(6,16,34,0.88)";
        ctx.strokeStyle = l === 2 ? "rgba(" + themeRgb + ",0.88)" : "rgba(" + themeRgb + ",0.38)";
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        ctx.moveTo(socX, sy - ry);
        ctx.lineTo(socX + rx, sy);
        ctx.lineTo(socX, sy + ry);
        ctx.lineTo(socX - rx, sy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      const coreG = ctx.createRadialGradient(socX, socY - 16, 2, socX, socY - 16, 28 + chg * 12);
      coreG.addColorStop(0, "rgba(" + themeRgb + ",0.85)");
      coreG.addColorStop(1, "rgba(" + themeRgb + ",0)");
      ctx.fillStyle = coreG;
      ctx.beginPath();
      ctx.arc(socX, socY - 16, 28 + chg * 12, 0, 6.28);
      ctx.fill();
      ctx.font = "300 9.5px Segoe UI";
      ctx.fillStyle = themeHex;
      ctx.fillText("MAX-CORE // NEURO-SOCKET", socX - 58, socY + 34);

      const bx = 16;
      const by = H * 0.24;
      const bh = H * 0.52;
      ctx.fillStyle = "rgba(15,23,42,0.78)";
      ctx.fillRect(bx, by, 5, bh);
      const fh = bh * chg;
      ctx.fillStyle = isTrain ? "#c084fc" : isFull ? "#34d399" : themeHex;
      ctx.fillRect(bx, by + (bh - fh), 5, fh);
      ctx.font = "bold 9px Segoe UI";
      ctx.fillStyle = themeHex;
      ctx.fillText(Math.round(fillPct) + "%", bx - 2, by - 6);

      if (isTrain) {
        ctx.font = "bold 10px Segoe UI";
        ctx.fillStyle = "#e9d5ff";
        ctx.fillText("⚡ ОБУЧЕНИЕ TRANSITNET v5 + EXONET (RTX 3060)", 16, 20);
      } else if (activeZone) {
        ctx.font = "bold 10px Segoe UI";
        ctx.fillStyle = activeZone.c;
        ctx.fillText("● АКТИВНЫЙ КОНТУР: " + activeZone.t, 16, 20);
      } else if (doneFlash > 0.05) {
        ctx.font = "bold 10px Segoe UI";
        ctx.fillStyle = "#34d399";
        ctx.fillText("✓ КОНТУР ЗАВЕРШИЛ ПРОВЕРКУ УСПЕШНО", 16, 20);
      }

      const miniHoverBob = Math.sin(tm * 2.4) * 3.0;
      const miniBaseScale = 0.16 + chg * 0.17;
      const miniCx = socX;
      const miniCy = socY - (44 + chg * 22) + miniHoverBob;

      const cx = miniCx + (W * 0.40 + pX - miniCx) * ez;
      const cy = miniCy + (H * 0.43 + pY - miniCy) * ez;
      const sb = (miniBaseScale + (1.0 - miniBaseScale) * ez) * zm;

      const stemX = cx + 8 * sb;
      const stemY = cy + 52 * sb;
      for (let k = -4; k <= 4; k++) {
        const portX = socX - 38 + k * 5.5;
        const portY = socY - 22 + Math.abs(k) * 1.8;
        const c1x = stemX + k * 6 * (0.4 + 0.6 * ez);
        const c1y = stemY + (22 + 33 * ez);
        const c2x = portX - (25 + 50 * ez);
        const c2y = portY - 12 + k * 3;
        ctx.strokeStyle = "rgba(" + themeRgb + "," + (isBusy ? "0.52" : "0.34") + ")";
        ctx.lineWidth = isBusy ? 1.1 : 0.85;
        ctx.beginPath();
        ctx.moveTo(stemX + k * 2.2 * sb, stemY);
        ctx.bezierCurveTo(c1x, c1y, c2x, c2y, portX, portY);
        ctx.stroke();

        ctx.fillStyle = themeHex;
        ctx.beginPath();
        ctx.arc(portX, portY, 1.5, 0, 6.28);
        ctx.fill();

        const spd = (isBusy ? 1.05 : 0.34) + chg * 0.42;
        const u = (tm * spd + k * 0.13) % 1;
        const t = isBusy || k % 2 === 0 ? u : 1 - u;
        const mt = 1 - t;
        const px = mt * mt * mt * (stemX + k * 2.2 * sb) + 3 * mt * mt * t * c1x + 3 * mt * t * t * c2x + t * t * t * portX;
        const py = mt * mt * mt * stemY + 3 * mt * mt * t * c1y + 3 * mt * t * t * c2y + t * t * t * portY;
        ctx.fillStyle = sparkHex;
        ctx.beginPath();
        ctx.arc(px, py, (isBusy ? 2.2 : 1.5) + chg * 0.45, 0, 6.28);
        ctx.fill();
      }

      const c1 = Math.cos(rY), s1 = Math.sin(rY);
      const c2 = Math.cos(rX), s2 = Math.sin(rX);
      const kBase = 300 * sb;

      function pr(x, y, z) {
        const x1 = x * c1 - z * s1;
        const z1 = x * s1 + z * c1;
        const y2 = y * c2 - z1 * s2;
        const z2 = y * s2 + z1 * c2;
        const k = kBase / (2.6 - z2);
        return { sx: cx + x1 * k, sy: cy + y2 * k, rz: z2, origY: y };
      }

      const pts = cl.map((q, idx) => ({ ...pr(q.x, q.y, q.z), zone: q.zone, idx }));
      const linkDist = (collapsed ? 42 : 33) * sb;
      const linkDistSq = linkDist * linkDist;
      ctx.lineWidth = collapsed ? 0.55 : 0.68;

      for (let i = 0; i < pts.length; i += 2) {
        const pi = pts[i];
        for (let j = i + 1; j < pts.length; j += 3) {
          const pj = pts[j];
          const dx = pi.sx - pj.sx;
          const dy = pi.sy - pj.sy;
          const dSq = dx * dx + dy * dy;
          if (dSq > 0 && dSq < linkDistSq) {
            const charged = (pi.origY >= fillThresholdY || pj.origY >= fillThresholdY) && fillPct > 0;
            if (isBusy || doneFlash > 0.05 || isFull) {
              ctx.strokeStyle = "rgba(" + themeRgb + ",0.42)";
            } else if (charged) {
              ctx.strokeStyle = "rgba(" + pi.zone.rgb + ",0.46)";
            } else {
              ctx.strokeStyle = "rgba(" + pi.zone.rgb + ",0.22)";
            }
            ctx.beginPath();
            ctx.moveTo(pi.sx, pi.sy);
            ctx.quadraticCurveTo((pi.sx + pj.sx) * 0.5, (pi.sy + pj.sy) * 0.5, pj.sx, pj.sy);
            ctx.stroke();
          }
        }
      }

      pts.forEach((q) => {
        const charged = q.origY >= fillThresholdY && fillPct > 0;
        const wave = Math.sin(tm * 4.2 + q.idx * 0.25) > 0.45;
        if (isBusy || doneFlash > 0.05 || isFull) {
          ctx.fillStyle = wave ? sparkHex : themeHex;
        } else if (charged) {
          ctx.fillStyle = q.zone.c;
        } else {
          ctx.fillStyle = "rgba(" + q.zone.rgb + ",0.45)";
        }
        ctx.beginPath();
        ctx.arc(q.sx, q.sy, (charged || isBusy ? 1.55 : 1.05) * Math.sqrt(sb), 0, 6.28);
        ctx.fill();
      });

      if (collapsed || sT < 0.3) {
        ctx.font = "300 9px Segoe UI";
        ctx.fillStyle = "#cbd5e1";
        ctx.fillText("МОЗГ ИИ (" + Math.round(fillPct) + "%) • КЛИК — РАЗВЕРНУТЬ", socX - 96, miniCy - (30 + chg * 14));
        ht = [];
        return;
      }

      if (sT > 0.85) {
        ht = Z.map((z) => ({ z, ...pr(...z.p) })).sort((a, b) => a.rz - b.rz);
        ht.forEach((h) => {
          const isActStage = h.z.id === activeStage;
          const act = h.z.id === hov || h.z.id === sel || isActStage;
          if (isActStage || !isBusy) {
            const glowR = ((isActStage ? 7.5 : 4.2) + Math.sin(tm * 3.2) * 2.0) * Math.sqrt(sb);
            const zg = ctx.createRadialGradient(h.sx, h.sy, 1, h.sx, h.sy, glowR * 2.0);
            zg.addColorStop(0, "rgba(" + h.z.rgb + "," + (isActStage ? "0.90" : "0.45") + ")");
            zg.addColorStop(1, "rgba(" + h.z.rgb + ",0)");
            ctx.fillStyle = zg;
            ctx.beginPath();
            ctx.arc(h.sx, h.sy, glowR * 2.0, 0, 6.28);
            ctx.fill();
          }
          ctx.fillStyle = isBusy ? (isActStage ? h.z.c : themeHex) : h.z.c;
          ctx.beginPath();
          ctx.arc(h.sx, h.sy, (isActStage ? 3.8 : act ? 3.0 : 1.9) * Math.sqrt(sb), 0, 6.28);
          ctx.fill();
          if (act) {
            ctx.strokeStyle = isActStage ? h.z.c : "rgba(" + h.z.rgb + ",0.70)";
            ctx.lineWidth = 0.9;
            ctx.beginPath();
            ctx.moveTo(h.sx + 4, h.sy - 2);
            ctx.lineTo(h.sx + 14, h.sy - 10);
            ctx.lineTo(h.sx + 22, h.sy - 10);
            ctx.stroke();
            ctx.font = (isActStage ? "bold " : "300 ") + "9.5px Segoe UI";
            ctx.fillStyle = isActStage ? h.z.c : "#f8fafc";
            ctx.fillText(h.z.t, h.sx + 25, h.sy - 7);
          }
        });
      } else {
        ht = [];
      }
    }
    requestAnimationFrame(frame);
  }
  bootNeuro3D();
})();
