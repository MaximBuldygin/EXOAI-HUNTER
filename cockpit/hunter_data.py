LAYERS = [
  {
    "id": "L01",
    "n": "01",
    "s": "ХАБ 17 БАЗ",
    "c": "#38bdf8",
    "sub": "mirror_router.py + recheck_all.py",
    "b": "14 глобальных узлов (RU-EU-ASIA-MENA), RAM-телепорт NASA PS/TOI и фильтр кратности Gaia DR3 RUWE > 1.4.",
    "std": "Одиночные запросы в один сервер NASA TAP по очереди: при сбое сети процесс падает и качает всё заново.",
    "sys": "14 зеркал по 4 континентам с Keep-Alive, RAM-телепорт тяжёлых таблиц и атомарный кэш mirror_cache.json.",
    "m": "Конус θ ≤ 21″; фильтр неразрешённых двойных по индексу Gaia DR3 RUWE > 1.4; авто-повтор через 25 сек.",
    "refs": [
      [
        "Prša et al. (2022) — TESS Eclipsing Binary Catalog",
        "https://arxiv.org"
      ],
      [
        "Vallenari et al. (2023) — ESA Gaia Data Release 3",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L02",
    "n": "02",
    "s": "ПОИСК TESS",
    "c": "#00f0ff",
    "sub": "tic_blind_search.py (GPU FP16 + TransitNet v4)",
    "b": "Двухэтапный слепой BLS (0.55–65 д и 20–365 д), блокировка алиасов TESS (13.70 д) и нейросеть TransitNet v4 (99.67%).",
    "std": "Медленный BLS на CPU заваливает ложными пиками от сброса импульса маховиков TESS (13.70 сут).",
    "sys": "Двухдиапазонный PyTorch BLS в FP16 с фильтром гигантов R* > 3.5 R☉, вырезом алиасов и нейросетью TransitNet v4 (99.67%).",
    "m": "SR(P,t₀,q) = √[s²/(r(1−r))]; глубина δ ≈ (Rp/R*)²; SNR = (δ/σ_CDPP)·√N_tr.",
    "refs": [
      [
        "Kovács et al. (2002) — Box-fitting Least Squares",
        "https://arxiv.org"
      ],
      [
        "Shallue & Vanderburg (2018) — AstroNet Deep Learning",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L03",
    "n": "03",
    "s": "CLARET-41",
    "c": "#fb923c",
    "sub": "deep_check.py (5-панельный веттинг)",
    "b": "Сравнение чётных/нечётных транзитов (Odd/Even), вторичное затмение (фаза 0.5), Claret-41 и рейтинг SCORE (0–100).",
    "std": "Оценка кандидата только по глубине провала: легко спутать планету с затменной двойной звездой.",
    "sys": "5 диагностических панелей: модель потемнения Claret-41, тест Odd/Even, фаза 0.5 и порог Rp ≤ 22 R⊕.",
    "m": "I(μ)/I(1) = 1 − u₁(1−μ) − u₂(1−μ)²; радиус планеты Rp = R*·√[δ·(1+Contamination)].",
    "refs": [
      [
        "Claret (2017) — Limb-Darkening Coefficients for TESS",
        "https://arxiv.org"
      ],
      [
        "Guerrero et al. (2021) — TESS Objects of Interest",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L04",
    "n": "04",
    "s": "ЦЕНТРОИД TPF",
    "c": "#34d399",
    "sub": "centroid_check.py (Матрица 11×11 px)",
    "b": "Разностный кадр Out − In по пикселям TPF. Порог GOLD ON-TARGET < 0.25 px (TIC 362257716: 0.191 px).",
    "std": "Опора только на общую кривую блеска без проверки фоновых звёзд в пикселе TESS (21″).",
    "sys": "Попиксельное вычитание кадров In/Out-of-Transit + наложение каталога Gaia DR3 (допуск < 0.25 px).",
    "m": "ΔF(x,y) = ⟨F_out(x,y)⟩ − ⟨F_in(x,y)⟩; смещение Δr = √[(Xc−X_TIC)²+(Yc−Y_TIC)²] < 0.25 px.",
    "refs": [
      [
        "Bryson et al. (2013) — Difference Image Centroids",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L05",
    "n": "05",
    "s": "GOLD MCMC",
    "c": "#fbbf24",
    "sub": "gold_mcmc_fitter.py + make_html.py",
    "b": "Модель Mandel & Agol (2002) + emcee + R-hat < 1.01 строго для GOLD ≥ 75 и сборка пакетов CTOI.",
    "std": "Подгонка орбиты без оценки ковариаций и строгих 1σ доверительных интервалов.",
    "sys": "Автозапуск строго для GOLD ON-TARGET (Score ≥ 75): цепи emcee, сходимость R̂ < 1.01, Corner Plot и ZIP для ExoFOP.",
    "m": "Аналитическая модель Mandel & Agol (2002); 1σ-интервалы по 16 / 50 / 84 перцентилям.",
    "refs": [
      [
        "Mandel & Agol (2002) — Analytic Light Curves",
        "https://arxiv.org"
      ],
      [
        "ExoFOP-TESS Portal (CTOI)",
        "https://caltech.edu"
      ]
    ]
  }
]
LAYERS.extend([
  {
    "id": "L06",
    "n": "06",
    "s": "ЯДРО MAX-CORE",
    "c": "#818cf8",
    "sub": "hw_backend.py + hunter_cockpit.py",
    "b": "Адаптивный планировщик (NVIDIA CUDA / AMD DirectML / Apple Metal / CPU / 4 ГБ RAM) и сторож кэша 2.0 ГБ.",
    "std": "Падение при отсутствии CUDA и зависание ноутбуков на 4 ГБ RAM при загрузке таблиц.",
    "sys": "Автовыбор ускорителя, ленивый старт без тормозов, потоковое чтение при RAM <= 6.5 ГБ и очистка кэша 2048 МБ.",
    "m": "Mixed Precision FP16 (GPU) / FP32 (CPU); квота временного буфера V_cache <= 2048 МБ.",
    "refs": [
      [
        "Paszke et al. (2019) — PyTorch Architecture",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L07",
    "n": "07",
    "s": "ROMAN WFI",
    "c": "#f472b6",
    "sub": "roman_wfi_hunter.py (MAST Live)",
    "b": "Поиск ИК-транзитов и микролинзирования Пачинского в архиве MAST (старт потока 01.01.2027).",
    "std": "Ручная выгрузка кривых блеска через веб-архив спустя месяцы после обзора.",
    "sys": "Прямой коннектор MAST (--mode transit / microlensing / mast) для камеры WFI 288 Мп.",
    "m": "Кривая Пачинского: A(u) = (u²+2)/(u·√(u²+4)), u(t) = √(u₀²+((t−t₀)/t_E)²).",
    "refs": [
      [
        "Penny et al. (2019) — Roman Galactic Exoplanet Survey",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L08",
    "n": "08",
    "s": "SHIFT-STACK",
    "c": "#c084fc",
    "sub": "comet_shift_stack.py + IAU MPC",
    "b": "Сдвиг и сложение кадров TESS FFI вдоль скоростей (vx, vy) на GPU + кросс-чек по базе IAU MPC.",
    "std": "На одиночном кадре TESS FFI тусклые кометы и транснептуновые объекты размазаны по пикселям.",
    "sys": "Векторное суммирование кадров (рост SNR в √N раз) и мгновенная сверка с Minor Planet Center.",
    "m": "S(x₀,y₀,vx,vy) = (1/N)∑ I_k(x₀+vx·Δt_k, y₀+vy·Δt_k); SNR_stack = SNR₁·√N.",
    "refs": [
      [
        "Rice & Laughlin (2020) — Shift-Stacking TESS FFIs",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L09",
    "n": "09",
    "s": "ASTRO-PHYS v5",
    "c": "#ec4899",
    "sub": "train_v5.py + feedback_samples.npz",
    "b": "Дообучение на сложных кривых + гравитационное потемнение фон Цейпеля, Росситер–Маклафлин и экзокометы.",
    "std": "Обучение только на идеальных симметричных транзитах без учёта быстрого вращения звёзд.",
    "sys": "Живой буфер Active Learning (feedback_samples.npz) и генератор хвостов экзокомет («акульи плавники»).",
    "m": "Закон фон Цейпеля T_eff(θ) ∝ g(θ)^0.25; хвост кометы ΔF(t) = A₀·exp(−Δt/τ).",
    "refs": [
      [
        "Rappaport et al. (2018) — Exocomets in Kepler/TESS",
        "https://arxiv.org"
      ]
    ]
  },
  {
    "id": "L10",
    "n": "10",
    "s": "ПЛАГИНЫ v5.1",
    "c": "#94a3b8",
    "sub": "Core + Plugins (Скопления, LiDAR, DXF)",
    "b": "Кинематика и вириальная масса скоплений (Gaia DR3), LiDAR (.laz), 1D-сейсмология и AutoCAD DXF.",
    "std": "Разрозненные скрипты без общего GPU-ядра, адаптивного железа и сетевого роутера.",
    "sys": "Единая модульная платформа: M_vir скоплений, Sky-View Factor LiDAR (.laz) и экспорт DXF.",
    "m": "Вириальная масса скопления: M_vir = (α · R_eff · σ_r²) / G.",
    "refs": [
      [
        "Zakaluk et al. (2011) — Sky-View Factor LiDAR",
        "https://mdpi.com"
      ]
    ]
  }
])
ROADMAP = [
  [
    "ГОТОВО",
    "#10b981",
    "Ядро EXOAI HUNTER v4.1-AMP (P1)",
    "GPU BLS + TransitNet v4 (99.67%), 17 каталогов, Deep Check Claret-41, Центроид TPF и 3 GOLD-кандидата."
  ],
  [
    "ГОТОВО",
    "#10b981",
    "Адаптивный профиль железа и сети",
    "Поддержка NVIDIA / AMD / Apple / iGPU / 4 ГБ RAM + режим ECO и трафик-диета для слабого интернета."
  ],
  [
    "В РАБОТЕ",
    "#38bdf8",
    "Новый стеклянный пульт K:\\EXOAI_HUNTER_V5",
    "Чистый Python-пульт (NiceGUI + 3D Three.js), 3D-мозг, 3D-чип MAX-CORE, 10 слоёв и заглушка голоса [RU]."
  ],
  [
    "ПЛАН v5.0",
    "#fbbf24",
    "Научные апгрейды валидации GOLD",
    "gold_mcmc_fitter.py (Mandel & Agol + emcee + FPP < 1%), Odd/Even, фаза 0.5, rho_*, снимки DSS1 (1950)."
  ],
  [
    "ПЛАН v5.1",
    "#c084fc",
    "Плагины и голосовой контур v5.1",
    "Скопления Gaia DR3, Shift-Stack MPC, LiDAR (.laz), сейсмо, DXF и подключение голосового управления RU."
  ]
]
