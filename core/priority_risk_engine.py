import math

def evaluate_candidate_risk_and_priority(c: dict) -> dict:
    """Двухконтурный движок предиктивного приоритета и защиты от рисков (Логос-7 стиль)."""
    reasons = []
    risk_flags = []

    score = float(c.get("score", c.get("final_score", 0)) or 0)
    snr = float(c.get("snr", c.get("bls_snr", 0)) or 0)
    rp = float(c.get("rp_rearth", c.get("radius_re", c.get("rp_re", 0))) or 0)
    period = float(c.get("period_d", c.get("period", 0)) or 0)
    uv = float(c.get("uv_ratio", 0) or 0)
    vz = float(c.get("von_zeipel_asym_pct", 0) or 0)
    beer = float(c.get("ellip_ppm", 0) or 0)
    sec_snr = float(c.get("sec_snr", c.get("sec_eclipse_sigma", 0)) or 0)
    oe_snr = float(c.get("odd_even_sigma", 0) or 0)
    verdict = str(c.get("verdict", c.get("status", ""))).upper()

    # 1. Контур полноты данных (Confidence %)
    has_period = period > 0
    has_deep = uv > 0 or score > 0
    has_tpf = "TARGET" in verdict or len(c.get("plots", [])) >= 2
    has_mcmc = "mcmc" in c
    conf = 25 + (25 if has_period else 0) + (25 if has_deep else 0) + (15 if has_tpf else 0) + (10 if has_mcmc else 0)

    # 2. Контур жёсткого стоп-крана (Hard Veto от ложных срабатываний)
    veto = False
    if "OFF-TARGET" in verdict or "FALSE" in verdict:
        veto = True; risk_flags.append("VETO: Сдвиг центроида TPF (NEB)")
    if sec_snr > 3.5:
        veto = True; risk_flags.append(f"VETO: Вторичное затмение ({sec_snr:.1f}σ)")
    if oe_snr > 3.5:
        veto = True; risk_flags.append(f"VETO: Разница Чёт/Нечёт ({oe_snr:.1f}σ)")
    if beer > 150.0:
        veto = True; risk_flags.append(f"VETO: Приливная волна BEER ({beer:.0f} ppm)")

    # 3. Контур детекции редких аномалий (защита от слепоты)
    exotic = False
    if not veto and (vz > 28.0 or period > 25.0 or (0 < rp < 2.2 and snr >= 9.0)):
        exotic = True
        if vz > 28.0: reasons.append(f"Экзотика: асимметрия фон Цейпеля {vz:.0f}%")
        if period > 25.0: reasons.append(f"Долгопериодическая орбита ({period:.1f} сут)")
        if 0 < rp < 2.2: reasons.append(f"Суперземля / малый радиус ({rp:.2f} R⊕)")

    # 4. Расчёт индекса научного приоритета (0..100)
    prio = score * 0.55
    if uv >= 0.65:
        prio += 15; reasons.append(f"П-образный транзит (UV={uv:.2f})")
    if "ON-TARGET" in verdict:
        prio += 18; reasons.append("Подтверждён центроид TPF (ON-TARGET)")
    if has_mcmc:
        prio += 12; reasons.append("Подтверждён MCMC Gold Fitter")
    if 0 < rp <= 4.0:
        prio += 10; reasons.append("Высокая научная ценность (суперземля/мини-нептун)")
    if snr >= 10.0 and beer < 60.0:
        prio += 8; reasons.append(f"Чистый сигнал без приливных искажений (SNR={snr:.1f})")

    if veto:
        prio = min(prio, 15.0)
        risk_badge = "🛑 VETO • ВЫСОКИЙ РИСК"
    elif conf < 50:
        risk_badge = f"⏳ НЕДОПРОВЕРЕНО ({conf}%)"
    elif exotic:
        prio = max(prio, 78.0)
        risk_badge = f"🔮 ЭКЗОТИКА • ДОВЕРИЕ {conf}%"
    else:
        risk_badge = f"✅ НИЗКИЙ РИСК • ДОВЕРИЕ {conf}%"

    return {
        "priority": round(min(100.0, max(0.0, prio)), 1),
        "confidence": conf,
        "risk_badge": risk_badge,
        "veto": veto,
        "exotic": exotic,
        "reasons": reasons + risk_flags,
    }