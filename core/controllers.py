import control as ct
import numpy as np


def build_controller(ctrl_key: str, params: dict, lang: str = "en") -> dict:
    """Builds controller transfer functions and descriptions."""
    if ctrl_key == "P":
        desc = (
            "Proportional Controller C(s) = K. Adjusts loop gain without adding poles or zeros."
            if lang == "en"
            else "Oransal Denetleyici C(s) = K. Kutup veya sıfır eklemeden çevrim kazancını ayarlar."
        )
        return {
            "uses_k": True,
            "c_unit": ct.tf([1.0], [1.0]),
            "full_tf": ct.tf([1.0], [1.0]),
            "eq_gain": 1.0,
            "description": desc,
        }

    if ctrl_key == "PI":
        zi = float(params.get("zi", 2.0))
        c_unit = ct.tf([1.0, zi], [1.0, 0.0])
        desc = (
            f"PI Controller C(s) = K(s + {zi:g})/s. Increases System Type by +1 to eliminate steady-state step error."
            if lang == "en"
            else f"PI Denetleyici C(s) = K(s + {zi:g})/s. Sistem tipini +1 artırarak basamak kalıcı hal hatasını sıfırlar."
        )
        return {"uses_k": True, "c_unit": c_unit, "full_tf": c_unit, "eq_gain": 1.0, "description": desc}

    if ctrl_key == "Lag":
        z_lag = float(params.get("z_lag", 1.0))
        p_lag = float(params.get("p_lag", 0.1))
        c_unit = ct.tf([1.0, z_lag], [1.0, p_lag])
        desc = (
            f"Lag Compensator C(s) = K(s + {z_lag:g})/(s + {p_lag:g}). Boosts DC gain by {z_lag/p_lag:.1f}x without destabilizing transient response."
            if lang == "en"
            else f"Gecikmeli (Lag) Kompanzatör C(s) = K(s + {z_lag:g})/(s + {p_lag:g}). Geçici rejimi bozmadan DC kazancını {z_lag/p_lag:.1f} kat artırır."
        )
        return {"uses_k": True, "c_unit": c_unit, "full_tf": c_unit, "eq_gain": 1.0, "description": desc}

    if ctrl_key == "PD":
        zd = float(params.get("zd", 4.0))
        c_unit = ct.tf([1.0, zd], [1.0])
        desc = (
            f"PD Controller C(s) = K(s + {zd:g}). Adds damping and bends Root Locus branches leftward."
            if lang == "en"
            else f"PD Denetleyici C(s) = K(s + {zd:g}). Sönüm ekler ve kök yer eğrisi dallarını sol yarı düzleme büker."
        )
        return {"uses_k": True, "c_unit": c_unit, "full_tf": c_unit, "eq_gain": 1.0, "description": desc}

    if ctrl_key == "Lead":
        z_lead = float(params.get("z_lead", 2.0))
        p_lead = float(params.get("p_lead", 18.0))
        c_unit = ct.tf([1.0, z_lead], [1.0, p_lead])
        desc = (
            f"Lead Compensator C(s) = K(s + {z_lead:g})/(s + {p_lead:g}). Adds phase margin and speeds up transient settling."
            if lang == "en"
            else f"Avanslı (Lead) Kompanzatör C(s) = K(s + {z_lead:g})/(s + {p_lead:g}). Faz payını artırır ve yerleşme süresini kısaltır."
        )
        return {"uses_k": True, "c_unit": c_unit, "full_tf": c_unit, "eq_gain": 1.0, "description": desc}

    if ctrl_key == "PID_RL":
        z1 = float(params.get("z1", 1.5))
        z2 = float(params.get("z2", 4.0))
        c_unit = ct.tf(np.polymul([1.0, z1], [1.0, z2]), [1.0, 0.0])
        desc = (
            f"PID (Root Locus Form) C(s) = K(s + {z1:g})(s + {z2:g})/s. Combines integral accuracy with derivative damping."
            if lang == "en"
            else f"PID (Kök Yer Eğrisi Formu) C(s) = K(s + {z1:g})(s + {z2:g})/s. İntegral hassasiyeti ile türevsel sönümü birleştirir."
        )
        return {"uses_k": True, "c_unit": c_unit, "full_tf": c_unit, "eq_gain": 1.0, "z1": z1, "z2": z2, "description": desc}

    if ctrl_key == "PID_IND":
        pid_form = params.get("pid_form", "parallel")
        if pid_form == "standard":
            kp = float(params.get("kp", 2.0))
            ti = float(params.get("ti", 2.0))
            td = float(params.get("td", 0.1))
            ki = (kp / ti) if abs(ti) > 1e-9 and not np.isinf(ti) else 0.0
            kd = kp * td
            desc = (
                f"Standard/ISA PID: Kp = {kp:g}, Ti = {ti:g} s, Td = {td:g} s (Ki = {ki:.3f}, Kd = {kd:.3f})."
                if lang == "en"
                else f"Standart/ISA PID: Kp = {kp:g}, Ti = {ti:g} s, Td = {td:g} s (Ki = {ki:.3f}, Kd = {kd:.3f})."
            )
        else:
            kp = float(params.get("kp", 2.0))
            ki = float(params.get("ki", 1.0))
            kd = float(params.get("kd", 0.2))
            ti = (kp / ki) if abs(ki) > 1e-9 else np.inf
            td = (kd / kp) if abs(kp) > 1e-9 else 0.0
            desc = (
                f"Industrial Parallel PID: Kp = {kp:g}, Ki = {ki:g}, Kd = {kd:g} (Ti = {'∞' if np.isinf(ti) else f'{ti:.3f} s'}, Td = {td:.4f} s)."
                if lang == "en"
                else f"Endüstriyel Paralel PID: Kp = {kp:g}, Ki = {ki:g}, Kd = {kd:g} (Ti = {'∞' if np.isinf(ti) else f'{ti:.3f} s'}, Td = {td:.4f} s)."
            )
        if abs(kd) < 1e-12 and abs(ki) < 1e-12:
            full_tf = ct.tf([kp], [1.0])
        elif abs(ki) < 1e-12:
            full_tf = ct.tf([kd, kp], [1.0])
        else:
            full_tf = ct.tf([kd, kp, ki], [1.0, 0.0])

        eq_gain = max(abs(kd), abs(kp), 0.1)
        c_unit = full_tf / eq_gain
        return {
            "uses_k": False,
            "c_unit": c_unit,
            "full_tf": full_tf,
            "eq_gain": eq_gain,
            "kp": kp,
            "ki": ki,
            "kd": kd,
            "ti": ti,
            "td": td,
            "description": desc,
        }

    z_lag = float(params.get("z_lag", 0.8))
    p_lag = float(params.get("p_lag", 0.08))
    z_lead = float(params.get("z_lead", 2.5))
    p_lead = float(params.get("p_lead", 18.0))
    num = np.polymul([1.0, z_lag], [1.0, z_lead])
    den = np.polymul([1.0, p_lag], [1.0, p_lead])
    c_unit = ct.tf(num, den)
    desc = (
        f"Lag-Lead Compensator: Lead ({z_lead:g}/{p_lead:g}) + Lag ({z_lag:g}/{p_lag:g})."
        if lang == "en"
        else f"Lag-Lead Kompanzatör: Avans ({z_lead:g}/{p_lead:g}) + Gecikme ({z_lag:g}/{p_lag:g})."
    )
    return {
        "uses_k": True,
        "c_unit": c_unit,
        "full_tf": c_unit,
        "eq_gain": 1.0,
        "z_lag": z_lag,
        "p_lag": p_lag,
        "z_lead": z_lead,
        "p_lead": p_lead,
        "description": desc,
    }


def _fmt_ohms(r_ohms: float) -> str:
    if not np.isfinite(r_ohms) or r_ohms <= 0:
        return "N/A"
    if r_ohms >= 1e6:
        return f"{r_ohms / 1e6:.3f} MΩ"
    if r_ohms >= 1e3:
        return f"{r_ohms / 1e3:.2f} kΩ"
    return f"{r_ohms:.2f} Ω"


def _fmt_farads(c_f: float) -> str:
    if not np.isfinite(c_f) or c_f <= 0:
        return "N/A"
    if c_f >= 1e-6:
        return f"{c_f * 1e6:.3f} µF"
    if c_f >= 1e-9:
        return f"{c_f * 1e9:.2f} nF"
    return f"{c_f * 1e12:.2f} pF"


def compute_circuit_realization(
    ctrl_key: str,
    ctrl_params: dict,
    ctrl_data: dict,
    effective_k: float,
    c_uF: float = 1.0,
    c2_uF: float = 0.1,
    r1_kohm: float = 10.0,
) -> dict:
    """
    Computes Active Op-Amp and Passive RC component values (R1, R2, C1, C2)
    realizing the currently selected controller / compensator transfer function.
    """
    C = max(float(c_uF), 1e-4) * 1e-6
    C2 = max(float(c2_uF), 1e-4) * 1e-6
    K = abs(float(effective_k)) if abs(float(effective_k)) > 1e-9 else 1.0

    if ctrl_key == "P":
        r1 = max(float(r1_kohm), 0.01) * 1e3
        r2 = r1 * K
        return {
            "active_formula": r"G_c(s) = -\frac{R_2}{R_1}",
            "active_components": {"R1 (chosen)": _fmt_ohms(r1), "R2": _fmt_ohms(r2), "Gain": f"{K:.3g}"},
            "active_raw": {"R1": r1, "R2": r2},
            "passive_formula": None,
            "passive_components": None,
            "note": "Inverting op-amp gain stage (cascade with unity inverter for positive sign).",
        }

    if ctrl_key == "PI":
        zi = max(float(ctrl_params.get("zi", 2.0)), 1e-6)
        r2 = 1.0 / (zi * C)
        r1 = r2 / K
        return {
            "active_formula": r"G_c(s) = -\frac{R_2}{R_1}\,\frac{s + \frac{1}{R_2 C}}{s}",
            "active_components": {"C": _fmt_farads(C), "R1": _fmt_ohms(r1), "R2": _fmt_ohms(r2)},
            "active_raw": {"C": C, "R1": r1, "R2": r2},
            "passive_formula": None,
            "passive_components": None,
            "note": "Active Op-Amp PI controller (pure integrator requires an active op-amp).",
        }

    if ctrl_key == "PD":
        zd = max(float(ctrl_params.get("zd", 4.0)), 1e-6)
        r1 = 1.0 / (zd * C)
        r2 = K / C
        return {
            "active_formula": r"G_c(s) = -R_2 C \left(s + \frac{1}{R_1 C}\right)",
            "active_components": {"C": _fmt_farads(C), "R1": _fmt_ohms(r1), "R2": _fmt_ohms(r2)},
            "active_raw": {"C": C, "R1": r1, "R2": r2},
            "passive_formula": None,
            "passive_components": None,
            "note": "Active Op-Amp PD controller.",
        }

    if ctrl_key in ("PID_RL", "PID_IND"):
        if ctrl_key == "PID_RL":
            z1 = float(ctrl_params.get("z1", 1.5))
            z2 = float(ctrl_params.get("z2", 4.0))
            kp_n = z1 + z2
            ki_n = z1 * z2
            kd_n = 1.0
            gain_note = f"Realizes (s+{z1:g})(s+{z2:g})/s; cascade with gain stage K = {K:.3g} (or scale R1, R2)."
        else:
            kp_raw = abs(float(ctrl_data.get("kp", 2.0)))
            ki_raw = abs(float(ctrl_data.get("ki", 1.0)))
            kd_raw = abs(float(ctrl_data.get("kd", 0.2)))
            if kd_raw < 1e-9 or ki_raw < 1e-9:
                return {
                    "active_formula": r"G_c(s) = -\left[\left(\frac{R_2}{R_1}+\frac{C_1}{C_2}\right) + R_2 C_1 s + \frac{1}{R_1 C_2 s}\right]",
                    "active_components": None,
                    "active_raw": {},
                    "passive_formula": None,
                    "passive_components": None,
                    "note": "Single-op-amp PID circuit requires non-zero Kp, Ki, and Kd.",
                }
            kp_n, ki_n, kd_n = kp_raw, ki_raw, kd_raw
            gain_note = "Single-op-amp PID realization directly implementing Kp, Ki, Kd."

        disc = kp_n**2 - 4.0 * kd_n * ki_n
        if disc < -1e-9:
            return {
                "active_formula": r"G_c(s) = -\left[\left(\frac{R_2}{R_1}+\frac{C_1}{C_2}\right) + R_2 C_1 s + \frac{1}{R_1 C_2 s}\right]",
                "active_components": None,
                "active_raw": {},
                "passive_formula": None,
                "passive_components": None,
                "note": "Complex PID zeros (Kp² < 4·Kd·Ki): use parallel P+I+D op-amp summer instead of single op-amp.",
            }
        disc = max(0.0, disc)
        r1 = 1.0 / (ki_n * C2)
        r2 = (kp_n - np.sqrt(disc)) / (2.0 / r1)
        if r2 <= 0:
            r2 = (kp_n + np.sqrt(disc)) / (2.0 / r1)
        c1 = kd_n / r2
        return {
            "active_formula": r"G_c(s) = -\left[\left(\frac{R_2}{R_1}+\frac{C_1}{C_2}\right) + R_2 C_1 s + \frac{1}{R_1 C_2 s}\right]",
            "active_components": {
                "C2 (chosen)": _fmt_farads(C2),
                "R1": _fmt_ohms(r1),
                "R2": _fmt_ohms(r2),
                "C1": _fmt_farads(c1),
            },
            "active_raw": {"C2": C2, "R1": r1, "R2": r2, "C1": c1},
            "passive_formula": None,
            "passive_components": None,
            "note": gain_note,
        }

    if ctrl_key == "Lead":
        z = max(float(ctrl_params.get("z_lead", 2.0)), 1e-6)
        p = max(float(ctrl_params.get("p_lead", 18.0)), z + 1e-6)
        r1_pas = 1.0 / (z * C)
        r2_pas = 1.0 / ((p - z) * C)
        r1_act = 1.0 / (z * C)
        r2_act = 1.0 / (p * C)
        return {
            "active_formula": r"G_c(s) = -\frac{C_1}{C_2}\,\frac{s + \frac{1}{R_1 C_1}}{s + \frac{1}{R_2 C_2}}\quad (R_1 C_1 > R_2 C_2)",
            "active_components": {"C1 = C2": _fmt_farads(C), "R1": _fmt_ohms(r1_act), "R2": _fmt_ohms(r2_act)},
            "active_raw": {"C": C, "R1": r1_act, "R2": r2_act},
            "passive_formula": r"G_c(s) = \frac{s + \frac{1}{R_1 C}}{s + \frac{1}{R_1 C} + \frac{1}{R_2 C}}",
            "passive_components": {"C (chosen)": _fmt_farads(C), "R1": _fmt_ohms(r1_pas), "R2": _fmt_ohms(r2_pas)},
            "passive_raw": {"C": C, "R1": r1_pas, "R2": r2_pas},
            "note": "Realizes (s + z_lead)/(s + p_lead) with active op-amp or passive RC network.",
        }

    if ctrl_key == "Lag":
        z = max(float(ctrl_params.get("z_lag", 1.0)), 1e-6)
        p = min(max(float(ctrl_params.get("p_lag", 0.1)), 1e-6), z - 1e-6)
        r2_pas = 1.0 / (z * C)
        r1_pas = (1.0 / (p * C)) - r2_pas
        r1_act = 1.0 / (z * C)
        r2_act = 1.0 / (p * C)
        return {
            "active_formula": r"G_c(s) = -\frac{C_1}{C_2}\,\frac{s + \frac{1}{R_1 C_1}}{s + \frac{1}{R_2 C_2}}\quad (R_2 C_2 > R_1 C_1)",
            "active_components": {"C1 = C2": _fmt_farads(C), "R1": _fmt_ohms(r1_act), "R2": _fmt_ohms(r2_act)},
            "active_raw": {"C": C, "R1": r1_act, "R2": r2_act},
            "passive_formula": r"G_c(s) = \frac{R_2}{R_1 + R_2}\,\frac{s + \frac{1}{R_2 C}}{s + \frac{1}{(R_1 + R_2)C}}",
            "passive_components": {"C (chosen)": _fmt_farads(C), "R1": _fmt_ohms(r1_pas), "R2": _fmt_ohms(r2_pas)},
            "passive_raw": {"C": C, "R1": r1_pas, "R2": r2_pas},
            "note": "Realizes (s + z_lag)/(s + p_lag) with active op-amp or passive RC network.",
        }

    z_lag = max(float(ctrl_params.get("z_lag", 0.8)), 1e-6)
    p_lag = min(max(float(ctrl_params.get("p_lag", 0.08)), 1e-6), z_lag - 1e-6)
    z_lead = max(float(ctrl_params.get("z_lead", 2.5)), 1e-6)
    p_lead = max(float(ctrl_params.get("p_lead", 18.0)), z_lead + 1e-6)

    r1_lag = 1.0 / (z_lag * C)
    r2_lag = 1.0 / (p_lag * C)
    r3_lead = 1.0 / (z_lead * C)
    r4_lead = 1.0 / (p_lead * C)

    r2_pas_lag = 1.0 / (z_lag * C)
    r1_pas_lag = (1.0 / (p_lag * C)) - r2_pas_lag
    r4_pas_lead = 1.0 / (z_lead * C)
    r5_pas_lead = 1.0 / ((p_lead - z_lead) * C)

    return {
        "active_formula": r"G_c(s) = \frac{s + z_{\text{lag}}}{s + p_{\text{lag}}} \cdot \frac{s + z_{\text{lead}}}{s + p_{\text{lead}}}",
        "active_components": {
            "C (all)": _fmt_farads(C),
            "Lag R1": _fmt_ohms(r1_lag),
            "Lag R2": _fmt_ohms(r2_lag),
            "Lead R3": _fmt_ohms(r3_lead),
            "Lead R4": _fmt_ohms(r4_lead),
        },
        "active_raw": {"C": C, "R1": r1_lag, "R2": r2_lag, "R3": r3_lead, "R4": r4_lead},
        "passive_formula": r"\text{Isolated Passive Lag + Lead Cascade}",
        "passive_components": {
            "C1 = C2": _fmt_farads(C),
            "Lag R1": _fmt_ohms(r1_pas_lag),
            "Lag R2": _fmt_ohms(r2_pas_lag),
            "Lead R4": _fmt_ohms(r4_pas_lead),
            "Lead R5": _fmt_ohms(r5_pas_lead),
        },
        "passive_raw": {"C": C, "R1": r1_pas_lag, "R2": r2_pas_lag, "R4": r4_pas_lead, "R5": r5_pas_lead},
        "note": "Cascaded Lag + Lead active op-amp or isolated passive RC network.",
    }


def _first_crossing_time(t: np.ndarray, y: np.ndarray, target: float) -> float:
    """Finds the exact first crossing time of target on oscillatory or monotonic responses."""
    idx = np.where(y >= target)[0]
    if len(idx) == 0:
        return float(t[-1])
    k = int(idx[0])
    if k == 0:
        return float(t[0])
    y0, y1 = float(y[k - 1]), float(y[k])
    if abs(y1 - y0) < 1e-12:
        return float(t[k])
    return float(t[k - 1] + (target - y0) * (t[k] - t[k - 1]) / (y1 - y0))


def auto_tune_pid(plant_tf: ct.TransferFunction, method: str = "ZN") -> tuple[float, float, float]:
    """Computes validated PID gains (Kp, Ki, Kd) for unstable, self-regulating FOPDT, and integrating plants."""
    plant_min = ct.minreal(plant_tf, tol=1e-7, verbose=False)
    poles = np.asarray(ct.poles(plant_min), dtype=complex)
    num_l, den_l = ct.tfdata(plant_min)
    num = np.atleast_1d(np.squeeze(num_l)).astype(float)
    den = np.atleast_1d(np.squeeze(den_l)).astype(float)

    has_rhp_pole = len(poles) > 0 and np.any(np.real(poles) > 1e-5)

    # 1. Exact Algebraic Pole-Placement for 2nd-Order All-Pole Unstable or Pure Double-Integrator Plants
    if len(den) == 3 and len(num) == 1 and abs(den[0]) > 1e-12 and abs(num[-1]) > 1e-12:
        a1 = den[1] / den[0]
        a0 = den[2] / den[0]
        b0 = num[-1] / den[0]
        if has_rhp_pole or (abs(a1) < 1e-6 and abs(a0) < 1e-6):
            if method == "IMC":
                # Bandwidth scaled to unstable pole magnitude for smooth, well-damped transient response
                p0 = max(4.5, float(np.sqrt(abs(a0))) * 1.45)
                p_slow = 0.35 * p0
                # Characteristic polynomial: (s + p0)^2 * (s + p_slow)
                c2 = 2.0 * p0 + p_slow
                c1 = p0**2 + 2.0 * p0 * p_slow
                c0 = (p0**2) * p_slow
            else:
                c2, c1, c0 = 13.0, 72.0, 160.0
            kd = round(float((c2 - a1) / b0), 3)
            kp = round(float((c1 - a0) / b0), 3)
            ki = round(float(c0 / b0), 3)
            return kp, ki, kd

    # 1b. Stabilizing search for higher-order or zero-containing open-loop unstable plants
    if has_rhp_pole:
        best_gains = (15.0, 10.0, 12.0)
        found = False
        # Try positive and negative gain orientations, plus mixed-sign integral for RHP-zero plants
        base_patterns = (
            [(8.0, 4.0, 6.0), (-8.0, -4.0, -6.0), (-5.0, 1.0, -2.0), (5.0, -1.0, 2.0)]
            if method == "IMC"
            else [(12.0, 8.0, 9.0), (-12.0, -8.0, -9.0), (-6.0, 1.5, -2.5), (6.0, -1.5, 2.5)]
        )
        for bkp, bki, bkd in base_patterns:
            for scale in [0.5, 1.0, 2.5, 6.0, 15.0, 40.0]:
                cand = (round(bkp * scale, 3), round(bki * scale, 3), round(bkd * scale, 3))
                c_tf = ct.tf([cand[2], cand[0], cand[1]], [1.0, 0.0])
                cl_p = ct.poles(ct.feedback(ct.series(c_tf, plant_min), 1))
                if len(cl_p) > 0 and np.all(np.real(cl_p) < -0.1):
                    best_gains = cand
                    found = True
                    break
            if found:
                break
        return best_gains

    # 2. Self-Regulating Stable Type-0 Plants -> First-Crossing Two-Point FOPDT (t_28.3, t_63.2) Identification
    is_stable_type0 = (
        len(poles) > 0
        and np.all(np.real(poles) < -1e-5)
        and abs(den[-1]) > 1e-9
    )
    if is_stable_type0:
        k_dc = float(num[-1] / den[-1])
        if abs(k_dc) > 1e-6:
            slowest_p = min(abs(float(np.real(p))) for p in poles)
            t_horizon = float(np.clip(10.0 / slowest_p, 5.0, 120.0))
            t_grid = np.linspace(0.0, t_horizon, 4000)
            y_grid = np.squeeze(ct.step_response(plant_min, T=t_grid).outputs) / k_dc

            t_283 = _first_crossing_time(t_grid, y_grid, 0.283)
            t_632 = _first_crossing_time(t_grid, y_grid, 0.632)
            tau_est = max(1.5 * (t_632 - t_283), 0.05)
            theta_est = max(t_632 - tau_est, 0.05 * tau_est)

            k_sign = 1.0 if k_dc > 0.0 else -1.0
            k_abs = abs(k_dc)
            if method == "ZN":
                kp = k_sign * (1.2 * tau_est) / (k_abs * theta_est)
                ti = 2.0 * theta_est
                td = 0.5 * theta_est
            else:
                lam = max(0.6 * tau_est, 1.5 * theta_est, 0.1)
                kp = k_sign * (tau_est + 0.5 * theta_est) / (k_abs * (lam + 0.5 * theta_est))
                ti = tau_est + 0.5 * theta_est
                td = (tau_est * theta_est) / (2.0 * tau_est + theta_est)

            kp_f, ki_f, kd_f = round(float(kp), 3), round(float(kp / ti), 3), round(float(kp * td), 3)
            # Verify stability (handles non-minimum-phase zeros); fallback to conservative IMC if ZN destabilizes
            c_chk = ct.tf([kd_f, kp_f, ki_f], [1.0, 0.0])
            cl_chk = ct.poles(ct.feedback(ct.series(c_chk, plant_min), 1))
            if len(cl_chk) > 0 and np.any(np.real(cl_chk) >= -1e-4) and method == "ZN":
                return auto_tune_pid(plant_tf, method="IMC")
            return kp_f, ki_f, kd_f

    # 3. Ultimate Gain / Frequency Method (Ziegler-Nichols Method 2: K_cr & P_cr = 2*pi / w_cr)
    # NOTE: ct.margin returns (gm, pm, wcg=phase_crossover_wcr, wcp=gain_crossover)
    gm, _, wcg, _ = ct.margin(plant_min)
    if not np.isnan(gm) and not np.isinf(gm) and gm > 0 and not np.isnan(wcg) and wcg > 1e-4:
        ku = float(gm)
        tu = float(2.0 * np.pi / wcg)
        if method == "ZN":
            kp = 0.6 * ku
            ti = 0.5 * tu
            td = 0.125 * tu
        else:
            kp = 0.45 * ku
            ti = 2.2 * tu
            td = tu / 6.3
        return round(kp, 3), round(kp / ti, 3), round(kp * td, 3)

    return (3.0, 1.0, 0.8) if method == "ZN" else (2.0, 0.5, 0.6)


def compute_ziegler_nichols_details(plant_tf: ct.TransferFunction) -> dict:
    """
    Computes full Ziegler-Nichols tuning diagnostics (Method 1 S-Curve L, T or Method 2 Ultimate Gain K_cr, P_cr)
    and returns complete Table 10-1 / Table 10-2 rows for P, PI, and PID controllers.
    """
    plant_min = ct.minreal(plant_tf, tol=1e-7, verbose=False)
    poles = np.asarray(ct.poles(plant_min), dtype=complex)
    num_l, den_l = ct.tfdata(plant_min)
    num = np.atleast_1d(np.squeeze(num_l)).astype(float)
    den = np.atleast_1d(np.squeeze(den_l)).astype(float)

    has_rhp_pole = len(poles) > 0 and np.any(np.real(poles) > 1e-5)

    # Check Method 2 (Ultimate Gain K_cr & Critical Period P_cr) whenever phase crosses -180 deg
    gm, _, w_cr, _ = ct.margin(plant_min)
    has_method2 = (
        not has_rhp_pole
        and gm is not None
        and not np.isnan(gm)
        and not np.isinf(gm)
        and gm > 0
        and w_cr is not None
        and not np.isnan(w_cr)
        and w_cr > 1e-4
    )

    is_stable_type0 = (
        len(poles) > 0
        and np.all(np.real(poles) < -1e-5)
        and abs(den[-1]) > 1e-9
    )

    # Prefer Method 2 when plant has an integrator (Type >= 1) or crosses jw-axis and isn't a pure Type-0 S-curve;
    # Prefer Method 1 for self-regulating Type-0 plants with S-shaped open-loop response.
    if has_method2 and not is_stable_type0:
        k_cr = float(gm)
        wcr_f = float(w_cr)
        p_cr = float(2.0 * np.pi / wcr_f)
        rows = [
            {
                "Type": "P",
                "Kp": round(0.5 * k_cr, 4),
                "Ti": np.inf,
                "Td": 0.0,
                "Ki": 0.0,
                "Kd": 0.0,
            },
            {
                "Type": "PI",
                "Kp": round(0.45 * k_cr, 4),
                "Ti": round(p_cr / 1.2, 4),
                "Td": 0.0,
                "Ki": round((0.45 * k_cr) / (p_cr / 1.2), 4),
                "Kd": 0.0,
            },
            {
                "Type": "PID",
                "Kp": round(0.6 * k_cr, 4),
                "Ti": round(0.5 * p_cr, 4),
                "Td": round(0.125 * p_cr, 5),
                "Ki": round((0.6 * k_cr) / (0.5 * p_cr), 4),
                "Kd": round((0.6 * k_cr) * (0.125 * p_cr), 4),
            },
        ]
        return {
            "method_code": "method2",
            "K_cr": k_cr,
            "w_cr": wcr_f,
            "P_cr": p_cr,
            "L": None,
            "T": None,
            "K_dc": None,
            "double_zero_a": 4.0 / p_cr,
            "k_rl_pid": 0.075 * k_cr * p_cr,
            "table": rows,
        }

    if is_stable_type0:
        k_dc = float(num[-1] / den[-1])
        if abs(k_dc) > 1e-6:
            slowest_p = min(abs(float(np.real(p))) for p in poles)
            t_horizon = float(np.clip(10.0 / slowest_p, 5.0, 120.0))
            t_grid = np.linspace(0.0, t_horizon, 4000)
            y_grid = np.squeeze(ct.step_response(plant_min, T=t_grid).outputs) / k_dc

            t_283 = _first_crossing_time(t_grid, y_grid, 0.283)
            t_632 = _first_crossing_time(t_grid, y_grid, 0.632)
            T_est = max(1.5 * (t_632 - t_283), 0.05)
            L_est = max(t_632 - T_est, 0.05 * T_est)
            k_sign = 1.0 if k_dc > 0.0 else -1.0
            k_abs = abs(k_dc)

            kp_p = k_sign * (T_est / (k_abs * L_est))
            kp_pi = k_sign * (0.9 * T_est / (k_abs * L_est))
            ti_pi = L_est / 0.3
            kp_pid = k_sign * (1.2 * T_est / (k_abs * L_est))
            ti_pid = 2.0 * L_est
            td_pid = 0.5 * L_est

            rows = [
                {"Type": "P", "Kp": round(kp_p, 4), "Ti": np.inf, "Td": 0.0, "Ki": 0.0, "Kd": 0.0},
                {"Type": "PI", "Kp": round(kp_pi, 4), "Ti": round(ti_pi, 4), "Td": 0.0, "Ki": round(kp_pi / ti_pi, 4), "Kd": 0.0},
                {"Type": "PID", "Kp": round(kp_pid, 4), "Ti": round(ti_pid, 4), "Td": round(td_pid, 5), "Ki": round(kp_pid / ti_pid, 4), "Kd": round(kp_pid * td_pid, 4)},
            ]
            res = {
                "method_code": "method1",
                "K_cr": float(gm) if has_method2 else None,
                "w_cr": float(w_cr) if has_method2 else None,
                "P_cr": float(2.0 * np.pi / float(w_cr)) if has_method2 else None,
                "L": L_est,
                "T": T_est,
                "K_dc": k_dc,
                "double_zero_a": 1.0 / L_est,
                "k_rl_pid": kp_pid * td_pid,
                "table": rows,
            }
            return res

    # Fallback (open-loop unstable / double integrator -> pole placement)
    kp, ki, kd = auto_tune_pid(plant_tf, method="ZN")
    ti = (kp / ki) if abs(ki) > 1e-9 else np.inf
    td = (kd / kp) if abs(kp) > 1e-9 else 0.0
    return {
        "method_code": "pole_placement",
        "K_cr": None,
        "w_cr": None,
        "P_cr": None,
        "L": None,
        "T": None,
        "K_dc": None,
        "double_zero_a": None,
        "k_rl_pid": kd,
        "table": [
            {"Type": "PID", "Kp": round(kp, 4), "Ti": round(ti, 4) if not np.isinf(ti) else np.inf, "Td": round(td, 5), "Ki": round(ki, 4), "Kd": round(kd, 4)}
        ],
    }


def describe_active_controller_guide(
    ctrl_key: str,
    ctrl_params: dict,
    ctrl_data: dict,
    effective_k: float,
    context: str = "general",
    lang: str = "en",
) -> str:
    """
    Produces a clear, plain-language student explanation of the currently active controller
    (its exact numerical parameters, added poles/zeros, and how it shapes the active plot/view).
    """
    k_str = f"{effective_k:.4g}"
    if ctrl_key == "P":
        if lang == "en":
            base = f"**Active Controller — P (Proportional, $K = {k_str}$):** Multiplies the error by a constant gain without adding any new poles or zeros."
            ctx_map = {
                "root_locus": "It cannot change the shape of the Root Locus branches — it only slides the closed-loop stars (`★`) along the plant's original paths.",
                "frequency": f"Shifts the Bode/Nichols magnitude curve vertically by `{20*np.log10(max(effective_k, 1e-12)):+.1f} dB` without changing the open-loop phase curve.",
                "time": "Raising $K$ speeds up the response and shrinks Type-0 step error, but too much $K$ increases overshoot `%OS`, actuator demand $u(t)$, and can cause instability.",
                "stability": "Changing $K$ adjusts the characteristic polynomial coefficients directly; keep $K$ inside the Critical Gain Range to keep all poles in LHP.",
            }
        else:
            base = f"**Aktif Denetleyici — P (Oransal, $K = {k_str}$):** Sisteme yeni kutup veya sıfır eklemeden hatayı sabit bir kazançla çarpar."
            ctx_map = {
                "root_locus": "Kök yer eğrisinin şeklini değiştirmez — yalnızca kapalı çevrim yıldızlarını (`★`) mevcut dallar üzerinde kaydırır.",
                "frequency": f"Açık çevrim fazını değiştirmeden Bode/Nichols genlik eğrisini dikeyde `{20*np.log10(max(effective_k, 1e-12)):+.1f} dB` kaydırır.",
                "time": "$K$ arttıkça tepki hızlanır ve Tip-0 hatası azalır; ancak çok yüksek $K$ aşımı (`%OS`) ve eyleyici talebini büyütür, sistemi kararsızlaştırabilir.",
                "stability": "$K$ doğrudan karakteristik denklemin katsayılarını değiştirir; kararlılık için $K$ Kritik Kazanç Aralığında kalmalıdır.",
            }
    elif ctrl_key == "PI":
        zi = float(ctrl_params.get("zi", 2.0))
        kp_eq, ki_eq = effective_k, effective_k * zi
        if lang == "en":
            base = (
                f"**Active Controller — PI ($K = {k_str}$, zero $z_i = {zi:g}$ → $K_p = {kp_eq:.3g}$, $K_i = {ki_eq:.3g}$):** "
                f"Adds an **integrator pole at $s = 0$** (raises System Type by `+1` to force steady-state step error to `0%`) and a **LHP zero at $s = -{zi:g}$** to moderate phase lag."
            )
            ctx_map = {
                "root_locus": f"The extra pole at `s = 0` pulls branches rightward (less damping / more oscillation at high $K$), while the zero at `s = -{zi:g}` partially cancels that lag. Moving $z_i$ closer to `0` preserves transient damping better.",
                "frequency": f"Adds infinite DC gain (`-20 dB/dec` slope at low $\\omega$) to kill steady-state error, at the cost of extra phase lag below $\\omega \\approx {zi:g}$ rad/s (which lowers `PM` if $z_i$ is too close to $\\omega_{{gc}}$).",
                "time": "Integral action eliminates steady-state step error (`0%`) and rejects constant load disturbances, though it can add overshoot and cause integrator windup when saturated.",
                "stability": "Adds one extra closed-loop pole (increasing polynomial degree by +1). Too high $K$ or large $z_i$ pushes complex poles close to the $j\\omega$-axis.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — PI ($K = {k_str}$, sıfır $z_i = {zi:g}$ → $K_p = {kp_eq:.3g}$, $K_i = {ki_eq:.3g}$):** "
                f"Orijine bir **integratör kutbu ($s = 0$)** ekleyerek Sistem Tipini `+1` artırır (kalıcı hal basamak hatasını `%0` yapar) ve faz gecikmesini dengelemek için $s = -{zi:g}$ noktasına bir sıfır yerleştirir."
            )
            ctx_map = {
                "root_locus": f"Orijindeki ek kutup dalları sağa doğru çeker (yüksek $K$'de daha fazla salınım); `s = -{zi:g}` sıfırı bu etkiyi hafifletir. $z_i$ orijine yaklaştıkça sönüm daha iyi korunur.",
                "frequency": f"Düşük frekansta sonsuz kazanç sağlayarak hatayı sıfırlar; ancak $\\omega \\approx {zi:g}$ rad/s altında faz gecikmesi eklediği için Faz Payını (`PM`) düşürebilir.",
                "time": "İntegral etki kalıcı hal basamak hatasını ve sabit bozucuları tamamen sıfırlar; ancak aşımı artırabilir ve doyumda integral şişmesine (windup) yol açabilir.",
                "stability": "Karakteristik denklem derecesini +1 artırır. Çok yüksek $K$ veya büyük $z_i$ kutupları $j\\omega$ eksenine yaklaştırır.",
            }
    elif ctrl_key == "Lag":
        zl = float(ctrl_params.get("z_lag", 1.0))
        pl = float(ctrl_params.get("p_lag", 0.1))
        beta = zl / max(pl, 1e-9)
        if lang == "en":
            base = (
                f"**Active Controller — Lag Compensator ($K = {k_str}$, zero $z = {zl:g}$, pole $p = {pl:g}$, ratio $\\beta = z/p = {beta:.2f}$):** "
                f"Places a closely spaced pole-zero pair near the origin (`p = -{pl:g}`, `z = -{zl:g}`) to multiply low-frequency gain by **{beta:.2f}×** and shrink steady-state error without needing a pure integrator."
            )
            ctx_map = {
                "root_locus": f"Because `p = -{pl:g}` and `z = -{zl:g}` sit close together near the origin, the original Root Locus transient shape stays nearly intact while steady-state error drops by ~`{beta:.1f}×`.",
                "frequency": f"Boosts low-frequency gain by `+{20*np.log10(max(beta, 1e-9)):.1f} dB` below $\\omega = {zl:g}$ rad/s (or attenuates high frequencies to improve `PM` by lowering $\\omega_{{gc}}$).",
                "time": f"Dramatically reduces steady-state tracking error by a factor of ~`{beta:.1f}`, with only a mild slow tail added to settling time.",
                "stability": "Maintains almost the same dominant stability boundary as the uncompensated plant when the pole-zero dipole is placed well below $\\omega_n$.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — Lag (Gecikmeli) Kompanzatör ($K = {k_str}$, sıfır $z = {zl:g}$, kutup $p = {pl:g}$, oran $\\beta = z/p = {beta:.2f}$):** "
                f"Orijine yakın bir kutup-sıfır çifti ekleyerek düşük frekans kazancını **{beta:.2f} kat** artırır ve kalıcı hal hatasını düşürür."
            )
            ctx_map = {
                "root_locus": f"`p = -{pl:g}` ve `z = -{zl:g}` orijine yakın olduğu için kök yer eğrisinin geçici hal şeklini neredeyse bozmadan hatayı ~`{beta:.1f}` kat azaltır.",
                "frequency": f"$\\omega = {zl:g}$ rad/s altında kazancı `+{20*np.log10(max(beta, 1e-9)):.1f} dB` yükseltir (veya $\\omega_{{gc}}$'yi düşürerek Faz Payını iyileştirir).",
                "time": f"Kalıcı hal takip hatasını yaklaşık `{beta:.1f}` kat azaltır; yerleşme süresine yalnızca hafif bir yavaş kuyruk ekler.",
                "stability": "Kutup-sıfır çifti orijine yakın tutulduğu sürece sistemin temel kararlılık yapısını korur.",
            }
    elif ctrl_key == "PD":
        zd = float(ctrl_params.get("zd", 4.0))
        if lang == "en":
            base = (
                f"**Active Controller — PD (Proportional-Derivative, $K = {k_str}$, zero $z_d = {zd:g}$ → $K_p = {effective_k*zd:.3g}$, $K_d = {k_str}$):** "
                f"Adds a **LHP zero at $s = -{zd:g}$** that anticipates error rate of change, adding strong damping and positive phase lead."
            )
            ctx_map = {
                "root_locus": f"The zero at `s = -{zd:g}` pulls Root Locus branches **leftward** into the stable LHP, enabling higher speed ($t_s \\downarrow$) and lower overshoot (`%OS ↓`), and can stabilize open-loop unstable plants.",
                "frequency": f"Adds up to `+90°` of positive phase lead above $\\omega = {zd:g}$ rad/s (strongly boosting `PM` and `BW`), though high-frequency gain rises (`+20 dB/dec`) so sensor noise is amplified.",
                "time": "Greatly cuts overshoot and settling time, but does NOT add an integrator (so Type-0 steady-state error remains non-zero) and creates sharp initial actuator spikes.",
                "stability": "Strengthens damping terms in the characteristic polynomial, widening the stable gain range.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — PD (Oransal-Türevsel, $K = {k_str}$, sıfır $z_d = {zd:g}$ → $K_p = {effective_k*zd:.3g}$, $K_d = {k_str}$):** "
                f"$s = -{zd:g}$ noktasına bir **sol yarı düzlem sıfırı** ekleyerek hatanın değişim hızını öngörür, güçlü sönümleme ve faz avansı sağlar."
            )
            ctx_map = {
                "root_locus": f"`s = -{zd:g}` sıfırı dalları **sol yarı düzleme doğru büker**; aşımı azaltır, yerleşmeyi hızlandırır ve kararsız sistemleri kararlı yapabilir.",
                "frequency": f"$\\omega = {zd:g}$ rad/s üzerinde `+90°`'ye kadar faz avansı ekleyerek `PM` ve `BG`'yi artırır; ancak yüksek frekans gürültüsünü yükseltebilir.",
                "time": "Aşımı ve yerleşme süresini belirgin biçimde düşürür; ancak integratör içermediği için Tip-0 kalıcı hal hatasını sıfırlamaz ve başta yüksek eyleyici piki oluşturabilir.",
                "stability": "Karakteristik denklemde sönümleme katsayılarını güçlendirerek kararlı kazanç aralığını genişletir.",
            }
    elif ctrl_key == "Lead":
        zl = float(ctrl_params.get("z_lead", 2.0))
        pl = float(ctrl_params.get("p_lead", 18.0))
        wm = float(np.sqrt(zl * pl))
        phi_max = float(np.rad2deg(np.arcsin(np.clip((pl - zl) / max(pl + zl, 1e-9), -1.0, 1.0))))
        if lang == "en":
            base = (
                f"**Active Controller — Lead Compensator ($K = {k_str}$, zero $z = {zl:g}$, pole $p = {pl:g}$):** "
                f"Adds a practical filtered derivative (`z = -{zl:g}` closer to origin than `p = -{pl:g}`), injecting up to **`+{phi_max:.1f}°`** peak phase lead centered at $\\omega_m = {wm:.2f}$ rad/s."
            )
            ctx_map = {
                "root_locus": f"Pulls the Root Locus branches **leftward** (just like PD) to increase damping and speed, while the far pole at `s = -{pl:g}` keeps the compensator physically realizable and noise-bounded.",
                "frequency": f"Lifts phase by up to `+{phi_max:.1f}°` around $\\omega_m = {wm:.2f}$ rad/s — place $\\omega_m$ near $\\omega_{{gc}}$ for maximum Phase Margin (`PM`) and Bandwidth (`BW`) boost!",
                "time": "Speeds up rise/settling time and lowers `%OS` with much cleaner actuator effort $u(t)$ than an ideal PD controller.",
                "stability": "Increases phase margin and shifts closed-loop poles deeper into the stable Left-Half Plane.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — Lead (Avanslı) Kompanzatör ($K = {k_str}$, sıfır $z = {zl:g}$, kutup $p = {pl:g}$):** "
                f"Gerçeklenebilir filtreli türev etkisi sağlar (`z = -{zl:g}`, `p = -{pl:g}`) ve $\\omega_m = {wm:.2f}$ rad/s merkezinde **`+{phi_max:.1f}°`** tepe faz avansı ekler."
            )
            ctx_map = {
                "root_locus": f"Tıpkı PD gibi dalları **sola bükerek** hızı ve sönümü artırır; `s = -{pl:g}` kutbu ise yüksek frekans gürültüsünü sınırlar.",
                "frequency": f"$\\omega_m = {wm:.2f}$ rad/s civarında fazı `+{phi_max:.1f}°`'ye kadar yükselterek `PM` ve `BG`'yi güçlendirir.",
                "time": "Yükselme/yerleşme süresini kısaltır, aşımı düşürür ve ideal PD'ye göre çok daha temiz bir eyleyici sinyali $u(t)$ üretir.",
                "stability": "Faz payını artırarak kapalı çevrim kutuplarını sol yarı düzlemde daha kararlı konuma taşır.",
            }
    elif ctrl_key == "PID_RL":
        z1 = float(ctrl_params.get("z1", 1.5))
        z2 = float(ctrl_params.get("z2", 4.0))
        kp_eq, ki_eq, kd_eq = effective_k * (z1 + z2), effective_k * z1 * z2, effective_k
        if lang == "en":
            base = (
                f"**Active Controller — PID (Root Locus Form: $K = {k_str}$, $z_1 = {z1:g}$, $z_2 = {z2:g}$ → $K_p = {kp_eq:.3g}$, $K_i = {ki_eq:.3g}$, $K_d = {kd_eq:.3g}$):** "
                f"Combines an **origin pole $s = 0$** (zero steady-state step error) with **two LHP zeros (`-{z1:g}`, `-{z2:g}`)** for fast, damped transient shaping."
            )
            ctx_map = {
                "root_locus": f"Zero `-{z1:g}` (near origin) handles PI steady-state accuracy while zero `-{z2:g}` pulls the branches leftward like PD to hit your target `%OS` and speed.",
                "frequency": "Provides infinite DC gain (zero step error) at low frequencies AND positive phase lead at mid/high frequencies to preserve Phase Margin (`PM`).",
                "time": "Delivers both **0% steady-state step error** (from I) and **fast, low-overshoot transient response** (from P + D).",
                "stability": "Balances the destabilizing lag of the integrator pole with two stabilizing LHP zeros.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — PID (Kök Yer Eğrisi Formu: $K = {k_str}$, $z_1 = {z1:g}$, $z_2 = {z2:g}$ → $K_p = {kp_eq:.3g}$, $K_i = {ki_eq:.3g}$, $K_d = {kd_eq:.3g}$):** "
                f"Orijinde bir kutup ($s=0$) ile iki sol yarı düzlem sıfırını (`-{z1:g}`, `-{z2:g}`) birleştirir."
            )
            ctx_map = {
                "root_locus": f"Orijine yakın sıfır (`-{z1:g}`) PI hassasiyetini, diğer sıfır (`-{z2:g}`) ise PD gibi dalları sola çekerek hızlı/sönümlü tepkiyi sağlar.",
                "frequency": "Düşük frekansta sonsuz kazanç (sıfır hata), orta/yüksek frekansta ise faz avansı sağlayarak `PM`'yi korur.",
                "time": "Hem **%0 kalıcı hal basamak hatası** (I etkisi) hem de **hızlı ve düşük aşımlı geçici tepki** (P + D etkisi) sunar.",
                "stability": "İntegratör kutbunun gecikmesini iki kararlı sıfır ile dengeler.",
            }
    elif ctrl_key == "PID_IND":
        kp = float(ctrl_data.get("kp", ctrl_params.get("kp", 0.0)))
        ki = float(ctrl_data.get("ki", ctrl_params.get("ki", 0.0)))
        kd = float(ctrl_data.get("kd", ctrl_params.get("kd", 0.0)))
        if lang == "en":
            base = (
                f"**Active Controller — Industrial PID ($K_p = {kp:.3g}$, $K_i = {ki:.3g}$, $K_d = {kd:.3g}$):** "
                "**P** drives speed, **I** eliminates steady-state error & constant disturbances, and **D** (filtered) suppresses overshoot and adds phase margin."
            )
            ctx_map = {
                "root_locus": "Places an integrator pole at `s = 0` and two zeros determined by $K_d s^2 + K_p s + K_i = 0$ to reshape the closed-loop trajectory.",
                "frequency": "High gain at low $\\omega$ (from $K_i/s$) eliminates tracking error while derivative phase lead ($K_d s$) boosts `PM` and `BW` near crossover.",
                "time": "Use the Ziegler-Nichols / IMC Auto-Tune buttons or adjust $K_p$ (speed), $K_i$ (zero error), and $K_d$ (less `%OS`) directly.",
                "stability": "All three terms directly shape the characteristic polynomial; watch for integrator windup if actuator hits its hardware limit.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — Endüstriyel PID ($K_p = {kp:.3g}$, $K_i = {ki:.3g}$, $K_d = {kd:.3g}$):** "
                "**P** hızı artırır, **I** kalıcı hal hatasını ve sabit bozucuları sıfırlar, filtreli **D** ise aşımı azaltıp faz payını yükseltir."
            )
            ctx_map = {
                "root_locus": "Orijine bir integratör kutbu ve $K_d s^2 + K_p s + K_i = 0$ köklerine iki sıfır yerleştirerek eğriyi şekillendirir.",
                "frequency": "Düşük frekansta yüksek kazanç ($K_i/s$) ile hatayı sıfırlarken, türev terimi ($K_d s$) geçiş frekansında `PM` ve `BG`'yi yükseltir.",
                "time": "ZN / IMC otomatik ayar butonlarını kullanabilir veya $K_p$ (hız), $K_i$ (sıfır hata), $K_d$ (düşük aşım) katsayılarını elle ince ayarlayabilirsiniz.",
                "stability": "Üç terim birlikte karakteristik denklemi belirler; eyleyici doyuma girerse Anti-Windup'ı açmayı unutmayın.",
            }
    else:  # LagLead
        z_lag = float(ctrl_params.get("z_lag", 0.8))
        p_lag = float(ctrl_params.get("p_lag", 0.08))
        z_lead = float(ctrl_params.get("z_lead", 2.5))
        p_lead = float(ctrl_params.get("p_lead", 18.0))
        beta = z_lag / max(p_lag, 1e-9)
        if lang == "en":
            base = (
                f"**Active Controller — Lag-Lead ($K = {k_str}$ | Lag: $z={z_lag:g}, p={p_lag:g}$ [$\\beta={beta:.1f}\\times$] | Lead: $z={z_lead:g}, p={p_lead:g}$):** "
                "Combines the best of both worlds — **Lead** speeds up transient response & adds phase margin while **Lag** slashes steady-state error."
            )
            ctx_map = {
                "root_locus": f"The Lead pair (`-{z_lead:g}`, `-{p_lead:g}`) bends branches leftward for fast damping, while the Lag dipole (`-{z_lag:g}`, `-{p_lag:g}`) near the origin cuts steady-state error by ~`{beta:.1f}×`.",
                "frequency": "Boosts low-frequency gain (Lag section) for accuracy AND lifts phase near crossover (Lead section) for high `PM` and `BW`.",
                "time": "Simultaneously improves transient speed/overshoot AND steady-state tracking accuracy with passive-realizable RC dynamics.",
                "stability": "Provides strong stability margins across both low-frequency and crossover bands.",
            }
        else:
            base = (
                f"**Aktif Denetleyici — Lag-Lead ($K = {k_str}$ | Lag: $z={z_lag:g}, p={p_lag:g}$ [$\\beta={beta:.1f}\\times$] | Lead: $z={z_lead:g}, p={p_lead:g}$):** "
                "İki dünyanın en iyisini birleştirir — **Lead** geçici tepkiyi hızlandırıp faz payını artırırken, **Lag** kalıcı hal hatasını düşürür."
            )
            ctx_map = {
                "root_locus": f"Lead çifti (`-{z_lead:g}`, `-{p_lead:g}`) dalları sola çekerek hız ve sönüm kazandırır; orijine yakın Lag çifti ise hatayı ~`{beta:.1f}` kat azaltır.",
                "frequency": "Düşük frekansta kazancı (Lag), geçiş frekansında ise faz payı ve bant genişliğini (Lead) aynı anda iyileştirir.",
                "time": "Hem geçici hal performansını (`%OS`, $t_s$) hem de kalıcı hal doğruluğunu tek devrede iyileştirir.",
                "stability": "Hem düşük frekans hem geçiş bölgesinde güçlü kararlılık payı sağlar.",
            }

    extra = ctx_map.get(context, ctx_map["time"])
    return f"{base} {extra}"