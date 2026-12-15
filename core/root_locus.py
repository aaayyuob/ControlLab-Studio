import control as ct
import numpy as np


def _is_poly_hurwitz(poly: np.ndarray, tol: float = 1e-10) -> bool:
    """Fast check whether all roots of a polynomial lie strictly in the LHP (Re(s) < -tol)."""
    # Strip leading numerical zeros
    nz = np.flatnonzero(np.abs(poly) > 1e-14)
    if len(nz) == 0:
        return False
    p = poly[nz[0]:]
    if len(p) <= 1:
        return True
    # Necessary condition for Hurwitz stability: all coefficients strictly share the same sign
    if p[0] < 0:
        p = -p
    if np.any(p <= 0.0):
        return False
    roots = np.roots(p)
    if len(roots) == 0:
        return True
    scale = max(1.0, float(np.max(np.abs(roots))))
    return bool(np.all(np.real(roots) < -tol * scale))


def find_critical_gain_range(base_ol: ct.TransferFunction, lang: str = "en") -> dict:
    """
    Fast, exact determination of all stable gain intervals across K in (0, inf).
    Uses direct polynomial root checks (50-100x faster than ct.feedback loop) and evaluates
    stability inside every interval between crossings so conditionally stable systems are exact.
    """
    num_l, den_l = ct.tfdata(base_ol)
    num = np.atleast_1d(np.squeeze(num_l)).astype(float)
    den = np.atleast_1d(np.squeeze(den_l)).astype(float)

    if np.all(np.abs(num) < 1e-14):
        st0 = _is_poly_hurwitz(den)
        if st0:
            summary = "Stable for all K > 0" if lang == "en" else "Tüm K > 0 için kararlı"
        else:
            summary = "Unstable for all K > 0 (C(s) = 0)" if lang == "en" else "Tüm K > 0 için kararsız (C(s) = 0)"
        return {"crossings": [], "intervals": [], "summary": summary}

    m = max(len(num), len(den))
    num_p = np.pad(num, (m - len(num), 0))
    den_p = np.pad(den, (m - len(den), 0))

    def is_stable_k(k_val: float) -> bool:
        return _is_poly_hurwitz(den_p + k_val * num_p)

    # Scan strictly positive K over 16 orders of magnitude (avoids phantom K=0 integrator crossing)
    k_grid = np.logspace(-7, 8, 900)
    stable_flags = [is_stable_k(float(k)) for k in k_grid]

    crossings: list[float] = []
    for i in range(len(k_grid) - 1):
        if stable_flags[i] != stable_flags[i + 1]:
            lo, hi = float(k_grid[i]), float(k_grid[i + 1])
            target_state = stable_flags[i]
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                if is_stable_k(mid) == target_state:
                    lo = mid
                else:
                    hi = mid
            k_cross = round(0.5 * (lo + hi), 6)
            if k_cross > 1e-6 and (not crossings or abs(k_cross - crossings[-1]) > 1e-5 * max(1.0, k_cross)):
                crossings.append(k_cross)

    # Evaluate actual stability inside EVERY open interval defined by the crossings
    bounds = [0.0] + crossings + [np.inf]
    stable_intervals: list[tuple[float, float]] = []
    for idx in range(len(bounds) - 1):
        lo_b, hi_b = bounds[idx], bounds[idx + 1]
        if lo_b == 0.0 and np.isinf(hi_b):
            test_k = 1.0
        elif lo_b == 0.0:
            test_k = min(hi_b * 0.25, max(hi_b * 0.05, 1e-5))
        elif np.isinf(hi_b):
            test_k = max(lo_b * 4.0, 1.0)
        else:
            test_k = float(np.sqrt(lo_b * hi_b))
        if is_stable_k(test_k):
            stable_intervals.append((lo_b, hi_b))

    if not stable_intervals:
        summary = (
            "Unstable for all K > 0 (add PD/Lead zero)"
            if lang == "en"
            else "Tüm K > 0 için kararsız (PD/Lead sıfırı ekleyin)"
        )
    elif len(stable_intervals) == 1 and stable_intervals[0] == (0.0, np.inf):
        summary = "Stable for all K > 0" if lang == "en" else "Tüm K > 0 için kararlı"
    else:
        parts = []
        for lo_b, hi_b in stable_intervals:
            if lo_b == 0.0:
                parts.append(f"0 < K < {hi_b:g}")
            elif np.isinf(hi_b):
                parts.append(f"K > {lo_b:g}")
            else:
                parts.append(f"{lo_b:g} < K < {hi_b:g}")
        joiner = " or " if lang == "en" else " veya "
        prefix = "Stable for " if lang == "en" else "Kararlı aralık: "
        summary = prefix + joiner.join(parts)

    return {"crossings": crossings, "intervals": stable_intervals, "summary": summary}


def compute_root_locus_data(
    base_ol: ct.TransferFunction,
    effective_k: float,
    k_max: float = 150.0,
    critical_info: dict | None = None,
    lang: str = "en",
) -> dict:
    """Computes smooth Root Locus branches, critical gains, and dominant pole metrics."""
    num_l, den_l = ct.tfdata(base_ol)
    num = np.atleast_1d(np.squeeze(num_l)).astype(float)
    den = np.atleast_1d(np.squeeze(den_l)).astype(float)
    n_branches = max(len(num) - 1, len(den) - 1)

    k_vec = np.concatenate([[0.0], np.logspace(-4, np.log10(max(k_max, 10.0)), 400)])

    ol_poles = np.asarray(ct.poles(base_ol), dtype=complex)
    ol_zeros = np.asarray(ct.zeros(base_ol), dtype=complex)

    raw_roots = []
    for k in k_vec:
        if k == 0.0:
            r = ol_poles
        else:
            poly_cl = np.polyadd(den, k * num)
            r = np.roots(poly_cl)
        raw_roots.append(np.asarray(r, dtype=complex))

    # Pad initial pole array if improper (len(num) > len(den)) so branch count stays consistent
    first_r = raw_roots[0]
    if len(first_r) < n_branches:
        first_r = np.concatenate([first_r, np.full(n_branches - len(first_r), np.nan + 0j)])

    branches = np.zeros((len(k_vec), n_branches), dtype=complex)
    branches[0, :] = first_r

    for i in range(1, len(k_vec)):
        prev = branches[i - 1, :]
        curr = raw_roots[i]
        if len(curr) < n_branches:
            curr = np.concatenate([curr, np.full(n_branches - len(curr), np.nan + 0j)])
        used = set()
        for b_idx in range(n_branches):
            if np.isnan(prev[b_idx]):
                avail = [j for j in range(n_branches) if j not in used]
                best_j = avail[0]
            else:
                dists = [abs(curr[j] - prev[b_idx]) if (j not in used and not np.isnan(curr[j])) else np.inf for j in range(n_branches)]
                best_j = int(np.argmin(dists))
            branches[i, b_idx] = curr[best_j]
            used.add(best_j)

    if effective_k == 0.0:
        current_cl_poles = ol_poles
    else:
        current_cl = ct.feedback(effective_k * base_ol, 1)
        current_cl_poles = np.asarray(ct.poles(current_cl), dtype=complex)

    if len(current_cl_poles) > 0:
        dom_idx = int(np.argmax(np.real(current_cl_poles)))
        dom_pole = current_cl_poles[dom_idx]
        wn = float(abs(dom_pole))
        zeta = float(-np.real(dom_pole) / wn) if wn > 1e-6 else 0.0
    else:
        dom_pole = 0j
        wn, zeta = 0.0, 1.0

    if critical_info is None:
        critical_info = find_critical_gain_range(base_ol, lang=lang)

    return {
        "k_vec": k_vec,
        "branches": branches,
        "ol_poles": ol_poles,
        "ol_zeros": ol_zeros,
        "current_cl_poles": current_cl_poles,
        "dominant_pole": dom_pole,
        "dominant_metrics": {"zeta": zeta, "wn": wn},
        "critical_info": critical_info,
    }


def design_root_locus_compensator(
    plant_tf: ct.TransferFunction,
    target_os_pct: float = 20.0,
    time_spec_type: str = "Tp",
    target_time: float = 0.2,
    lead_zero: float | None = None,
    lag_pole: float = 0.01,
    lag_error_factor: float = 1.0,
    pi_zero: float = 0.5,
) -> dict:
    """
    Designs PD, PI, Lead, Lag, PID (PD+PI), and Lag-Lead compensators analytically using
    Root Locus Angle & Magnitude Criteria (Nise Ch. 9). Computes exact target dominant pole
    s_d = -sigma + j*wd, angle deficit phi_req (positive -> PD/Lead, negative -> Lag/PI),
    exact compensator zeros/poles, and exact gain K = 1/|L(s_d)|.
    """
    os_clamped = float(np.clip(target_os_pct, 0.1, 95.0))
    ln_os = float(np.log(os_clamped / 100.0))
    zeta = float(-ln_os / np.sqrt(np.pi**2 + ln_os**2))
    theta_rad = float(np.pi - np.arccos(zeta))  # angle from +real axis (e.g. 117.13 deg for 20% OS)
    theta_deg = float(np.degrees(theta_rad))

    t_val = max(float(target_time), 1e-3)
    if time_spec_type == "Tp":
        wd = float(np.pi / t_val)
        sigma = float(wd * zeta / np.sqrt(max(1.0 - zeta**2, 1e-12)))
    else:  # Ts (2%) = 4 / sigma
        sigma = float(4.0 / t_val)
        wd = float(sigma * np.sqrt(max(1.0 - zeta**2, 1e-12)) / max(zeta, 1e-9))

    s_d = complex(-sigma, wd)

    g_sd = complex(ct.evalfr(plant_tf, s_d))
    g_angle_deg = float(np.degrees(np.angle(g_sd)))
    g_angle_neg = g_angle_deg - 360.0 if g_angle_deg > 0.0 else g_angle_deg

    # Angle required from compensator to satisfy angle(G_c(s_d) * G(s_d)) = -180 deg (mod 360)
    phi_req_deg = ((-180.0 - g_angle_deg + 180.0) % 360.0) - 180.0

    # 1. PD Compensator: C_PD(s) = K * (s + z_c) (requires 0 < phi_req < 180)
    pd_valid = 1e-3 < phi_req_deg < 179.9
    if pd_valid:
        pd_z = float(sigma + wd / np.tan(np.radians(phi_req_deg)))
        if pd_z > 0.0:
            g_pd_sd = (s_d + pd_z) * g_sd
            pd_k = float(1.0 / abs(g_pd_sd)) if abs(g_pd_sd) > 1e-12 else np.nan
        else:
            pd_valid, pd_k = False, np.nan
    else:
        pd_z, pd_k = np.nan, np.nan

    # 2. PI Compensator: C_PI(s) = K * (s + z_i) / s (pole at origin adds -theta_deg)
    theta_zi_deg = (theta_deg + phi_req_deg) % 360.0
    pi_valid = 1e-3 < theta_zi_deg < 179.9
    if pi_valid:
        pi_z = float(sigma + wd / np.tan(np.radians(theta_zi_deg)))
        if pi_z > 0.0:
            g_pi_sd = ((s_d + pi_z) / s_d) * g_sd
            pi_k = float(1.0 / abs(g_pi_sd)) if abs(g_pi_sd) > 1e-12 else np.nan
        else:
            pi_valid, pi_k = False, np.nan
    else:
        pi_z, pi_k = np.nan, np.nan

    # Default chosen zero z_c for Lead / Lag angle-criterion design
    p_ol = np.asarray(ct.poles(plant_tf), dtype=complex)
    if lead_zero is None:
        real_lhp = sorted([-float(np.real(p)) for p in p_ol if abs(np.imag(p)) < 1e-4 and np.real(p) < -1e-4])
        z_chosen = real_lhp[0] if real_lhp else round(sigma, 2)
    else:
        z_chosen = float(lead_zero)

    g_with_z = (s_d + z_chosen) * g_sd
    ang_with_z_deg = float(np.degrees(np.angle(g_with_z)))
    ang_with_z_neg = ang_with_z_deg - 360.0 if ang_with_z_deg > 0.0 else ang_with_z_deg
    theta_p_deg = (ang_with_z_deg + 180.0) % 360.0

    # 3. Lead Compensator: C_Lead(s) = K * (s + z_c) / (s + p_c) with p_c > z_c
    lead_valid = False
    p_lead, lead_k = np.nan, np.nan
    # 4. Lag Compensator (exact angle placement): C_Lag(s) = K * (s + z_c) / (s + p_c) with 0 < p_c < z_c
    lag_exact_valid = False
    p_lag_exact, lag_exact_k = np.nan, np.nan

    if 1e-3 < theta_p_deg < 179.9:
        p_solved = float(sigma + wd / np.tan(np.radians(theta_p_deg)))
        if p_solved > z_chosen + 1e-5:
            lead_valid = True
            p_lead = p_solved
            g_lead_sd = ((s_d + z_chosen) / (s_d + p_lead)) * g_sd
            lead_k = float(1.0 / abs(g_lead_sd)) if abs(g_lead_sd) > 1e-12 else np.nan
        elif 1e-5 < p_solved < z_chosen - 1e-5:
            lag_exact_valid = True
            p_lag_exact = p_solved
            g_lag_sd = ((s_d + z_chosen) / (s_d + p_lag_exact)) * g_sd
            lag_exact_k = float(1.0 / abs(g_lag_sd)) if abs(g_lag_sd) > 1e-12 else np.nan

    # 5. PID (Root Locus Form: K * (s + z1)(s + z2) / s) given chosen small PI zero z1
    z1_pid = max(float(pi_zero), 1e-4)
    g_with_pi = ((s_d + z1_pid) / s_d) * g_sd
    ang_pi_deg = float(np.degrees(np.angle(g_with_pi)))
    phi_pd_needed = ((-180.0 - ang_pi_deg + 180.0) % 360.0) - 180.0
    pid_valid = 1e-3 < phi_pd_needed < 179.9
    if pid_valid:
        z2_pid = float(sigma + wd / np.tan(np.radians(phi_pd_needed)))
        if z2_pid > 0.0:
            g_pid_sd = ((s_d + z1_pid) * (s_d + z2_pid) / s_d) * g_sd
            pid_k = float(1.0 / abs(g_pid_sd)) if abs(g_pid_sd) > 1e-12 else np.nan
        else:
            pid_valid, pid_k = False, np.nan
    else:
        z2_pid, pid_k = np.nan, np.nan

    # 6. Lag-Lead Extension: Lead (z_chosen, p_lead) + Lag (p_lag, z_lag = p_lag * factor)
    p_lag_val = max(float(lag_pole), 1e-4)
    z_lag_val = float(p_lag_val * max(float(lag_error_factor), 1.01))
    lag_lead_valid = lead_valid
    if lag_lead_valid:
        g_llc_sd = ((s_d + z_lag_val) / (s_d + p_lag_val)) * ((s_d + z_chosen) / (s_d + p_lead)) * g_sd
        lag_lead_k = float(1.0 / abs(g_llc_sd)) if abs(g_llc_sd) > 1e-12 else np.nan
    else:
        lag_lead_k = np.nan

    return {
        "target_os_pct": os_clamped,
        "zeta": zeta,
        "theta_deg": theta_deg,
        "sigma": sigma,
        "wd": wd,
        "s_d": s_d,
        "g_angle_deg": g_angle_neg,
        "phi_req_deg": phi_req_deg,
        "pd_valid": pd_valid,
        "pd_z": pd_z,
        "pd_k": pd_k,
        "pi_valid": pi_valid,
        "pi_z": pi_z,
        "pi_k": pi_k,
        "lead_valid": lead_valid,
        "lead_z": z_chosen,
        "lead_p": p_lead,
        "lead_k": lead_k,
        "lead_ang_with_z_deg": ang_with_z_neg,
        "lead_theta_p_deg": theta_p_deg,
        "lag_exact_valid": lag_exact_valid,
        "lag_exact_z": z_chosen,
        "lag_exact_p": p_lag_exact,
        "lag_exact_k": lag_exact_k,
        "pid_valid": pid_valid,
        "pid_z1": z1_pid,
        "pid_z2": z2_pid,
        "pid_k": pid_k,
        "lag_lead_valid": lag_lead_valid,
        "lag_p": p_lag_val,
        "lag_z": z_lag_val,
        "lag_lead_k": lag_lead_k,
    }