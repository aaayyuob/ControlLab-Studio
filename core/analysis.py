import control as ct
import numpy as np


def _has_repeated_jw_roots(roots: np.ndarray, real_tol: float = 1e-5, dup_tol: float = 1e-3) -> bool:
    """Returns True if any root on the imaginary axis has multiplicity > 1 (unstable)."""
    jw_roots = [complex(r) for r in roots if abs(float(np.real(r))) <= real_tol]
    for i in range(len(jw_roots)):
        for j in range(i + 1, len(jw_roots)):
            if abs(jw_roots[i] - jw_roots[j]) < dup_tol:
                return True
    return False


def compute_routh_hurwitz(coeffs: list[float]) -> dict:
    """Computes the Routh-Hurwitz stability array including special cases."""
    c = [float(x) for x in coeffs]
    while len(c) > 1 and abs(c[0]) < 1e-12:
        c.pop(0)

    if not c or all(abs(x) < 1e-12 for x in c):
        raise ValueError("Characteristic polynomial cannot be identically zero.")

    n = len(c) - 1
    if n <= 0:
        return {
            "poly_coeffs": c,
            "row_labels": ["s^0"],
            "array": [[c[0] if c else 0.0]],
            "sign_changes": 0,
            "is_stable": True,
            "is_marginal": False,
            "has_repeated_jw": False,
            "notes": [],
        }

    if c[0] < 0:
        c = [-x for x in c]

    notes = []
    cols = (n + 2) // 2
    row0 = c[0::2] + [0.0] * (cols - len(c[0::2]))
    row1 = c[1::2] + [0.0] * (cols - len(c[1::2]))

    routh = [row0[:cols], row1[:cols]]
    row_labels = [f"s^{n}", f"s^{n - 1}"]
    eps = 1e-7
    has_zero_row = False

    if all(abs(x) < 1e-11 for x in routh[1]):
        has_zero_row = True
        notes.append("Special Case (Row of Zeros): Auxiliary polynomial derivative used.")
        deg_aux = n
        aux_row = []
        for idx, val in enumerate(routh[0]):
            power = deg_aux - 2 * idx
            aux_row.append(val * power if power > 0 else 0.0)
        if all(abs(x) < 1e-11 for x in aux_row):
            aux_row[0] = eps
        routh[1] = aux_row

    for i in range(2, n + 1):
        prev2 = routh[i - 2]
        prev1 = routh[i - 1]
        pivot = prev1[0]

        if abs(pivot) < 1e-11:
            pivot = eps
            prev1 = [pivot] + prev1[1:]
            notes.append(f"Special Case (Zero in 1st column at row s^{n - i + 1}): Replaced with ε = 1e-7.")

        new_row = []
        for j in range(cols - 1):
            val = (pivot * prev2[j + 1] - prev1[j + 1] * prev2[0]) / pivot
            new_row.append(float(val))
        new_row.append(0.0)

        # Apply auxiliary polynomial only for rows above s^0 (s^0 has degree 0 -> trailing zero root at s=0)
        if all(abs(x) < 1e-11 for x in new_row):
            has_zero_row = True
            if i < n:
                deg_aux = n - i + 1
                notes.append(f"Special Case (Row of Zeros at s^{n - i}): Auxiliary polynomial derivative applied.")
                aux_row = []
                for idx, val in enumerate(prev1):
                    power = deg_aux - 2 * idx
                    aux_row.append(val * power if power > 0 else 0.0)
                if all(abs(x) < 1e-11 for x in aux_row):
                    aux_row[0] = eps
                new_row = aux_row
            else:
                notes.append("Trailing zero at s^0 row: Indicates at least one root at the origin (s = 0).")

        routh.append(new_row[:cols])
        row_labels.append(f"s^{n - i}")

    first_col = [r[0] for r in routh]
    non_zero_col = [x for x in first_col if abs(x) > 1e-10]
    sign_changes = 0
    for k in range(len(non_zero_col) - 1):
        if non_zero_col[k] * non_zero_col[k + 1] < 0:
            sign_changes += 1

    ends_with_zero = abs(first_col[-1]) <= 1e-10
    has_repeated_jw = False
    if (sign_changes == 0) and (has_zero_row or ends_with_zero):
        poly_roots = np.roots(c)
        has_repeated_jw = _has_repeated_jw_roots(poly_roots)
        if has_repeated_jw:
            notes.append(
                "Repeated roots on the jω-axis detected: Multiplicity > 1 causes unbounded growth (UNSTABLE)."
            )

    is_marginal = bool((sign_changes == 0) and (has_zero_row or ends_with_zero) and (not has_repeated_jw))
    is_stable = bool((sign_changes == 0) and (not is_marginal) and (not has_repeated_jw))

    return {
        "poly_coeffs": c,
        "row_labels": row_labels,
        "array": routh,
        "sign_changes": sign_changes,
        "is_stable": is_stable,
        "is_marginal": is_marginal,
        "has_repeated_jw": has_repeated_jw,
        "notes": list(dict.fromkeys(notes)),
    }


def compute_step_specs(
    t: np.ndarray,
    y: np.ndarray,
    is_stable: bool,
    y_steady: float | None = None,
) -> dict:
    """Computes %OS, delay time td (50%), rise time tr (10-90%), settling times ts (2% & 5%), and peak time tp."""
    nan_specs = {"os_pct": np.nan, "td": np.nan, "tr": np.nan, "ts": np.nan, "ts_5": np.nan, "tp": np.nan}
    if not is_stable or len(y) < 10 or np.any(np.isnan(y)) or np.any(np.isinf(y)):
        return nan_specs

    tail_len = max(5, len(y) // 20)
    tail_span = float(np.max(y[-tail_len:]) - np.min(y[-tail_len:]))

    if y_steady is not None and np.isfinite(y_steady) and abs(y_steady) >= 1e-9:
        y_final = float(y_steady)
    else:
        y_final = float(y[-1])
        if abs(y_final) < 1e-9:
            return nan_specs
        if tail_span > 0.03 * abs(y_final):
            return nan_specs

    sign = 1.0 if y_final >= 0 else -1.0
    y_norm = y * sign
    yf_norm = abs(y_final)

    peak_idx = int(np.argmax(y_norm))
    y_peak = float(y_norm[peak_idx])
    tp = float(t[peak_idx])

    if y_peak > yf_norm * 1.001:
        os_pct = ((y_peak - yf_norm) / yf_norm) * 100.0
    else:
        os_pct = 0.0
        tp = np.nan

    idx_50 = np.where(y_norm >= 0.5 * yf_norm)[0]
    td = float(t[idx_50[0]]) if len(idx_50) > 0 else np.nan

    idx_10 = np.where(y_norm >= 0.1 * yf_norm)[0]
    idx_90 = np.where(y_norm >= 0.9 * yf_norm)[0]
    if len(idx_10) > 0 and len(idx_90) > 0 and idx_90[0] >= idx_10[0]:
        tr = float(t[idx_90[0]] - t[idx_10[0]])
    else:
        tr = np.nan

    band_2 = 0.02 * yf_norm
    outside_2 = np.where(np.abs(y_norm - yf_norm) > band_2)[0]
    if len(outside_2) == 0:
        ts = 0.0
    elif outside_2[-1] < len(t) - 1:
        ts = float(t[outside_2[-1] + 1])
    else:
        ts = np.nan

    band_5 = 0.05 * yf_norm
    outside_5 = np.where(np.abs(y_norm - yf_norm) > band_5)[0]
    if len(outside_5) == 0:
        ts_5 = 0.0
    elif outside_5[-1] < len(t) - 1:
        ts_5 = float(t[outside_5[-1] + 1])
    else:
        ts_5 = np.nan

    return {"os_pct": float(os_pct), "td": td, "tr": tr, "ts": ts, "ts_5": ts_5, "tp": tp}


def simulate_saturated_closed_loop(
    plant_tf: ct.TransferFunction,
    ctrl_tf: ct.TransferFunction,
    t: np.ndarray,
    r_vec: np.ndarray,
    u_limit: float,
    anti_windup: bool = False,
) -> dict:
    """
    Simulates nonlinear closed-loop response with actuator saturation [-u_limit, u_limit],
    Conditional Integration Anti-Windup, and automatic RK4 sub-stepping to prevent stiff derivative filter blowup.
    """
    num_c, den_c = ct.tfdata(ctrl_tf)
    nc = np.atleast_1d(np.squeeze(num_c)).astype(float)
    dc = np.atleast_1d(np.squeeze(den_c)).astype(float)

    has_integrator = bool(len(dc) > 1 and abs(dc[-1]) < 1e-11 and abs(dc[-2]) > 1e-11)
    if has_integrator:
        dc_tilde = dc[:-1]
        k_int = float(nc[-1] / dc_tilde[-1])
        nc_rem = np.polyadd(nc, -k_int * dc_tilde)
        nc_rem = nc_rem[:-1] if len(nc_rem) > 1 else np.array([0.0])
        if np.all(np.abs(nc_rem) < 1e-12):
            nc_rem = np.array([0.0])
    else:
        dc_tilde = dc
        k_int = 0.0
        nc_rem = nc

    while len(nc_rem) > len(dc_tilde):
        dc_tilde = np.polymul(dc_tilde, [0.005, 1.0])
    c_rem_tf = ct.tf(nc_rem, dc_tilde)

    ss_p = ct.ss(plant_tf)
    ss_c = ct.ss(c_rem_tf)

    Ap, Bp, Cp, Dp = np.asarray(ss_p.A, float), np.asarray(ss_p.B, float), np.asarray(ss_p.C, float), np.asarray(ss_p.D, float)
    Ac, Bc, Cc, Dc = np.asarray(ss_c.A, float), np.asarray(ss_c.B, float), np.asarray(ss_c.C, float), np.asarray(ss_c.D, float)

    nx_p = Ap.shape[0]
    nx_c = Ac.shape[0]
    xp = np.zeros((nx_p, 1))
    xc = np.zeros((nx_c, 1))
    integ = 0.0

    # Compute max eigenvalue magnitude to enforce stiff RK4 stability (|lambda| * dt_sub <= 0.8)
    eig_mags = [200.0]
    if nx_p > 0:
        eig_mags.extend(np.abs(np.linalg.eigvals(Ap)).tolist())
    if nx_c > 0:
        eig_mags.extend(np.abs(np.linalg.eigvals(Ac)).tolist())
    max_eig = max(eig_mags)

    y_sat = np.zeros_like(t)
    u_sat = np.zeros_like(t)
    u_raw_arr = np.zeros_like(t)
    integ_arr = np.zeros_like(t)

    def eval_stage(xp_s, xc_s, integ_s, r_val):
        y_base = float((Cp @ xp_s)[0, 0]) if nx_p > 0 else 0.0
        u_c_state = float((Cc @ xc_s)[0, 0]) if nx_c > 0 else 0.0
        dc_val = float(Dc[0, 0]) if Dc.size > 0 else 0.0
        dp_val = float(Dp[0, 0]) if (Dp.size > 0 and abs(Dp[0, 0]) > 1e-12) else 0.0

        # Solve exact algebraic loop for biproper plants (Dp != 0):
        # y = y_base + Dp * u_clip, e = r - y, u_raw = u_c_state + k_int * integ + Dc * e
        alg_denom = 1.0 + dc_val * dp_val
        u_open = u_c_state + k_int * integ_s + dc_val * (r_val - y_base)
        if abs(alg_denom) > 1e-12:
            u_lin = u_open / alg_denom
            if alg_denom > 0.0:
                if u_lin > u_limit:
                    u_clip = float(u_limit)
                elif u_lin < -u_limit:
                    u_clip = float(-u_limit)
                else:
                    u_clip = float(u_lin)
            else:
                u_clip = float(np.clip(u_lin, -u_limit, u_limit))
        else:
            u_clip = float(np.clip(u_open, -u_limit, u_limit))

        y_val = y_base + dp_val * u_clip
        err_val = float(r_val - y_val)
        u_raw = u_c_state + dc_val * err_val + k_int * integ_s

        if anti_windup and has_integrator:
            int_drive = k_int * err_val
            sat_high = (u_raw > u_limit) and (int_drive > 0.0)
            sat_low = (u_raw < -u_limit) and (int_drive < 0.0)
            d_int = 0.0 if (sat_high or sat_low) else err_val
        else:
            d_int = err_val

        dxp = (Ap @ xp_s + Bp * u_clip) if nx_p > 0 else xp_s
        dxc = (Ac @ xc_s + Bc * err_val) if nx_c > 0 else xc_s
        return y_val, u_raw, u_clip, dxp, dxc, d_int

    for i in range(len(t)):
        r_curr = float(r_vec[i])
        y_curr, u_raw_curr, u_clip_curr, _, _, _ = eval_stage(xp, xc, integ, r_curr)

        y_sat[i] = y_curr
        u_sat[i] = u_clip_curr
        u_raw_arr[i] = u_raw_curr
        integ_arr[i] = integ

        if i < len(t) - 1:
            dt_total = float(t[i + 1] - t[i])
            n_sub = max(1, int(np.ceil((dt_total * max_eig) / 0.8)))
            dt = dt_total / n_sub
            r_next_grid = float(r_vec[i + 1])

            for s_idx in range(n_sub):
                frac0 = s_idx / n_sub
                frac_mid = (s_idx + 0.5) / n_sub
                frac1 = (s_idx + 1.0) / n_sub
                r0 = r_curr + frac0 * (r_next_grid - r_curr)
                rm = r_curr + frac_mid * (r_next_grid - r_curr)
                r1 = r_curr + frac1 * (r_next_grid - r_curr)

                _, _, _, k1_p, k1_c, k1_i = eval_stage(xp, xc, integ, r0)
                _, _, _, k2_p, k2_c, k2_i = eval_stage(xp + 0.5 * dt * k1_p, xc + 0.5 * dt * k1_c, integ + 0.5 * dt * k1_i, rm)
                _, _, _, k3_p, k3_c, k3_i = eval_stage(xp + 0.5 * dt * k2_p, xc + 0.5 * dt * k2_c, integ + 0.5 * dt * k2_i, rm)
                _, _, _, k4_p, k4_c, k4_i = eval_stage(xp + dt * k3_p, xc + dt * k3_c, integ + dt * k3_i, r1)

                if nx_p > 0:
                    xp = xp + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
                if nx_c > 0:
                    xc = xc + (dt / 6.0) * (k1_c + 2.0 * k2_c + 2.0 * k3_c + k4_c)
                if has_integrator:
                    integ = integ + (dt / 6.0) * (k1_i + 2.0 * k2_i + 2.0 * k3_i + k4_i)

            if np.any(np.abs(xp) > 1e8) or np.any(np.abs(xc) > 1e8):
                y_sat[i + 1 :] = np.nan
                u_sat[i + 1 :] = u_clip_curr
                u_raw_arr[i + 1 :] = u_raw_curr
                integ_arr[i + 1 :] = integ
                break

    return {
        "y_step_sat": y_sat,
        "u_step_sat": u_sat,
        "u_step_raw": u_raw_arr,
        "integrator_state": integ_arr,
    }


def _apply_two_stage_step(t: np.ndarray, unit_resp: np.ndarray, r1: float, r2: float | None, t2: float | None) -> np.ndarray:
    """Computes LTI response to r(t) = r1*u(t) + (r2 - r1)*u(t - t2) via superposition."""
    y = unit_resp * r1
    if r2 is not None and t2 is not None:
        mask = t >= t2
        if np.any(mask):
            y_shifted = np.interp(t[mask] - t2, t, unit_resp)
            y[mask] = y[mask] + (r2 - r1) * y_shifted
    return y


def analyze_system(
    plant_tf: ct.TransferFunction,
    ctrl_tf: ct.TransferFunction,
    setpoint: float = 1.0,
    actuator_limit: float = 50.0,
    setpoint_2: float | None = None,
    step_time_2: float | None = None,
    anti_windup: bool = False,
    disturbance_amp: float = 0.0,
    disturbance_time: float | None = None,
) -> dict:
    """Performs complete LTI & nonlinear saturated closed-loop analysis."""
    open_loop = ct.series(ctrl_tf, plant_tf)
    closed_loop = ct.feedback(open_loop, 1)
    uncomp_closed = ct.feedback(plant_tf, 1)

    ol_min = ct.minreal(open_loop, tol=1e-7, verbose=False)
    num_l, den_l = ct.tfdata(ol_min)
    num_arr = np.atleast_1d(np.squeeze(num_l)).astype(float)
    den_arr = np.atleast_1d(np.squeeze(den_l)).astype(float)

    sys_type = 0
    for c in reversed(den_arr):
        if abs(c) < 1e-9:
            sys_type += 1
        else:
            break

    if sys_type == 0:
        kp = float(num_arr[-1] / den_arr[-1])
        kv = 0.0
    elif sys_type == 1:
        kp = np.inf
        den_trimmed = den_arr[:-1]
        kv = float(num_arr[-1] / den_trimmed[-1])
    else:
        kp = np.inf
        kv = np.inf

    # When K = 0, closed-loop poles equal open-loop plant poles (prevents 0/1 empty pole list bug)
    num_c_chk, _ = ct.tfdata(ctrl_tf)
    is_zero_ctrl = np.all(np.abs(np.atleast_1d(np.squeeze(num_c_chk))) < 1e-12)
    if is_zero_ctrl:
        cl_poles = np.asarray(ct.poles(plant_tf), dtype=complex)
        _, den_cl = ct.tfdata(plant_tf)
    else:
        cl_poles = np.asarray(ct.poles(closed_loop), dtype=complex)
        _, den_cl = ct.tfdata(closed_loop)

    if len(cl_poles) == 0:
        is_stable = True
        is_marginal = False
        has_repeated_jw = False
    else:
        max_real = float(np.max(np.real(cl_poles)))
        has_rhp = bool(max_real > 1e-5)
        has_jw = bool(np.any(np.abs(np.real(cl_poles)) <= 1e-5))
        has_repeated_jw = _has_repeated_jw_roots(cl_poles) if has_jw else False
        is_stable = bool((not has_rhp) and (not has_jw))
        is_marginal = bool((not has_rhp) and has_jw and (not has_repeated_jw))

    den_cl_arr = [float(x) for x in np.atleast_1d(np.squeeze(den_cl))]
    routh_data = compute_routh_hurwitz(den_cl_arr)

    if is_stable:
        if sys_type == 0:
            ess_step_pct = (1.0 / (1.0 + kp)) * 100.0
            ess_ramp = np.inf
        elif sys_type == 1:
            ess_step_pct = 0.0
            ess_ramp = 1.0 / kv if abs(kv) > 1e-12 else np.inf
        else:
            ess_step_pct = 0.0
            ess_ramp = 0.0
    else:
        ess_step_pct = np.nan
        ess_ramp = np.nan

    stable_reals = [abs(float(np.real(p))) for p in cl_poles if float(np.real(p)) < -1e-3]
    if is_stable and stable_reals:
        slowest = min(stable_reals)
        t_end = float(np.clip(8.0 / slowest, 4.0, 80.0))
    else:
        t_end = 10.0

    if setpoint_2 is not None and step_time_2 is not None:
        t_end = max(t_end, float(step_time_2) + 3.0)
    if abs(disturbance_amp) > 1e-9 and disturbance_time is not None:
        t_end = max(t_end, float(disturbance_time) + 4.0)

    n_time_pts = 1800 if t_end > 30.0 else 1000
    t = np.linspace(0.0, t_end, n_time_pts)
    r_vec = np.full_like(t, float(setpoint))
    if setpoint_2 is not None and step_time_2 is not None:
        r_vec[t >= float(step_time_2)] = float(setpoint_2)

    y_unit = np.squeeze(ct.step_response(closed_loop, T=t).outputs)
    y_step = _apply_two_stage_step(t, y_unit, setpoint, setpoint_2, step_time_2)

    # Optional external disturbance b(t) injected at plant input: T_d(s) = G(s) / (1 + C(s)G(s))
    y_step_dist = None
    if abs(disturbance_amp) > 1e-9 and disturbance_time is not None:
        try:
            dist_tf = ct.feedback(plant_tf, ctrl_tf)
            y_d_unit = np.squeeze(ct.step_response(dist_tf, T=t).outputs)
            y_step_dist = y_step.copy()
            d_mask = t >= float(disturbance_time)
            if np.any(d_mask):
                y_d_shifted = np.interp(t[d_mask] - float(disturbance_time), t, y_d_unit)
                y_step_dist[d_mask] = y_step_dist[d_mask] + float(disturbance_amp) * y_d_shifted
        except Exception:
            y_step_dist = None

    try:
        y_uncomp_unit = np.squeeze(ct.step_response(uncomp_closed, T=t).outputs)
        y_step_uncomp = _apply_two_stage_step(t, y_uncomp_unit, setpoint, setpoint_2, step_time_2)
    except Exception:
        y_step_uncomp = np.full_like(t, np.nan)

    u_tf = ct.feedback(ctrl_tf, plant_tf)
    num_u, den_u = ct.tfdata(u_tf)
    nu = np.atleast_1d(np.squeeze(num_u)).astype(float)
    du = np.atleast_1d(np.squeeze(den_u)).astype(float)
    while len(nu) > len(du):
        du = np.polymul(du, [0.005, 1.0])
    u_tf_proper = ct.tf(nu, du)
    u_unit = np.squeeze(ct.step_response(u_tf_proper, T=t).outputs)
    u_step = _apply_two_stage_step(t, u_unit, setpoint, setpoint_2, step_time_2)

    peak_effort = float(np.max(np.abs(u_step))) if not np.any(np.isnan(u_step)) else np.inf
    is_saturated = bool(peak_effort > actuator_limit)

    if is_saturated:
        sat_sim = simulate_saturated_closed_loop(plant_tf, ctrl_tf, t, r_vec, actuator_limit, anti_windup=anti_windup)
        y_step_sat = sat_sim["y_step_sat"]
        u_step_sat = sat_sim["u_step_sat"]
        u_step_raw = sat_sim["u_step_raw"]
        integrator_state = sat_sim["integrator_state"]
    else:
        y_step_sat = y_step.copy()
        u_step_sat = u_step.copy()
        u_step_raw = u_step.copy()
        integrator_state = np.zeros_like(t)

    ramp_sys = ct.series(closed_loop, ct.tf([1.0], [1.0, 0.0]))
    y_ramp = np.squeeze(ct.step_response(ramp_sys, T=t).outputs)

    try:
        ramp_uncomp_sys = ct.series(uncomp_closed, ct.tf([1.0], [1.0, 0.0]))
        y_ramp_uncomp = np.squeeze(ct.step_response(ramp_uncomp_sys, T=t).outputs)
    except Exception:
        y_ramp_uncomp = np.full_like(t, np.nan)

    # Compute exact analytical linear steady-state value y_ss = T(0) * setpoint when stable
    y_ss_exact = None
    if is_stable:
        try:
            dc_cl = float(np.real(ct.dcgain(closed_loop)))
            if np.isfinite(dc_cl) and abs(dc_cl * float(setpoint)) >= 1e-9:
                # Use analytical steady-state when linear, or when saturation has released by end of simulation
                if (not is_saturated) or (abs(float(u_step_sat[-1])) < actuator_limit * 0.99):
                    y_ss_exact = dc_cl * float(setpoint)
        except Exception:
            y_ss_exact = None

    # Evaluate step metrics on Stage 1 only when 2-stage sequence is active
    y_eval = y_step_sat if is_saturated else y_step
    if setpoint_2 is not None and step_time_2 is not None:
        stage1_mask = t < float(step_time_2)
        step_specs = compute_step_specs(t[stage1_mask], y_eval[stage1_mask], is_stable, y_steady=y_ss_exact)
    else:
        step_specs = compute_step_specs(t, y_eval, is_stable, y_steady=y_ss_exact)

    return {
        "open_loop": open_loop,
        "closed_loop": closed_loop,
        "sys_type": sys_type,
        "kp": kp,
        "kv": kv,
        "is_stable": is_stable,
        "is_marginal": is_marginal,
        "has_repeated_jw": has_repeated_jw,
        "cl_poles": cl_poles,
        "routh_data": routh_data,
        "ess_step_pct": ess_step_pct,
        "ess_ramp": ess_ramp,
        "step_specs": step_specs,
        "t": t,
        "r_vec": r_vec,
        "y_step": y_step,
        "y_step_dist": y_step_dist,
        "y_step_uncomp": y_step_uncomp,
        "y_step_sat": y_step_sat,
        "u_step": u_step,
        "u_step_sat": u_step_sat,
        "u_step_raw": u_step_raw,
        "integrator_state": integrator_state,
        "peak_effort": peak_effort,
        "is_saturated": is_saturated,
        "y_ramp": y_ramp,
        "y_ramp_uncomp": y_ramp_uncomp,
    }


def simulate_sinusoidal_response(
    sys_tf: ct.TransferFunction,
    freq_hz: float,
    amplitude: float = 1.0,
    n_cycles: int = 5,
    steady_state_view: bool = False,
) -> dict:
    """
    Simulates the time-domain response of an LTI transfer function to a sinusoidal input
    u(t) = A * sin(2 * pi * f * t), returning both the exact forced response (including
    transient) and the analytical frequency-domain steady-state sinusoid.
    """
    f = float(max(freq_hz, 1e-4))
    amp = float(max(amplitude, 1e-6))
    omega = 2.0 * np.pi * f
    period = 1.0 / f
    cycles = int(max(2, min(n_cycles, 12)))

    sys_min = ct.minreal(sys_tf, tol=1e-7, verbose=False)
    poles = np.asarray(ct.poles(sys_min), dtype=complex)
    is_stable = bool(len(poles) == 0 or np.all(np.real(poles) < -1e-5))

    # Exact complex frequency response H(j*omega)
    try:
        h_jw = complex(ct.evalfr(sys_min, 1j * omega))
        if not np.isfinite(h_jw.real) or not np.isfinite(h_jw.imag):
            h_jw = complex(np.nan, np.nan)
    except Exception:
        h_jw = complex(np.nan, np.nan)

    gain_lin = float(abs(h_jw)) if np.isfinite(h_jw.real) else np.nan
    gain_db = float(20.0 * np.log10(max(gain_lin, 1e-12))) if np.isfinite(gain_lin) else np.nan
    phase_rad = float(np.angle(h_jw)) if np.isfinite(h_jw.real) else np.nan
    phase_deg = float(phase_rad * 180.0 / np.pi) if np.isfinite(phase_rad) else np.nan
    out_amp_ss = float(amp * gain_lin) if np.isfinite(gain_lin) else np.nan
    time_shift_s = float(-phase_rad / omega) if np.isfinite(phase_rad) else np.nan

    # Ensure transfer function is proper before forced_response
    num_r, den_r = ct.tfdata(sys_min)
    num_a = np.atleast_1d(np.squeeze(num_r)).astype(float)
    den_a = np.atleast_1d(np.squeeze(den_r)).astype(float)
    while len(num_a) > len(den_a):
        den_a = np.polymul(den_a, [1e-4 / max(omega, 1.0), 1.0])
    sim_tf = ct.tf(num_a, den_a)

    # Pick simulation window: include settling cycles when requested for steady-state view
    if is_stable and len(poles) > 0:
        slowest = min(abs(float(np.real(p))) for p in poles)
        t_settle = float(np.clip(4.0 / max(slowest, 1e-4), 0.0, 20.0 * period))
    else:
        t_settle = 0.0

    if steady_state_view and is_stable and t_settle > 0.0:
        t_total = t_settle + cycles * period
        n_pts = int(np.clip(np.ceil((t_total / period) * 80), 400, 3200))
        t_full = np.linspace(0.0, t_total, n_pts)
        u_full = amp * np.sin(omega * t_full)
        try:
            y_full = np.squeeze(ct.forced_response(sim_tf, T=t_full, U=u_full).outputs)
        except Exception:
            y_full = np.full_like(t_full, np.nan)
        mask = t_full >= t_settle
        t = t_full[mask]
        u_in = u_full[mask]
        y_out = y_full[mask]
    else:
        t_total = cycles * period
        n_pts = int(np.clip(cycles * 120, 400, 1800))
        t = np.linspace(0.0, t_total, n_pts)
        u_in = amp * np.sin(omega * t)
        try:
            y_out = np.squeeze(ct.forced_response(sim_tf, T=t, U=u_in).outputs)
        except Exception:
            y_out = np.full_like(t, np.nan)

    if np.isfinite(gain_lin) and np.isfinite(phase_rad):
        y_ss = out_amp_ss * np.sin(omega * t + phase_rad)
    else:
        y_ss = np.full_like(t, np.nan)

    return {
        "freq_hz": f,
        "omega_rad_s": omega,
        "period_s": period,
        "amplitude": amp,
        "is_stable": is_stable,
        "gain_lin": gain_lin,
        "gain_db": gain_db,
        "phase_deg": phase_deg,
        "out_amp_ss": out_amp_ss,
        "time_shift_s": time_shift_s,
        "t": t,
        "u_in": u_in,
        "y_out": y_out,
        "y_ss": y_ss,
    }


def _poly_vec_str(coeffs: np.ndarray) -> str:
    """Formats polynomial coefficient array cleanly for MATLAB/Python scripts."""
    arr = np.atleast_1d(np.squeeze(coeffs)).astype(float)
    return ", ".join(f"{float(c):.6g}" for c in arr)


def compute_uncomp_vs_comp_comparison(
    plant_tf: ct.TransferFunction,
    res: dict,
    freq_data: dict,
    ts_mode: str = "2%",
    lang: str = "en",
) -> list[dict]:
    """
    Computes a side-by-side Before (Uncompensated G(s)) vs. After (Compensated C(s)G(s))
    engineering metrics comparison table covering stability, steady-state, time, and frequency specs.
    """
    from core.frequency import compute_frequency_analysis

    uncomp_cl = ct.feedback(plant_tf, 1)
    uncomp_poles = np.asarray(ct.poles(uncomp_cl), dtype=complex)
    if len(uncomp_poles) == 0:
        u_stable, u_marginal = True, False
    else:
        u_rhp = bool(np.max(np.real(uncomp_poles)) > 1e-5)
        u_jw = bool(np.any(np.abs(np.real(uncomp_poles)) <= 1e-5))
        u_rep = _has_repeated_jw_roots(uncomp_poles) if u_jw else False
        u_stable = bool((not u_rhp) and (not u_jw))
        u_marginal = bool((not u_rhp) and u_jw and (not u_rep))

    p_min = ct.minreal(plant_tf, tol=1e-7, verbose=False)
    num_p, den_p = ct.tfdata(p_min)
    na = np.atleast_1d(np.squeeze(num_p)).astype(float)
    da = np.atleast_1d(np.squeeze(den_p)).astype(float)
    u_type = 0
    for c_val in reversed(da):
        if abs(c_val) < 1e-9:
            u_type += 1
        else:
            break

    if u_stable:
        if u_type == 0:
            u_kp = float(na[-1] / da[-1])
            u_ess = (1.0 / (1.0 + u_kp)) * 100.0
        else:
            u_ess = 0.0
    else:
        u_ess = np.nan

    u_y_ss = None
    if u_stable:
        try:
            u_dc = float(np.real(ct.dcgain(uncomp_cl)))
            r0_val = float(res["r_vec"][0]) if len(res["r_vec"]) > 0 else 1.0
            if np.isfinite(u_dc) and abs(u_dc * r0_val) >= 1e-9:
                u_y_ss = u_dc * r0_val
        except Exception:
            u_y_ss = None

    u_specs = compute_step_specs(res["t"], res["y_step_uncomp"], u_stable, y_steady=u_y_ss)
    u_freq = compute_frequency_analysis(plant_tf, uncomp_cl, plant_tf)

    def _fmt(val: float, suffix: str = "", prec: int = 2) -> str:
        if val is None or np.isnan(val):
            return "N/A"
        if np.isinf(val):
            return f"∞{suffix}"
        return f"{val:.{prec}f}{suffix}"

    def _delta(v_before: float, v_after: float, suffix: str = "", prec: int = 2) -> str:
        if any(v is None or np.isnan(v) or np.isinf(v) for v in (v_before, v_after)):
            return "—"
        diff = float(v_after - v_before)
        if abs(diff) < 10.0 ** (-(prec + 1)):
            return "0"
        return f"{diff:+.{prec}f}{suffix}"

    def _stab_lbl(is_s: bool, is_m: bool) -> str:
        if lang == "tr":
            return "Kararlı" if is_s else ("Sınırda" if is_m else "Kararsız")
        return "Stable" if is_s else ("Marginal" if is_m else "Unstable")

    c_specs = res["step_specs"]
    u_ts = u_specs["ts"] if ts_mode == "2%" else u_specs.get("ts_5", np.nan)
    c_ts = c_specs["ts"] if ts_mode == "2%" else c_specs.get("ts_5", np.nan)
    ts_key = f"Settling Time ts ({ts_mode})" if lang == "en" else f"Yerleşme Süresi ts ({ts_mode})"

    k_m = "Metric" if lang == "en" else "Metrik"
    k_b = "Uncompensated (Before)" if lang == "en" else "Denetleyicisiz (Önce)"
    k_a = "Compensated (After)" if lang == "en" else "Denetleyicili (Sonra)"
    k_d = "Change (Δ)" if lang == "en" else "Değişim (Δ)"

    rows = [
        {
            k_m: "Closed-Loop Stability" if lang == "en" else "Kapalı Çevrim Kararlılığı",
            k_b: _stab_lbl(u_stable, u_marginal),
            k_a: _stab_lbl(res["is_stable"], res.get("is_marginal", False)),
            k_d: "Improved" if (not u_stable and res["is_stable"]) else ("—" if u_stable == res["is_stable"] else ("Degraded" if lang == "en" else "Bozuldu")),
        },
        {
            k_m: "System Type" if lang == "en" else "Sistem Tipi",
            k_b: f"Type {u_type}" if lang == "en" else f"Tip {u_type}",
            k_a: f"Type {res['sys_type']}" if lang == "en" else f"Tip {res['sys_type']}",
            k_d: f"{res['sys_type'] - u_type:+d}" if res["sys_type"] != u_type else "0",
        },
        {
            k_m: "Step Error (e_ss)" if lang == "en" else "Basamak Hatası (e_ss)",
            k_b: _fmt(u_ess, "%", 1),
            k_a: _fmt(res["ess_step_pct"], "%", 1),
            k_d: _delta(u_ess, res["ess_step_pct"], "%", 1),
        },
        {
            k_m: "Overshoot (%OS)" if lang == "en" else "Aşım (%OS)",
            k_b: _fmt(u_specs["os_pct"], "%", 1),
            k_a: _fmt(c_specs["os_pct"], "%", 1),
            k_d: _delta(u_specs["os_pct"], c_specs["os_pct"], "%", 1),
        },
        {
            k_m: "Rise Time (tr)" if lang == "en" else "Yükselme Süresi (tr)",
            k_b: _fmt(u_specs["tr"], " s", 2),
            k_a: _fmt(c_specs["tr"], " s", 2),
            k_d: _delta(u_specs["tr"], c_specs["tr"], " s", 2),
        },
        {
            k_m: ts_key,
            k_b: _fmt(u_ts, " s", 2),
            k_a: _fmt(c_ts, " s", 2),
            k_d: _delta(u_ts, c_ts, " s", 2),
        },
        {
            k_m: "Phase Margin (PM)" if lang == "en" else "Faz Payı (PM)",
            k_b: _fmt(u_freq["pm_deg"], "°", 1),
            k_a: _fmt(freq_data["pm_deg"], "°", 1),
            k_d: _delta(u_freq["pm_deg"], freq_data["pm_deg"], "°", 1),
        },
        {
            k_m: "Gain Margin (GM)" if lang == "en" else "Kazanç Payı (GM)",
            k_b: _fmt(u_freq["gm_db"], " dB", 1),
            k_a: _fmt(freq_data["gm_db"], " dB", 1),
            k_d: _delta(u_freq["gm_db"], freq_data["gm_db"], " dB", 1),
        },
        {
            k_m: "Bandwidth (BW -3dB)" if lang == "en" else "Bant Genişliği (BG -3dB)",
            k_b: _fmt(u_freq["bw_rad_s"], " rad/s", 2),
            k_a: _fmt(freq_data["bw_rad_s"], " rad/s", 2),
            k_d: _delta(u_freq["bw_rad_s"], freq_data["bw_rad_s"], " rad/s", 2),
        },
        {
            k_m: "Resonant Peak (Mr / DC)" if lang == "en" else "Rezonans Tepesi (Mr / DC)",
            k_b: _fmt(u_freq["mr_rel"], "", 2),
            k_a: _fmt(freq_data["mr_rel"], "", 2),
            k_d: _delta(u_freq["mr_rel"], freq_data["mr_rel"], "", 2),
        },
    ]
    if lang == "tr" and rows[0][k_d] == "Improved":
        rows[0][k_d] = "İyileşti"
    return rows


def generate_export_artifacts(
    plant_name: str,
    ctrl_desc: str,
    plant_tf: ct.TransferFunction,
    ctrl_tf: ct.TransferFunction,
    res: dict,
    freq_data: dict,
    delay_L: float = 0.0,
    ts_mode: str = "2%",
) -> dict:
    """
    Generates ready-to-run MATLAB (.m), Python (python-control), and Markdown lab summary
    matching the exact active plant, controller, delay, and analysis metrics.
    """
    num_p, den_p = ct.tfdata(plant_tf)
    num_c, den_c = ct.tfdata(ctrl_tf)
    np_str = _poly_vec_str(num_p)
    dp_str = _poly_vec_str(den_p)
    nc_str = _poly_vec_str(num_c)
    dc_str = _poly_vec_str(den_c)

    delay_m_line = (
        f"[num_d, den_d] = pade({delay_L:g}, 2); G = G * tf(num_d, den_d); % Time delay L={delay_L:g}s\n"
        if delay_L > 0.0
        else ""
    )
    matlab_code = (
        f"% ControlLab Studio — Auto-Generated MATLAB Verification Script\n"
        f"% Plant: {plant_name}\n"
        f"% Controller: {ctrl_desc}\n\n"
        f"G = tf([{np_str.replace(',', '')}], [{dp_str.replace(',', '')}]);\n"
        f"{delay_m_line}"
        f"C = tf([{nc_str.replace(',', '')}], [{dc_str.replace(',', '')}]);\n"
        f"L = series(C, G);\n"
        f"T = feedback(L, 1);\n\n"
        f"% Stability, Margins & Step Specifications\n"
        f"disp('Closed-Loop Poles:'); disp(pole(T));\n"
        f"[GM, PM, Wcg, Wcp] = margin(L);\n"
        f"fprintf('GM = %.2f dB, PM = %.2f deg, BW = %.3f rad/s\\n', 20*log10(GM), PM, bandwidth(T));\n"
        f"disp(stepinfo(T));\n\n"
        f"% Classical Plots\n"
        f"figure('Name','ControlLab Studio Verification');\n"
        f"subplot(2,2,1); rlocus(L); grid on; title('Root Locus');\n"
        f"subplot(2,2,2); margin(L); grid on;\n"
        f"subplot(2,2,3); nichols(L); ngrid; title('Nichols Chart');\n"
        f"subplot(2,2,4); step(T); grid on; title('Closed-Loop Step Response');\n"
    )

    delay_py_line = (
        f"num_d, den_d = ct.pade({delay_L:g}, 2)\nG = ct.series(G, ct.tf(num_d, den_d))  # Time delay L={delay_L:g}s\n"
        if delay_L > 0.0
        else ""
    )
    python_code = (
        f"# ControlLab Studio — Auto-Generated Python (python-control) Script\n"
        f"# Plant: {plant_name}\n"
        f"# Controller: {ctrl_desc}\n\n"
        f"import control as ct\n"
        f"import numpy as np\n"
        f"import matplotlib.pyplot as plt\n\n"
        f"G = ct.tf([{np_str}], [{dp_str}])\n"
        f"{delay_py_line}"
        f"C = ct.tf([{nc_str}], [{dc_str}])\n"
        f"L = ct.series(C, G)\n"
        f"T = ct.feedback(L, 1)\n\n"
        f"gm, pm, wcg, wcp = ct.margin(L)\n"
        f"print('Closed-Loop Poles:', ct.poles(T))\n"
        f"print(f'GM = {{20*np.log10(gm):.2f}} dB, PM = {{pm:.2f}} deg, BW = {{ct.bandwidth(T):.3f}} rad/s')\n"
        f"print('Step Info:', ct.step_info(T))\n\n"
        f"t, y = ct.step_response(T)\n"
        f"plt.figure(); plt.plot(t, y); plt.grid(True); plt.title('Closed-Loop Step Response'); plt.show()\n"
    )

    specs = res["step_specs"]
    ts_val = specs["ts"] if ts_mode == "2%" else specs.get("ts_5", np.nan)
    fmt = lambda v, s="": "N/A" if (v is None or np.isnan(v)) else ("∞" + s if np.isinf(v) else f"{v:.3f}{s}")
    poles_md = ", ".join(
        f"{np.real(p):.3f}" if abs(np.imag(p)) < 1e-4 else f"{np.real(p):.3f}{'+' if np.imag(p) >= 0 else '-'}j{abs(np.imag(p)):.3f}"
        for p in res["cl_poles"]
    )
    stab_status = "STABLE" if res["is_stable"] else ("MARGINAL" if res.get("is_marginal") else "UNSTABLE")
    markdown_report = (
        f"# ControlLab Studio — Engineering Analysis Report\n\n"
        f"- **Plant:** {plant_name}\n"
        f"- **Controller:** {ctrl_desc}\n"
        f"- **Time Delay:** `{delay_L:g} s`\n"
        f"- **Closed-Loop Stability:** **{stab_status}**\n"
        f"- **Closed-Loop Poles:** `{poles_md}`\n\n"
        f"## Key Performance Metrics\n\n"
        f"| Metric | Value |\n"
        f"| :--- | :--- |\n"
        f"| System Type | Type {res['sys_type']} |\n"
        f"| Position Constant (Kp) | {fmt(res['kp'])} |\n"
        f"| Velocity Constant (Kv) | {fmt(res['kv'])} |\n"
        f"| Steady-State Step Error (e_ss) | {fmt(res['ess_step_pct'], '%')} |\n"
        f"| Overshoot (%OS) | {fmt(specs['os_pct'], '%')} |\n"
        f"| Delay Time (td 50%) | {fmt(specs.get('td', np.nan), ' s')} |\n"
        f"| Rise Time (tr) | {fmt(specs['tr'], ' s')} |\n"
        f"| Settling Time (ts {ts_mode}) | {fmt(ts_val, ' s')} |\n"
        f"| Peak Time (tp) | {fmt(specs['tp'], ' s')} |\n"
        f"| Phase Margin (PM) | {fmt(freq_data['pm_deg'], '°')} |\n"
        f"| Gain Margin (GM) | {fmt(freq_data['gm_db'], ' dB')} |\n"
        f"| Closed-Loop Bandwidth (BW -3dB) | {fmt(freq_data['bw_rad_s'], ' rad/s')} |\n"
        f"| Resonant Peak (Mr / DC) | {fmt(freq_data['mr_rel'])} |\n"
        f"| Resonant Frequency (ωr) | {fmt(freq_data['wr_rad_s'], ' rad/s')} |\n"
    )

    return {
        "matlab_code": matlab_code,
        "python_code": python_code,
        "markdown_report": markdown_report,
    }