import control as ct
import numpy as np


def _count_nyquist_encirclements(
    open_loop: ct.TransferFunction,
    closed_loop: ct.TransferFunction | None = None,
) -> tuple[int, bool]:
    """
    Independently computes net clockwise encirclements N of (-1 + j0) via Cauchy's Argument Principle
    along a slightly right-shifted Bromwich/Nyquist contour Re(s) = +delta (0 < delta << 1).
    Shifting by +delta places all jw-axis open-loop and closed-loop poles strictly to the left of the
    contour so L(s) never hits infinity or (-1 + j0), giving exact N = Z_RHP - P_RHP.
    Also detects whether L(jw) passes directly through the critical point (-1 + j0).
    """
    ol_min = ct.minreal(open_loop, tol=1e-7, verbose=False)
    ol_poles = np.asarray(ct.poles(ol_min), dtype=complex)
    cl_sys = closed_loop if closed_loop is not None else ct.feedback(ol_min, 1)
    cl_poles = np.asarray(ct.poles(cl_sys), dtype=complex)

    passes_critical = bool(len(cl_poles) > 0 and np.any(np.abs(np.real(cl_poles)) <= 1e-5))

    all_poles = np.concatenate([ol_poles, cl_poles]) if (len(ol_poles) + len(cl_poles)) > 0 else np.array([], dtype=complex)
    nonzero_reals = [abs(float(np.real(p))) for p in all_poles if abs(float(np.real(p))) > 1e-5]
    delta = float(np.clip(0.1 * min(nonzero_reals), 1e-7, 1e-5)) if nonzero_reals else 1e-5

    # Build adaptive frequency grid refined around imaginary parts of all poles
    max_pole_mag = float(np.max(np.abs(all_poles))) if len(all_poles) > 0 else 10.0
    w_top = max(1e4, max_pole_mag * 200.0)
    R_inf = max(1e5, w_top * 20.0)

    w_parts = [
        np.array([0.0]),
        np.logspace(-6, np.log10(w_top), 2500),
    ]
    # Add fine local grids around every pole's imaginary frequency so sharp phase transitions are resolved
    pole_imags = [abs(float(np.imag(p))) for p in all_poles]
    for w0 in pole_imags:
        span = max(delta * 50.0, 0.05 * max(w0, 1.0))
        offsets = np.concatenate([-np.geomspace(delta * 0.2, span, 40)[::-1], np.array([0.0]), np.geomspace(delta * 0.2, span, 40)])
        local_w = w0 + offsets
        w_parts.append(local_w[local_w >= 0.0])

    w_grid = np.unique(np.concatenate(w_parts))
    pos_arr = delta + 1j * w_grid

    # Large right-half-plane semicircle connecting delta + j*w_top to delta - j*w_top
    angles_arc = np.linspace(0.5 * np.pi, -0.5 * np.pi, 160)
    inf_arc = delta + R_inf * np.exp(1j * angles_arc)
    # Connect pos_arr[-1] smoothly to inf_arc[0] along the vertical axis
    top_ext = delta + 1j * np.geomspace(w_top, R_inf, 120)[1:]
    neg_arr = np.conj(np.concatenate([pos_arr, top_ext])[::-1])

    full_contour = np.concatenate([pos_arr, top_ext, inf_arc, neg_arr])

    # Vectorized polynomial evaluation (much faster and numerically clean vs per-point ct.evalfr)
    num_l, den_l = ct.tfdata(ol_min)
    num_p = np.atleast_1d(np.squeeze(num_l)).astype(complex)
    den_p = np.atleast_1d(np.squeeze(den_l)).astype(complex)

    L_vals = np.polyval(num_p, full_contour) / np.polyval(den_p, full_contour)
    shifted = L_vals + 1.0 + 0j

    angles = np.unwrap(np.angle(shifted))
    net_angle_change = float(angles[-1] - angles[0])
    n_cw = int(np.round(-net_angle_change / (2.0 * np.pi)))
    return n_cw, passes_critical


def compute_frequency_analysis(
    open_loop: ct.TransferFunction,
    closed_loop: ct.TransferFunction,
    plant_tf: ct.TransferFunction,
) -> dict:
    """Computes Bode margins and independent geometric Nyquist encirclement stability."""
    gm, pm, wcg, wcp = ct.margin(open_loop)
    gm_db = float(20.0 * np.log10(gm)) if (gm is not None and not np.isnan(gm) and gm > 0 and not np.isinf(gm)) else np.inf
    pm_deg = float(pm) if (pm is not None and not np.isnan(pm)) else np.nan

    # Adaptive Bode frequency range covering slow and fast dynamics
    all_roots = np.concatenate([np.asarray(ct.poles(open_loop), dtype=complex), np.asarray(ct.zeros(open_loop), dtype=complex)])
    nz_mags = [abs(r) for r in all_roots if abs(r) > 1e-5]
    w_min = min(1e-2, min(nz_mags) * 0.05) if nz_mags else 1e-2
    w_max = max(1e3, max(nz_mags) * 20.0) if nz_mags else 1e3

    omega_bode = np.logspace(np.log10(w_min), np.log10(w_max), 500)
    resp_ol = ct.frequency_response(open_loop, omega_bode)
    mag_ol = np.squeeze(resp_ol.magnitude)
    phase_ol = np.squeeze(resp_ol.phase)
    mag_db = 20.0 * np.log10(np.maximum(mag_ol, 1e-12))
    phase_deg = np.unwrap(phase_ol) * (180.0 / np.pi)

    resp_un = ct.frequency_response(plant_tf, omega_bode)
    mag_un = np.squeeze(resp_un.magnitude)
    phase_un = np.squeeze(resp_un.phase)
    mag_db_uncomp = 20.0 * np.log10(np.maximum(mag_un, 1e-12))
    phase_deg_uncomp = np.unwrap(phase_un) * (180.0 / np.pi)

    omega_nyq = np.logspace(np.log10(w_min * 0.1), np.log10(w_max), 800)
    resp_1d = np.squeeze(ct.frequency_response(open_loop, omega_nyq).frdata)
    nyq_real = np.real(resp_1d)
    nyq_imag = np.imag(resp_1d)

    ol_poles = np.asarray(ct.poles(open_loop), dtype=complex)
    p_rhp = int(np.sum(np.real(ol_poles) > 1e-5))
    n_cw, passes_critical = _count_nyquist_encirclements(open_loop, closed_loop)
    z_rhp = int(max(0, n_cw + p_rhp))

    # Compute Closed-Loop Frequency Response |T(jw)|, Resonant Peak (Mr), Resonant Freq (wr), & -3 dB Bandwidth (BW)
    cl_resp_obj = ct.frequency_response(closed_loop, omega_bode)
    cl_mag_lin = np.squeeze(cl_resp_obj.magnitude)
    cl_phase_rad = np.squeeze(cl_resp_obj.phase)
    cl_mag_db = 20.0 * np.log10(np.maximum(cl_mag_lin, 1e-12))
    cl_phase_deg = np.unwrap(cl_phase_rad) * (180.0 / np.pi)

    try:
        uncomp_cl = ct.feedback(plant_tf, 1)
        cl_un_mag = np.squeeze(ct.frequency_response(uncomp_cl, omega_bode).magnitude)
        cl_mag_db_uncomp = 20.0 * np.log10(np.maximum(cl_un_mag, 1e-12))
    except Exception:
        cl_mag_db_uncomp = np.full_like(omega_bode, np.nan)

    bw_rad_s = np.nan
    cl_dc_mag = np.nan
    cl_dc_db = np.nan
    mr_abs = np.nan
    mr_db = np.nan
    mr_rel = np.nan
    mr_rel_db = np.nan
    wr_rad_s = np.nan
    has_resonance = False

    try:
        cl_poles = np.asarray(ct.poles(closed_loop), dtype=complex)
        cl_is_stable = bool(len(cl_poles) == 0 or np.all(np.real(cl_poles) < -1e-5))
        if cl_is_stable:
            num_cl, den_cl = ct.tfdata(closed_loop)
            nc = np.atleast_1d(np.squeeze(num_cl)).astype(complex)
            dc = np.atleast_1d(np.squeeze(den_cl)).astype(complex)
            if abs(dc[-1]) > 1e-12:
                dc_val = float(abs(nc[-1] / dc[-1]))
            else:
                dc_val = float(cl_mag_lin[0])
            cl_dc_mag = dc_val
            cl_dc_db = float(20.0 * np.log10(max(dc_val, 1e-12)))

            # Locate and refine resonant peak (Mr, wr)
            peak_idx = int(np.argmax(cl_mag_lin))
            mag_peak = float(cl_mag_lin[peak_idx])
            w_peak = float(omega_bode[peak_idx])
            if 0 < peak_idx < len(omega_bode) - 1:
                w_fine = np.logspace(
                    np.log10(omega_bode[peak_idx - 1]),
                    np.log10(omega_bode[peak_idx + 1]),
                    200,
                )
                s_fine = 1j * w_fine
                m_fine = np.abs(np.polyval(nc, s_fine) / np.polyval(dc, s_fine))
                f_idx = int(np.argmax(m_fine))
                if float(m_fine[f_idx]) >= mag_peak:
                    mag_peak = float(m_fine[f_idx])
                    w_peak = float(w_fine[f_idx])

            if dc_val > 1e-6:
                if peak_idx > 0 and mag_peak > dc_val * 1.001:
                    has_resonance = True
                    mr_abs = mag_peak
                    mr_rel = mag_peak / dc_val
                    wr_rad_s = w_peak
                else:
                    has_resonance = False
                    mr_abs = dc_val
                    mr_rel = 1.0
                    wr_rad_s = 0.0
                mr_db = float(20.0 * np.log10(max(mr_abs, 1e-12)))
                mr_rel_db = float(20.0 * np.log10(max(mr_rel, 1e-12)))

                # -3.01 dB bandwidth below DC gain
                thresh = dc_val / np.sqrt(2.0)
                below = np.where(cl_mag_lin < thresh)[0]
                if len(below) > 0 and below[0] > 0:
                    k = int(below[0])
                    m0, m1 = float(cl_mag_lin[k - 1]), float(cl_mag_lin[k])
                    w0, w1 = float(omega_bode[k - 1]), float(omega_bode[k])
                    frac = (thresh - m0) / (m1 - m0) if abs(m1 - m0) > 1e-12 else 0.0
                    bw_rad_s = float(w0 + frac * (w1 - w0))
            else:
                # Bandpass / zero-DC system: report peak magnitude & frequency without DC normalization
                mr_abs = mag_peak
                mr_db = float(20.0 * np.log10(max(mr_abs, 1e-12)))
                wr_rad_s = w_peak
                has_resonance = bool(mag_peak > 1e-6)
    except Exception:
        pass

    return {
        "gm": float(gm) if gm is not None else np.nan,
        "gm_db": gm_db,
        "pm_deg": pm_deg,
        "wcg": float(wcg) if wcg is not None else np.nan,
        "wcp": float(wcp) if wcp is not None else np.nan,
        "bw_rad_s": bw_rad_s,
        "cl_dc_mag": cl_dc_mag,
        "cl_dc_db": cl_dc_db,
        "mr_abs": mr_abs,
        "mr_db": mr_db,
        "mr_rel": mr_rel,
        "mr_rel_db": mr_rel_db,
        "wr_rad_s": wr_rad_s,
        "has_resonance": has_resonance,
        "omega_bode": omega_bode,
        "mag_db": mag_db,
        "phase_deg": phase_deg,
        "mag_db_uncomp": mag_db_uncomp,
        "phase_deg_uncomp": phase_deg_uncomp,
        "cl_mag_lin": cl_mag_lin,
        "cl_mag_db": cl_mag_db,
        "cl_phase_deg": cl_phase_deg,
        "cl_mag_db_uncomp": cl_mag_db_uncomp,
        "nyq_real": nyq_real,
        "nyq_imag": nyq_imag,
        "p_rhp": p_rhp,
        "z_rhp": z_rhp,
        "n_cw": n_cw,
        "passes_critical": passes_critical,
    }


def compute_nichols_contours(
    m_db_levels: tuple[float, ...] = (-6.0, -3.0, 0.0, 1.0, 2.0, 3.0, 6.0),
    phase_shift_deg: float = 0.0,
) -> list[dict]:
    """
    Generates closed-loop Constant-M (magnitude) contours mapped onto the Nichols
    open-loop (Phase deg, Magnitude dB) plane around (-180° + phase_shift_deg, 0 dB).
    """
    contours: list[dict] = []
    for m_db in m_db_levels:
        if abs(m_db) < 1e-9:
            # M = 1 (0 dB): Re(L) = -0.5 vertical line in L-plane
            y_pos = np.geomspace(1e-3, 30.0, 90)[::-1]
            y_neg = -np.geomspace(1e-3, 30.0, 90)
            y_vals = np.concatenate([y_pos, np.array([0.0]), y_neg])
            L_vals = -0.5 + 1j * y_vals
        else:
            M = float(10.0 ** (m_db / 20.0))
            denom = M * M - 1.0
            xc = -(M * M) / denom
            R = abs(M / denom)
            if M > 1.0:
                theta = np.linspace(0.0, 2.0 * np.pi, 220)
            else:
                theta = np.linspace(1e-3, 2.0 * np.pi - 1e-3, 220)
            L_vals = xc + R * np.cos(theta) + 1j * R * np.sin(theta)

        mag_db = 20.0 * np.log10(np.maximum(np.abs(L_vals), 1e-12))
        ang_deg = np.angle(L_vals) * (180.0 / np.pi)
        ang_deg = np.where(ang_deg > 0.0, ang_deg - 360.0, ang_deg) + float(phase_shift_deg)
        lbl = f"{m_db:+g} dB" if m_db != 0 else "0 dB"
        contours.append({
            "m_db": float(m_db),
            "label": lbl,
            "phase_deg": ang_deg,
            "mag_db": mag_db,
        })
    return contours


def compute_bode_asymptotes(sys_tf: ct.TransferFunction, omega: np.ndarray) -> dict:
    """
    Decomposes a transfer function into canonical Bode factors (gain K_B, origin s^q,
    real 1st-order poles/zeros, and complex 2nd-order pairs), computing exact factor
    curves, corner/break frequencies, and straight-line Bode magnitude & phase asymptotes.
    """
    w = np.asarray(omega, dtype=float)
    sys_min = ct.minreal(sys_tf, tol=1e-7, verbose=False)
    num_raw, den_raw = ct.tfdata(sys_min)
    num = np.atleast_1d(np.squeeze(num_raw)).astype(float)
    den = np.atleast_1d(np.squeeze(den_raw)).astype(float)

    # Trim leading near-zeros
    while len(num) > 1 and abs(num[0]) < 1e-12:
        num = num[1:]
    while len(den) > 1 and abs(den[0]) < 1e-12:
        den = den[1:]

    if np.all(np.abs(num) < 1e-12):
        zeros_arr = np.full_like(w, -240.0)
        return {
            "k_bode": 0.0,
            "origin_order": 0,
            "asymp_mag_db": zeros_arr,
            "asymp_phase_deg": np.zeros_like(w),
            "exact_mag_db": zeros_arr,
            "exact_phase_deg": np.zeros_like(w),
            "corners": [],
            "factors": [],
        }

    resp = ct.frequency_response(sys_min, w)
    exact_mag_db = 20.0 * np.log10(np.maximum(np.squeeze(resp.magnitude), 1e-12))
    exact_phase_deg = np.unwrap(np.squeeze(resp.phase)) * (180.0 / np.pi)

    z_roots = np.roots(num) if len(num) > 1 else np.array([], dtype=complex)
    p_roots = np.roots(den) if len(den) > 1 else np.array([], dtype=complex)

    def _split_roots(roots_arr: np.ndarray):
        origin_cnt = 0
        reals: list[float] = []
        quads: list[tuple[float, float]] = []  # (wn, zeta)
        used = np.zeros(len(roots_arr), dtype=bool)
        for i, r in enumerate(roots_arr):
            if used[i]:
                continue
            if abs(r) < 1e-6:
                origin_cnt += 1
                used[i] = True
            elif abs(np.imag(r)) < 1e-5 * max(1.0, abs(r)):
                reals.append(float(np.real(r)))
                used[i] = True
            else:
                # Find conjugate partner
                used[i] = True
                best_j = -1
                best_dist = np.inf
                for j in range(i + 1, len(roots_arr)):
                    if not used[j]:
                        d = abs(roots_arr[j] - np.conj(r))
                        if d < best_dist:
                            best_dist = d
                            best_j = j
                if best_j >= 0:
                    used[best_j] = True
                wn_q = float(abs(r))
                zeta_q = float(-np.real(r) / wn_q)
                quads.append((wn_q, zeta_q))
        return origin_cnt, reals, quads

    m0, z_reals, z_quads = _split_roots(z_roots)
    n0, p_reals, p_quads = _split_roots(p_roots)
    q_origin = int(m0 - n0)

    # Compute canonical Bode gain constant K_B = lowest non-zero num coeff / lowest non-zero den coeff
    nz_num = [c for c in reversed(num) if abs(c) > 1e-11]
    nz_den = [c for c in reversed(den) if abs(c) > 1e-11]
    k_bode = float(nz_num[0] / nz_den[0]) if (nz_num and nz_den) else 1.0

    def _phase_ramp(w_arr: np.ndarray, wc: float, final_deg: float) -> np.ndarray:
        """Standard straight-line Bode phase approximation over [0.1*wc, 10*wc]."""
        lo, hi = 0.1 * wc, 10.0 * wc
        out = np.zeros_like(w_arr)
        mid = (w_arr > lo) & (w_arr < hi)
        out[mid] = final_deg * (np.log10(w_arr[mid] / lo) / 2.0)
        out[w_arr >= hi] = final_deg
        return out

    factors: list[dict] = []
    corners: list[dict] = []

    total_asymp_mag = np.zeros_like(w)
    total_asymp_phase = np.zeros_like(w)

    # 1. Constant Bode Gain K_B
    k_mag = np.full_like(w, 20.0 * np.log10(max(abs(k_bode), 1e-12)))
    k_phase = np.full_like(w, 0.0 if k_bode >= 0.0 else -180.0)
    total_asymp_mag += k_mag
    total_asymp_phase += k_phase
    factors.append({
        "label": f"Gain K_B = {k_bode:.4g}",
        "kind": "gain",
        "w_c": np.nan,
        "mag_db": k_mag,
        "phase_deg": k_phase,
        "asymp_mag_db": k_mag,
    })

    # 2. Origin Integrators / Differentiators (j*omega)^q
    if q_origin != 0:
        orig_mag = 20.0 * q_origin * np.log10(np.maximum(w, 1e-12))
        orig_phase = np.full_like(w, 90.0 * q_origin)
        total_asymp_mag += orig_mag
        total_asymp_phase += orig_phase
        orig_lbl = (
            f"Differentiator (jω)^{q_origin}" if q_origin > 1
            else ("Differentiator (jω)" if q_origin == 1
                  else ("Integrator 1/(jω)" if q_origin == -1 else f"Integrator 1/(jω)^{abs(q_origin)}"))
        )
        factors.append({
            "label": orig_lbl,
            "kind": "origin",
            "w_c": 0.0,
            "mag_db": orig_mag,
            "phase_deg": orig_phase,
            "asymp_mag_db": orig_mag,
        })

    # 3. Real Zeros: (1 - jw/r) where r is the root (for LHP r=-a -> 1 + jw/a; for RHP r=+a -> 1 - jw/a)
    for r_val in sorted(z_reals, key=lambda x: abs(x)):
        wc = abs(r_val)
        is_rhp = r_val > 0.0
        resp_f = 1.0 - (1j * w) / r_val
        f_mag = 20.0 * np.log10(np.maximum(np.abs(resp_f), 1e-12))
        f_phase = np.unwrap(np.angle(resp_f)) * (180.0 / np.pi)
        a_mag = np.where(w <= wc, 0.0, 20.0 * np.log10(w / wc))
        a_phase = _phase_ramp(w, wc, -90.0 if is_rhp else 90.0)
        total_asymp_mag += a_mag
        total_asymp_phase += a_phase
        lbl = f"Zero (1 {'-' if is_rhp else '+'} jω/{wc:.3g})"
        factors.append({
            "label": lbl,
            "kind": "zero",
            "w_c": wc,
            "mag_db": f_mag,
            "phase_deg": f_phase,
            "asymp_mag_db": a_mag,
        })
        corners.append({
            "w_c": wc,
            "kind": "RHP Zero" if is_rhp else "Real Zero",
            "label": lbl,
            "slope_delta": "+20 dB/dec",
            "zeta": np.nan,
        })

    # 4. Real Poles: 1 / (1 - jw/r)
    for r_val in sorted(p_reals, key=lambda x: abs(x)):
        wc = abs(r_val)
        is_rhp = r_val > 0.0
        resp_f = 1.0 / (1.0 - (1j * w) / r_val)
        f_mag = 20.0 * np.log10(np.maximum(np.abs(resp_f), 1e-12))
        f_phase = np.unwrap(np.angle(resp_f)) * (180.0 / np.pi)
        a_mag = np.where(w <= wc, 0.0, -20.0 * np.log10(w / wc))
        a_phase = _phase_ramp(w, wc, 90.0 if is_rhp else -90.0)
        total_asymp_mag += a_mag
        total_asymp_phase += a_phase
        lbl = f"Pole 1/(1 {'-' if is_rhp else '+'} jω/{wc:.3g})"
        factors.append({
            "label": lbl,
            "kind": "pole",
            "w_c": wc,
            "mag_db": f_mag,
            "phase_deg": f_phase,
            "asymp_mag_db": a_mag,
        })
        corners.append({
            "w_c": wc,
            "kind": "RHP Pole" if is_rhp else "Real Pole",
            "label": lbl,
            "slope_delta": "-20 dB/dec",
            "zeta": np.nan,
        })

    # 5. Complex Conjugate Quadratic Zeros: (1 + 2*zeta*(jw/wn) + (jw/wn)^2)
    for wn_q, zeta_q in sorted(z_quads, key=lambda x: x[0]):
        u = w / wn_q
        resp_f = (1.0 - u * u) + 1j * (2.0 * zeta_q * u)
        f_mag = 20.0 * np.log10(np.maximum(np.abs(resp_f), 1e-12))
        f_phase = np.unwrap(np.angle(resp_f)) * (180.0 / np.pi)
        a_mag = np.where(w <= wn_q, 0.0, 40.0 * np.log10(w / wn_q))
        a_phase = _phase_ramp(w, wn_q, -180.0 if zeta_q < 0.0 else 180.0)
        total_asymp_mag += a_mag
        total_asymp_phase += a_phase
        lbl = f"2nd-Order Zero (ωn={wn_q:.3g}, ζ={zeta_q:.2f})"
        factors.append({
            "label": lbl,
            "kind": "quad_zero",
            "w_c": wn_q,
            "mag_db": f_mag,
            "phase_deg": f_phase,
            "asymp_mag_db": a_mag,
        })
        corners.append({
            "w_c": wn_q,
            "kind": "Complex Zero Pair",
            "label": lbl,
            "slope_delta": "+40 dB/dec",
            "zeta": zeta_q,
        })

    # 6. Complex Conjugate Quadratic Poles: 1 / (1 + 2*zeta*(jw/wn) + (jw/wn)^2)
    for wn_q, zeta_q in sorted(p_quads, key=lambda x: x[0]):
        u = w / wn_q
        resp_f = 1.0 / ((1.0 - u * u) + 1j * (2.0 * zeta_q * u))
        f_mag = 20.0 * np.log10(np.maximum(np.abs(resp_f), 1e-12))
        f_phase = np.unwrap(np.angle(resp_f)) * (180.0 / np.pi)
        a_mag = np.where(w <= wn_q, 0.0, -40.0 * np.log10(w / wn_q))
        a_phase = _phase_ramp(w, wn_q, 180.0 if zeta_q < 0.0 else -180.0)
        total_asymp_mag += a_mag
        total_asymp_phase += a_phase
        lbl = f"2nd-Order Pole (ωn={wn_q:.3g}, ζ={zeta_q:.2f})"
        factors.append({
            "label": lbl,
            "kind": "quad_pole",
            "w_c": wn_q,
            "mag_db": f_mag,
            "phase_deg": f_phase,
            "asymp_mag_db": a_mag,
        })
        corners.append({
            "w_c": wn_q,
            "kind": "Complex Pole Pair",
            "label": lbl,
            "slope_delta": "-40 dB/dec",
            "zeta": zeta_q,
        })

    # Align asymptotic phase by integer multiples of 360° so it overlays exact unwrapped phase cleanly
    if len(w) > 0:
        phase_diff0 = float(exact_phase_deg[0] - total_asymp_phase[0])
        k_wrap = float(np.round(phase_diff0 / 360.0))
        total_asymp_phase = total_asymp_phase + 360.0 * k_wrap

    corners.sort(key=lambda c: c["w_c"])

    return {
        "k_bode": k_bode,
        "origin_order": q_origin,
        "asymp_mag_db": total_asymp_mag,
        "asymp_phase_deg": total_asymp_phase,
        "exact_mag_db": exact_mag_db,
        "exact_phase_deg": exact_phase_deg,
        "corners": corners,
        "factors": factors,
    }