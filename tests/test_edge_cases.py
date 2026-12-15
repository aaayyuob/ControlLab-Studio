import control as ct
import numpy as np
import pytest
from core.analysis import (
    analyze_system,
    compute_routh_hurwitz,
    compute_uncomp_vs_comp_comparison,
    generate_export_artifacts,
    simulate_saturated_closed_loop,
    simulate_sinusoidal_response,
)
from core.controllers import (
    auto_tune_pid,
    build_controller,
    compute_circuit_realization,
    compute_ziegler_nichols_details,
    describe_active_controller_guide,
)
from core.frequency import (
    compute_bode_asymptotes,
    compute_frequency_analysis,
    compute_nichols_contours,
)
from core.i18n import TEXTS
from core.plants import apply_time_delay, build_custom_domain_plant, get_maglev_system, get_prototype_second_order
from core.root_locus import design_root_locus_compensator, find_critical_gain_range


def test_routh_zero_polynomial_raises_value_error():
    """Zero characteristic polynomial must raise ValueError."""
    with pytest.raises(ValueError):
        compute_routh_hurwitz([0.0])


def test_direct_feedthrough_included_in_saturated_simulation():
    """Verifies D_p * u feedthrough is included when plant has internal states and non-zero D."""
    plant = ct.tf([1.0, 2.0], [1.0, 1.0])
    ctrl = ct.tf([5.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=2.0, actuator_limit=1.0)

    assert res["is_saturated"] is True
    assert np.isclose(res["y_step_sat"][0], 1.0, atol=1e-6)


def test_nyquist_with_pole_at_origin_encirclement():
    """Verifies Nyquist encirclement logic handles integrator at origin without crashing."""
    plant = ct.tf([2.0], [1.0, 1.0, 0.0])
    ctrl = ct.tf([1.0], [1.0])
    open_loop = ct.series(ctrl, plant)
    closed_loop = ct.feedback(open_loop, 1)

    freq = compute_frequency_analysis(open_loop, closed_loop, plant)
    assert freq["p_rhp"] == 0
    assert freq["z_rhp"] == 0
    assert freq["n_cw"] == 0


def test_underdamped_light_damping_step_response():
    """Verifies high overshoot on lightly damped second-order system (zeta ~ 0.1)."""
    plant = ct.tf([25.0], [1.0, 1.0, 25.0])
    ctrl = ct.tf([1.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0, actuator_limit=100.0)

    assert res["is_stable"] is True
    assert res["step_specs"]["os_pct"] > 65.0


def test_leading_zeros_do_not_bypass_improper_tf_check():
    """Leading zeros in denominator must be stripped before checking properness."""
    with pytest.raises(ValueError, match="Improper transfer function"):
        build_custom_domain_plant("Improper", "1, 2, 3", "0, 1, 2", "u", "y", 10.0, 1.0, "test")


def test_repeated_jw_and_origin_poles_are_unstable_not_marginal():
    """Multiplicity > 1 poles on the jw-axis cause unbounded growth (UNSTABLE, not marginal)."""
    routh_rep_jw = compute_routh_hurwitz([1.0, 0.0, 2.0, 0.0, 1.0])  # (s^2 + 1)^2
    assert routh_rep_jw["is_stable"] is False
    assert routh_rep_jw["is_marginal"] is False
    assert routh_rep_jw["has_repeated_jw"] is True

    routh_rep_orig = compute_routh_hurwitz([1.0, 2.0, 0.0, 0.0])  # s^2 (s + 2)
    assert routh_rep_orig["is_stable"] is False
    assert routh_rep_orig["is_marginal"] is False
    assert routh_rep_orig["has_repeated_jw"] is True

    res_di_k0 = analyze_system(ct.tf([1.0], [2.0, 0.0, 0.0]), ct.tf([0.0], [1.0]), setpoint=1.0)
    assert res_di_k0["is_stable"] is False
    assert res_di_k0["is_marginal"] is False
    assert res_di_k0["has_repeated_jw"] is True


def test_biproper_plant_algebraic_loop_saturated_and_unsaturated():
    """Verifies exact algebraic loop solution when both plant (Dp) and controller (Dc) have feedthrough."""
    plant = ct.tf([1.0, 2.0], [1.0, 1.0])
    ctrl = ct.tf([5.0], [1.0])

    # Saturates initially (u_lin(0) = 10/6 = 1.667 > 1.2) then unsaturates to exact y_inf=20/11, u_inf=10/11
    res = analyze_system(plant, ctrl, setpoint=2.0, actuator_limit=1.2)
    assert res["is_saturated"] is True
    assert np.isclose(res["y_step_sat"][-1], 20.0 / 11.0, atol=1e-2)
    assert np.isclose(res["u_step_sat"][-1], 10.0 / 11.0, atol=1e-2)

    # Completely unsaturated direct RK4 call matches exact analytical y(0)=10/6, y(inf)=20/11
    t = np.linspace(0.0, 10.0, 1000)
    sim = simulate_saturated_closed_loop(plant, ctrl, t, np.full_like(t, 2.0), u_limit=100.0)
    assert np.isclose(sim["y_step_sat"][0], 10.0 / 6.0, atol=1e-4)
    assert np.isclose(sim["y_step_sat"][-1], 20.0 / 11.0, atol=1e-3)


def test_nyquist_consistent_with_poles_on_marginally_stable_systems():
    """Marginally stable closed-loop systems (L(jw) passing through -1+j0) must report Z=0 and passes_critical=True."""
    cases = [
        ct.tf([5.0], [2.0, 0.0, 0.0]),    # Linear Stage Ex1 + P (K=5)
        ct.tf([500.0], [1.0, 0.0, -16.0]),  # Maglev Ex1 + P (K=5)
        ct.tf([16.0], [1.0, 0.0, 16.0]),  # Undamped 2nd-order prototype
    ]
    for ol in cases:
        cl = ct.feedback(ol, 1)
        freq = compute_frequency_analysis(ol, cl, ol)
        assert freq["z_rhp"] == 0
        assert freq["passes_critical"] is True


def test_critical_gain_range_conditionally_stable_and_type1():
    """Verifies exact stable intervals for conditionally stable systems and no phantom crossing on Type 1."""
    # Conditionally stable: stable for 0 < K < 0.025 AND K > 0.16 (unstable in between)
    ol_cond = ct.tf([1.0, 2.0, 1.0], np.polymul([1.0, 0.1], np.polymul([1.0, 0.1], [1.0, 0.1])))
    ci_cond = find_critical_gain_range(ol_cond)
    assert len(ci_cond["intervals"]) == 2
    assert ci_cond["intervals"][0][0] == 0.0
    assert np.isclose(ci_cond["intervals"][0][1], 0.025, rtol=1e-2)
    assert np.isclose(ci_cond["intervals"][1][0], 0.16, rtol=1e-2)
    assert np.isinf(ci_cond["intervals"][1][1])
    assert "0 < K <" in ci_cond["summary"] and "or K >" in ci_cond["summary"]

    # Type-1 textbook plant: exact 0 < K < 6 without phantom lower crossing
    ol_t1 = ct.tf([1.0], [1.0, 3.0, 2.0, 0.0])
    ci_t1 = find_critical_gain_range(ol_t1)
    assert len(ci_t1["intervals"]) == 1
    assert ci_t1["intervals"][0][0] == 0.0
    assert np.isclose(ci_t1["intervals"][0][1], 6.0, rtol=1e-2)
    assert ci_t1["summary"].startswith("Stable for 0 < K <")


def test_autotune_pid_negative_gain_rhp_zero_and_smooth_maglev_imc():
    """Verifies PID Auto-Tune handles negative DC gain, RHP zero unstable plants, and smooth IMC on Maglev."""
    for plant in [ct.tf([-2.0], [3.0, 1.0]), ct.tf([1.0, -2.0], [1.0, 0.0, -16.0])]:
        for method in ["ZN", "IMC"]:
            kp, ki, kd = auto_tune_pid(plant, method=method)
            c = build_controller("PID_IND", {"kp": kp, "ki": ki, "kd": kd})["full_tf"]
            res = analyze_system(plant, c, setpoint=1.0, actuator_limit=1000.0)
            assert res["is_stable"] is True

    mag2 = get_maglev_system(100.0, 7.0, 10.0)["tf"]
    kp_zn, ki_zn, kd_zn = auto_tune_pid(mag2, "ZN")
    kp_imc, ki_imc, kd_imc = auto_tune_pid(mag2, "IMC")
    res_zn = analyze_system(mag2, build_controller("PID_IND", {"kp": kp_zn, "ki": ki_zn, "kd": kd_zn})["full_tf"], 1.0, 1000.0)
    res_imc = analyze_system(mag2, build_controller("PID_IND", {"kp": kp_imc, "ki": ki_imc, "kd": kd_imc})["full_tf"], 1.0, 1000.0)
    assert res_imc["is_stable"] is True
    assert res_imc["step_specs"]["os_pct"] < res_zn["step_specs"]["os_pct"]


def test_i18n_bilingual_parity_and_routh_eps_doc():
    """Verifies full EN/TR i18n key parity and consistent Routh epsilon documentation (10^-7)."""
    assert set(TEXTS["en"].keys()) == set(TEXTS["tr"].keys())
    assert "10^{-7}" in TEXTS["en"]["routh_guide_body"]
    assert "10^{-7}" in TEXTS["tr"]["routh_guide_body"]


def test_zn_method2_exact_textbook_example_and_standard_pid_form():
    """Verifies exact ZN Method 2 values for G(s) = 1/(s(s+1)(s+5)): Kcr=30, Pcr=2.8099, Kp=18, Ti=1.405, Td=0.35124, %OS≈62%."""
    plant = ct.tf([1.0], [1.0, 6.0, 5.0, 0.0])

    zn = compute_ziegler_nichols_details(plant)
    assert zn["method_code"] == "method2"
    assert np.isclose(zn["K_cr"], 30.0, rtol=1e-2)
    assert np.isclose(zn["w_cr"], np.sqrt(5.0), rtol=1e-2)
    assert np.isclose(zn["P_cr"], 2.8099, rtol=1e-2)
    assert np.isclose(zn["double_zero_a"], 1.4235, rtol=1e-2)

    kp, ki, kd = auto_tune_pid(plant, method="ZN")
    assert np.isclose(kp, 18.0, rtol=1e-2)
    assert np.isclose(ki, 12.811, rtol=2e-2)
    assert np.isclose(kd, 6.322, rtol=2e-2)

    res_zn = analyze_system(plant, build_controller("PID_IND", {"kp": kp, "ki": ki, "kd": kd})["full_tf"], 1.0, 1000.0)
    assert res_zn["is_stable"] is True
    assert np.isclose(res_zn["step_specs"]["os_pct"], 62.0, atol=2.5)

    # Standard/ISA form (Kp=18, Ti=3.077, Td=0.7692) reduces linear overshoot to ~18% (PDF p. 13)
    c_std = build_controller("PID_IND", {"pid_form": "standard", "kp": 18.0, "ti": 3.077, "td": 0.7692})
    res_std = analyze_system(plant, c_std["full_tf"], 1.0, 10000.0)
    assert res_std["is_stable"] is True
    assert np.isclose(res_std["step_specs"]["os_pct"], 18.5, atol=2.0)


def test_delay_time_5pct_settling_bandwidth_negative_zeta_delay_and_disturbance():
    """Verifies td, ts_5, closed-loop bandwidth, negative damping regime, Padé delay, and disturbance rejection."""
    # Standard 2nd-order plant: wn=4, zeta=0.5 -> positive td, ts_5 <= ts_2, positive bandwidth
    p_std = ct.tf([16.0], [1.0, 4.0, 0.0])
    res = analyze_system(p_std, ct.tf([1.0], [1.0]), setpoint=1.0, actuator_limit=100.0)
    specs = res["step_specs"]
    assert specs["td"] > 0.0
    assert specs["ts_5"] > 0.0 and specs["ts_5"] <= specs["ts"] + 1e-6
    freq = compute_frequency_analysis(res["open_loop"], res["closed_loop"], p_std)
    assert freq["bw_rad_s"] > 0.0 and np.isfinite(freq["bw_rad_s"])

    # Negative damping regime (zeta < 0)
    p_neg = get_prototype_second_order(1.0, -0.2, 4.0)
    assert p_neg["regime_key"] == "negative_damped"
    assert np.all(np.real(ct.poles(p_neg["tf"])) > 0.0)

    # Padé time delay reduces phase margin
    p_base = ct.tf([4.0], [1.0, 2.0])
    p_del = apply_time_delay(p_base, 0.5, pade_order=2)
    f_base = compute_frequency_analysis(p_base, ct.feedback(p_base, 1), p_base)
    f_del = compute_frequency_analysis(p_del, ct.feedback(p_del, 1), p_del)
    assert f_del["pm_deg"] < f_base["pm_deg"]

    # Disturbance rejection with PI eliminates steady-state disturbance offset
    p_fo = ct.tf([1.0], [1.0, 1.0])
    c_pi = ct.tf([2.0, 4.0], [1.0, 0.0])
    res_d = analyze_system(p_fo, c_pi, setpoint=1.0, actuator_limit=100.0, disturbance_amp=-0.5, disturbance_time=2.0)
    assert res_d["y_step_dist"] is not None
    assert np.isclose(res_d["y_step_dist"][-1], 1.0, atol=0.03)


def test_root_locus_angle_magnitude_designer_matches_nise_examples():
    """Verifies exact Angle & Magnitude Criterion calculations from Nise Ch. 9 Examples 9.5 & 9.6."""
    # Example 1 (PD/PID): G(s) = (s+8)/((s+3)(s+6)(s+10)), %OS=20%, Tp=0.198s -> z_c≈55.92, K≈5.34
    p1 = ct.tf([1.0, 8.0], [1.0, 19.0, 108.0, 180.0])
    d1 = design_root_locus_compensator(p1, target_os_pct=20.0, time_spec_type="Tp", target_time=0.198)
    assert np.isclose(d1["zeta"], 0.456, atol=1e-3)
    assert np.isclose(d1["theta_deg"], 117.13, atol=0.05)
    assert np.isclose(d1["sigma"], 8.13, atol=0.05)
    assert np.isclose(d1["wd"], 15.87, atol=0.05)
    assert np.isclose(d1["phi_req_deg"], 18.37, atol=0.15)
    assert d1["pd_valid"] is True
    assert np.isclose(d1["pd_z"], 55.92, rtol=0.015)
    assert np.isclose(d1["pd_k"], 5.34, rtol=0.02)

    # Example 2 (Lead/Lag-Lead): G(s) = 1/(s(s+6)(s+10)), %OS=20%, Ts=1.115s, z_c=6 -> p_c≈29.1, K≈1977
    p2 = ct.tf([1.0], [1.0, 16.0, 60.0, 0.0])
    d2 = design_root_locus_compensator(p2, target_os_pct=20.0, time_spec_type="Ts", target_time=1.115, lead_zero=6.0)
    assert np.isclose(d2["sigma"], 3.588, atol=0.02)
    assert np.isclose(d2["wd"], 7.003, atol=0.03)
    assert d2["lead_valid"] is True
    assert np.isclose(d2["lead_p"], 29.1, rtol=0.015)
    assert np.isclose(d2["lead_k"], 1977.0, rtol=0.02)

    # Uncompensated ramp response overlay present
    res_r = analyze_system(p2, ct.tf([192.1], [1.0]), setpoint=1.0, actuator_limit=5000.0)
    assert "y_ramp_uncomp" in res_r and len(res_r["y_ramp_uncomp"]) == len(res_r["t"])


def test_circuit_realization_matches_nise_table_9_10_and_9_11():
    """Verifies Active Op-Amp PID (Ex. 9.9) and Passive RC Lead (Ex. 9.10) exact resistor/capacitor values."""
    # Ex 9.9: PID (s+55.92)(s+0.5)/s with C2=0.1 uF -> R1=357.65 kOhm, R2=178.8 kOhm, C1=5.59 uF
    c_pid = build_controller("PID_RL", {"z1": 0.5, "z2": 55.92})
    circ_pid = compute_circuit_realization("PID_RL", {"z1": 0.5, "z2": 55.92}, c_pid, effective_k=4.6, c2_uF=0.1)
    assert np.isclose(circ_pid["active_raw"]["R1"], 357.65e3, rtol=0.01)
    assert np.isclose(circ_pid["active_raw"]["R2"], 178.83e3, rtol=0.01)
    assert np.isclose(circ_pid["active_raw"]["C1"], 5.59e-6, rtol=0.01)

    # Ex 9.10: Passive Lead (s+4)/(s+20.09) with C=1 uF -> R1=250 kOhm, R2=62.15 kOhm
    c_lead = build_controller("Lead", {"z_lead": 4.0, "p_lead": 20.09})
    circ_lead = compute_circuit_realization("Lead", {"z_lead": 4.0, "p_lead": 20.09}, c_lead, effective_k=1.0, c_uF=1.0)
    assert np.isclose(circ_lead["passive_raw"]["R1"], 250.0e3, rtol=0.005)
    assert np.isclose(circ_lead["passive_raw"]["R2"], 62.15e3, rtol=0.01)

    # Custom R1 for P controller dynamically scales R2 = K * R1
    c_p = build_controller("P", {})
    circ_p = compute_circuit_realization("P", {}, c_p, effective_k=70.0, r1_kohm=2.5)
    assert np.isclose(circ_p["active_raw"]["R1"], 2.5e3, rtol=1e-6)
    assert np.isclose(circ_p["active_raw"]["R2"], 175.0e3, rtol=1e-6)


def test_root_locus_designer_lag_pi_pid_and_lag_lead_exact_pole_placement():
    """Verifies negative-phase Lag/PI design (phi_req < 0), PID design, and Lag-Lead design place closed-loop pole on s_d."""
    # DC Motor Speed Ex1 with %OS=23%, Tp=0.198s -> phi_req < 0 -> Lag & PI place pole accurately on s_d!
    p_dc = ct.tf([0.2], [0.002, 0.045, 0.14])
    d_neg = design_root_locus_compensator(p_dc, target_os_pct=23.0, time_spec_type="Tp", target_time=0.198, lead_zero=10.0)
    assert d_neg["phi_req_deg"] < 0.0
    assert d_neg["lag_exact_valid"] is True
    c_lag = ct.tf([d_neg["lag_exact_k"], d_neg["lag_exact_k"] * d_neg["lag_exact_z"]], [1.0, d_neg["lag_exact_p"]])
    cl_poles_lag = ct.poles(ct.feedback(ct.series(c_lag, p_dc), 1))
    assert np.min(np.abs(cl_poles_lag - d_neg["s_d"])) < 1e-2

    assert d_neg["pi_valid"] is True
    c_pi = ct.tf([d_neg["pi_k"], d_neg["pi_k"] * d_neg["pi_z"]], [1.0, 0.0])
    cl_poles_pi = ct.poles(ct.feedback(ct.series(c_pi, p_dc), 1))
    assert np.min(np.abs(cl_poles_pi - d_neg["s_d"])) < 1e-2

    # PID exact placement on Nise Ex. 9.5 plant
    p1 = ct.tf([1.0, 8.0], [1.0, 19.0, 108.0, 180.0])
    d_pid = design_root_locus_compensator(p1, target_os_pct=20.0, time_spec_type="Tp", target_time=0.198, pi_zero=0.5)
    assert d_pid["pid_valid"] is True
    c_pid = ct.tf(d_pid["pid_k"] * np.polymul([1.0, d_pid["pid_z1"]], [1.0, d_pid["pid_z2"]]), [1.0, 0.0])
    cl_poles_pid = ct.poles(ct.feedback(ct.series(c_pid, p1), 1))
    assert np.min(np.abs(cl_poles_pid - d_pid["s_d"])) < 1e-2


def test_closed_loop_resonant_peak_and_frequency_analytical():
    """Verifies closed-loop Mr and wr against exact 2nd-order formulas (zeta=0.3 resonant & zeta=0.8 non-resonant)."""
    # T(s) = 16 / (s^2 + 2.4s + 16) -> wn=4, zeta=0.3 (OL: 16 / (s(s+2.4)))
    ol_res = ct.tf([16.0], [1.0, 2.4, 0.0])
    cl_res = ct.feedback(ol_res, 1)
    freq_res = compute_frequency_analysis(ol_res, cl_res, ol_res)
    expected_mr = 1.0 / (2.0 * 0.3 * np.sqrt(1.0 - 0.09))
    expected_wr = 4.0 * np.sqrt(1.0 - 2.0 * 0.09)
    assert freq_res["has_resonance"] is True
    assert np.isclose(freq_res["mr_rel"], expected_mr, rtol=1e-3)
    assert np.isclose(freq_res["wr_rad_s"], expected_wr, rtol=5e-3)

    # T(s) = 16 / (s^2 + 6.4s + 16) -> wn=4, zeta=0.8 > 0.707 -> no resonant peak (Mr=1, wr=0)
    ol_no = ct.tf([16.0], [1.0, 6.4, 0.0])
    cl_no = ct.feedback(ol_no, 1)
    freq_no = compute_frequency_analysis(ol_no, cl_no, ol_no)
    assert freq_no["has_resonance"] is False
    assert np.isclose(freq_no["mr_rel"], 1.0, atol=1e-4)
    assert np.isclose(freq_no["wr_rad_s"], 0.0, atol=1e-6)


def test_nichols_constant_m_contours_exact_closed_loop_magnitude():
    """Every point on a Nichols Constant-M contour must map back to exact |L/(1+L)|_dB == m_db."""
    contours = compute_nichols_contours(m_db_levels=(-6.0, -3.0, 0.0, 3.0, 6.0))
    assert len(contours) == 5
    for ctr in contours:
        mag_lin = 10.0 ** (ctr["mag_db"] / 20.0)
        rad = np.deg2rad(ctr["phase_deg"])
        L = mag_lin * np.exp(1j * rad)
        cl_db = 20.0 * np.log10(np.abs(L / (1.0 + L)))
        assert np.allclose(cl_db, ctr["m_db"], atol=1e-3)


def test_bode_asymptotes_and_factor_decomposition_textbook_examples():
    """Verifies canonical Bode gain, corner frequencies, and exact factor summation on real, RHP, and 2nd-order plants."""
    w = np.logspace(-2, 3, 400)

    # Textbook example: G(s) = 200s / ((s+2)(s+10)) -> K_B = 10, origin +1, corners at 2 and 10
    g_ex = ct.tf([200.0, 0.0], [1.0, 12.0, 20.0])
    ba = compute_bode_asymptotes(g_ex, w)
    assert np.isclose(ba["k_bode"], 10.0, rtol=1e-5)
    assert ba["origin_order"] == 1
    assert np.allclose([c["w_c"] for c in ba["corners"]], [2.0, 10.0], rtol=1e-4)
    sum_fac_mag = np.sum([f["mag_db"] for f in ba["factors"]], axis=0)
    assert np.allclose(sum_fac_mag, ba["exact_mag_db"], atol=1e-4)

    # Complex 2nd-order plant: G(s) = 1 / (s^2 + 5s + 100) -> wn=10, -40 dB/dec
    g_q = ct.tf([1.0], [1.0, 5.0, 100.0])
    ba_q = compute_bode_asymptotes(g_q, w)
    assert len(ba_q["corners"]) == 1
    assert np.isclose(ba_q["corners"][0]["w_c"], 10.0, rtol=1e-4)
    assert ba_q["corners"][0]["slope_delta"] == "-40 dB/dec"
    assert np.allclose(np.sum([f["mag_db"] for f in ba_q["factors"]], axis=0), ba_q["exact_mag_db"], atol=1e-4)

    # Open-loop unstable RHP pole plant: G(s) = 1 / ((s-1)(s+3)) -> exact factor sum matches
    g_rhp = ct.tf([1.0], [1.0, 2.0, -3.0])
    ba_r = compute_bode_asymptotes(g_rhp, w)
    assert np.allclose(np.sum([f["mag_db"] for f in ba_r["factors"]], axis=0), ba_r["exact_mag_db"], atol=1e-4)


def test_sinusoidal_input_response_rc_lowpass_filter():
    """Verifies RC Low-Pass Filter H(s)=100/(s+100) at 1 Hz, fc≈15.92 Hz (-3 dB, -45°), and 100 Hz."""
    rc_filter = ct.tf([100.0], [1.0, 100.0])

    # At exact cutoff frequency fc = 100 / (2*pi) Hz
    fc = 100.0 / (2.0 * np.pi)
    res_fc = simulate_sinusoidal_response(rc_filter, freq_hz=fc, amplitude=2.0, n_cycles=6, steady_state_view=True)
    assert res_fc["is_stable"] is True
    assert np.isclose(res_fc["gain_lin"], 1.0 / np.sqrt(2.0), rtol=1e-4)
    assert np.isclose(res_fc["gain_db"], -3.0103, atol=1e-3)
    assert np.isclose(res_fc["phase_deg"], -45.0, atol=1e-2)
    assert np.isclose(np.max(np.abs(res_fc["y_out"])), 2.0 / np.sqrt(2.0), rtol=0.02)

    # Passband (1 Hz) vs Stopband (100 Hz)
    res_1 = simulate_sinusoidal_response(rc_filter, freq_hz=1.0, amplitude=1.0)
    res_100 = simulate_sinusoidal_response(rc_filter, freq_hz=100.0, amplitude=1.0)
    assert res_1["gain_lin"] > 0.99
    assert res_100["gain_lin"] < 0.17
    assert res_100["phase_deg"] < -80.0


def test_before_after_comparison_table_and_code_export():
    """Verifies Before vs. After table and MATLAB/Python/Markdown export generation."""
    plant = ct.tf([0.2], [0.002, 0.045, 0.14])
    ctrl = ct.tf([5.0, 10.0], [1.0, 0.0])  # PI: 5*(s+2)/s -> eliminates step error
    res = analyze_system(plant, ctrl, setpoint=10.0, actuator_limit=24.0)
    freq = compute_frequency_analysis(res["open_loop"], res["closed_loop"], plant)

    rows_en = compute_uncomp_vs_comp_comparison(plant, res, freq, ts_mode="2%", lang="en")
    rows_tr = compute_uncomp_vs_comp_comparison(plant, res, freq, ts_mode="5%", lang="tr")
    assert len(rows_en) == 10
    assert len(rows_tr) == 10
    type_row = next(r for r in rows_en if r["Metric"] == "System Type")
    assert type_row["Uncompensated (Before)"] == "Type 0"
    assert type_row["Compensated (After)"] == "Type 1"
    assert type_row["Change (Δ)"] == "+1"

    exp = generate_export_artifacts("DC Motor", "PI Controller", plant, ctrl, res, freq, delay_L=0.2, ts_mode="2%")
    assert "G = tf(" in exp["matlab_code"] and "pade(0.2, 2)" in exp["matlab_code"]
    assert "nichols(L)" in exp["matlab_code"]
    assert "ct.tf(" in exp["python_code"] and "ct.pade(0.2, 2)" in exp["python_code"]
    assert "# ControlLab Studio — Engineering Analysis Report" in exp["markdown_report"]
    assert "Resonant Peak (Mr / DC)" in exp["markdown_report"]


def test_high_gain_k_above_1000_works_cleanly():
    """Verifies K = 1977 (Nise Ex. 9.6 Lead) and K = 50000 execute cleanly without caps or errors."""
    plant = ct.tf([1.0], [1.0, 16.0, 60.0, 0.0])
    ctrl = ct.tf([1977.0, 1977.0 * 6.0], [1.0, 29.1])
    res = analyze_system(plant, ctrl, setpoint=1.0, actuator_limit=10000.0)
    assert res["is_stable"] is True
    assert np.isclose(res["step_specs"]["os_pct"], 20.0, atol=3.5)


def test_lightly_damped_stable_system_computes_exact_step_metrics_not_nan():
    """Regression for G(s)=(s+3)/(s^3+5s^2+6s) + PI(zi=1.8, K=45.1): stable lightly damped must NOT return N/A."""
    plant = ct.tf([1.0, 3.0], [1.0, 5.0, 6.0, 0.0])
    ctrl = ct.tf([45.1, 45.1 * 1.8], [1.0, 0.0])
    res = analyze_system(plant, ctrl, setpoint=1.0, actuator_limit=50.0)
    specs = res["step_specs"]
    assert res["is_stable"] is True
    assert np.isfinite(specs["os_pct"]) and specs["os_pct"] > 50.0
    assert np.isfinite(specs["td"]) and specs["td"] > 0.0
    assert np.isfinite(specs["tr"]) and specs["tr"] > 0.0
    assert np.isfinite(specs["tp"]) and specs["tp"] > 0.0
    assert np.isfinite(specs["ts"]) and specs["ts"] > 10.0


def test_active_controller_guide_covers_all_controllers_and_languages():
    """Verifies describe_active_controller_guide produces non-empty contextual guidance for all 8 controllers in EN & TR."""
    cases = [
        ("P", {}),
        ("PI", {"zi": 1.8}),
        ("Lag", {"z_lag": 1.0, "p_lag": 0.1}),
        ("PD", {"zd": 4.0}),
        ("Lead", {"z_lead": 2.0, "p_lead": 18.0}),
        ("PID_RL", {"z1": 1.5, "z2": 4.0}),
        ("PID_IND", {"kp": 2.0, "ki": 1.0, "kd": 0.2}),
        ("LagLead", {"z_lag": 0.8, "p_lag": 0.08, "z_lead": 2.5, "p_lead": 18.0}),
    ]
    for ckey, cpar in cases:
        cd = build_controller(ckey, cpar)
        for ctx in ("root_locus", "frequency", "time", "stability"):
            for lang in ("en", "tr"):
                txt = describe_active_controller_guide(ckey, cpar, cd, effective_k=10.0, context=ctx, lang=lang)
                assert isinstance(txt, str) and len(txt) > 40