import control as ct
import numpy as np
from core.analysis import analyze_system, compute_routh_hurwitz
from core.controllers import auto_tune_pid, build_controller
from core.frequency import compute_frequency_analysis
from core.i18n import TEXTS
from core.plants import (
    get_dc_motor_position,
    get_dc_motor_speed,
    get_frictionless_mass_position,
    get_maglev_system,
)
from core.root_locus import compute_root_locus_data


def test_example3_unstable_plant_k2():
    """Test 1A: G(s) = 1/((s-1)(s+3)) with P controller K = 2 -> Unstable (1 RHP pole)."""
    plant = ct.tf([1.0], [1.0, 2.0, -3.0])
    ctrl = ct.tf([2.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0)

    assert res["is_stable"] is False
    assert res["is_marginal"] is False
    assert res["routh_data"]["sign_changes"] == 1
    assert np.isnan(res["ess_step_pct"])


def test_example3_marginal_stability_k3():
    """Test 1B: G(s) = 1/((s-1)(s+3)) with P controller K = 3 -> Marginal stability (pole at s=0)."""
    plant = ct.tf([1.0], [1.0, 2.0, -3.0])
    ctrl = ct.tf([3.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0)

    assert res["is_stable"] is False
    assert res["is_marginal"] is True
    assert res["routh_data"]["is_marginal"] is True
    assert np.isnan(res["ess_step_pct"])


def test_example3_stable_signed_kp_and_ess_k5():
    """Test 1C: K = 5 -> Poles at -1 ± j1, Kp = -5/3, ess = -150%, %OS = 4.32%."""
    plant = ct.tf([1.0], [1.0, 2.0, -3.0])
    ctrl = ct.tf([5.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0)

    assert res["is_stable"] is True
    assert res["sys_type"] == 0
    assert np.isclose(res["kp"], -5.0 / 3.0, rtol=1e-3)
    assert np.isclose(res["ess_step_pct"], -150.0, rtol=1e-2)
    assert np.isclose(res["y_step"][-1], 2.5, rtol=1e-2)
    assert np.isclose(res["step_specs"]["os_pct"], 4.32, atol=0.2)


def test_analytical_second_order_step_and_ramp_specs():
    """Verifies exact textbook metrics for T(s) = 16 / (s^2 + 4s + 16): zeta=0.5, wn=4.0."""
    plant = ct.tf([16.0], [1.0, 4.0, 0.0])
    ctrl = ct.tf([1.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0)

    assert res["is_stable"] is True
    assert res["sys_type"] == 1
    assert np.isclose(res["kv"], 4.0, rtol=1e-3)
    assert np.isclose(res["ess_step_pct"], 0.0, atol=1e-6)
    assert np.isclose(res["ess_ramp"], 0.25, rtol=1e-3)
    assert np.isclose(res["step_specs"]["os_pct"], 16.30, atol=0.25)
    assert np.isclose(res["step_specs"]["tp"], 0.907, atol=0.03)
    assert np.isclose(res["step_specs"]["ts"], 2.00, atol=0.1)


def test_system_type_pole_zero_cancellation_at_origin():
    """Test 2: G(s) = s / (s^2 + 2s) -> Cancels s=0 pair via minreal -> Type 0, Kp = 0.5, internal marginal pole."""
    plant = ct.tf([1.0, 0.0], [1.0, 2.0, 0.0])
    ctrl = ct.tf([1.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0)

    assert res["sys_type"] == 0
    assert np.isclose(res["kp"], 0.5, rtol=1e-3)
    assert res["is_stable"] is False
    assert res["is_marginal"] is True
    assert res["routh_data"]["is_marginal"] is True


def test_routh_special_cases():
    """Test 3: Routh-Hurwitz special cases (entire row of zeros & zero in first column)."""
    # Case 1: Row of zeros -> s^4 + 2s^3 + 2s^2 + 2s + 1 = 0 (roots at -1, -1, ±j)
    routh_zero_row = compute_routh_hurwitz([1.0, 2.0, 2.0, 2.0, 1.0])
    assert routh_zero_row["sign_changes"] == 0
    assert routh_zero_row["is_marginal"] is True
    assert len(routh_zero_row["notes"]) > 0

    # Case 2: Zero in first column -> s^4 + 2s^3 + s^2 + 2s + 1 = 0 (2 RHP roots)
    routh_zero_col = compute_routh_hurwitz([1.0, 2.0, 1.0, 2.0, 1.0])
    assert routh_zero_col["is_stable"] is False
    assert routh_zero_col["sign_changes"] == 2


def test_frequency_and_nyquist_stability():
    """Verifies Bode gain/phase margins and Nyquist encirclement count Z = N + P."""
    plant = ct.tf([10.0], [1.0, 3.0, 2.0, 0.0])
    ctrl = ct.tf([1.0], [1.0])
    open_loop = ct.series(ctrl, plant)
    closed_loop = ct.feedback(open_loop, 1)

    freq = compute_frequency_analysis(open_loop, closed_loop, plant)
    assert freq["gm_db"] < 0.0
    assert freq["p_rhp"] == 0
    assert freq["z_rhp"] == 2
    assert freq["n_cw"] == 2


def test_root_locus_branches_and_dominant_metrics():
    """Verifies Root Locus branch count and dominant pole damping extraction."""
    base_ol = ct.tf([1.0], [1.0, 3.0, 2.0, 0.0])
    rl = compute_root_locus_data(base_ol, 2.0, k_max=20.0)

    assert len(rl["ol_poles"]) == 3
    assert len(rl["current_cl_poles"]) == 3
    assert 0.0 < rl["dominant_metrics"]["zeta"] < 1.0
    assert rl["dominant_metrics"]["wn"] > 0.0


def test_nonlinear_actuator_saturation_clamping():
    """Verifies nonlinear saturated simulation strictly clips control effort at actuator_limit."""
    plant = ct.tf([10.0], [1.0, 2.0, 5.0])
    ctrl = ct.tf([50.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=1.0, actuator_limit=12.0)

    assert res["is_saturated"] is True
    assert np.max(np.abs(res["u_step_sat"])) <= 12.0 + 1e-9


def test_pid_autotune_all_plant_classes():
    """Verifies PID auto-tuning stabilizes unstable, double-integrator, and Type 0 plants."""
    plants = [
        ct.tf([1.0], [1.0, 2.0, -3.0]),  # Open-loop unstable
        ct.tf([1.0], [1.0, 0.0, 0.0]),   # Pure double integrator (Type 2)
        ct.tf([5.0], [1.0, 3.0, 2.0]),   # Stable Type 0
    ]
    for p in plants:
        kp, ki, kd = auto_tune_pid(p, method="IMC")
        ctrl_dict = build_controller("PID_IND", {"kp": kp, "ki": ki, "kd": kd})
        res = analyze_system(p, ctrl_dict["full_tf"], setpoint=1.0)
        assert res["is_stable"] is True


def test_physical_plants_and_bilingual_i18n_keys():
    """Verifies all physical plant builders and EN/TR dictionary parity."""
    models = [
        get_dc_motor_speed(2.0, 0.1, 0.2, 0.02, 0.05, 24.0),
        get_dc_motor_position(2.0, 0.1, 0.2, 0.02, 0.05, 24.0),
        get_frictionless_mass_position(2.0, 0.0, 50.0),
        get_maglev_system(100.0, 4.0, 10.0),
    ]
    for m in models:
        assert isinstance(m["tf"], ct.TransferFunction)
        assert m["actuator_limit"] > 0

    assert set(TEXTS["en"].keys()) == set(TEXTS["tr"].keys())


def test_pid_autotune_fopdt_first_order_plant():
    """Test 4A: G(s) = 2 / (3s + 1) -> Verifies ZN (Kp≈12, Ki≈40, Kd≈0.9) and IMC (Kp≈0.82, Ki≈0.267, Kd≈0.060)."""
    plant = ct.tf([2.0], [3.0, 1.0])

    kp_zn, ki_zn, kd_zn = auto_tune_pid(plant, method="ZN")
    assert np.isclose(kp_zn, 12.0, rtol=0.05)
    assert np.isclose(ki_zn, 40.0, rtol=0.05)
    assert np.isclose(kd_zn, 0.90, rtol=0.05)

    kp_imc, ki_imc, kd_imc = auto_tune_pid(plant, method="IMC")
    assert np.isclose(kp_imc, 0.82, rtol=0.05)
    assert np.isclose(ki_imc, 0.267, rtol=0.05)
    assert np.isclose(kd_imc, 0.060, atol=0.005)


def test_actuator_saturation_windup_vs_conditional_anti_windup():
    """Test 5: G(s) = 1/(s+1), C(s) = 2 + 5/s, |u| <= 1, r: 1.5 -> 0.2 at t=2s."""
    plant = ct.tf([1.0], [1.0, 1.0])
    ctrl = ct.tf([2.0, 5.0], [1.0, 0.0])

    # Case 1: Without Anti-Windup
    res_no_aw = analyze_system(
        plant, ctrl, setpoint=1.5, actuator_limit=1.0, setpoint_2=0.2, step_time_2=2.0, anti_windup=False
    )
    idx_2s = int(np.argmin(np.abs(res_no_aw["t"] - 2.0)))
    assert np.isclose(res_no_aw["y_step_sat"][idx_2s], 0.8647, atol=0.015)
    assert np.isclose(res_no_aw["integrator_state"][idx_2s], 1.8647, atol=0.03)
    assert res_no_aw["u_step_raw"][idx_2s - 1] > 10.0

    # Case 2: With Conditional Anti-Windup
    res_aw = analyze_system(
        plant, ctrl, setpoint=1.5, actuator_limit=1.0, setpoint_2=0.2, step_time_2=2.0, anti_windup=True
    )
    assert np.isclose(res_aw["y_step_sat"][idx_2s], 0.8647, atol=0.015)
    assert np.isclose(res_aw["integrator_state"][idx_2s], 0.0, atol=0.02)
    assert np.isclose(res_aw["y_step_sat"][-1], 0.20, atol=0.02)
    
    
def test_proportional_saturation_physical_clamping():
    """Verifies G(s)=1/(s+1), C(s)=2, r=3, |u|<=1 -> Linear y(inf)=2.0 vs. Saturated y_sat(t)=1-exp(-t)."""
    plant = ct.tf([1.0], [1.0, 1.0])
    ctrl = ct.tf([2.0], [1.0])
    res = analyze_system(plant, ctrl, setpoint=3.0, actuator_limit=1.0)

    expected_y_sat_end = 1.0 - np.exp(-res["t"][-1])
    assert res["is_saturated"] is True
    assert np.isclose(res["y_step"][-1], 2.0, atol=0.01)
    assert np.isclose(res["y_step_sat"][-1], expected_y_sat_end, atol=1e-5)
    assert np.isclose(res["u_step_sat"][-1], 1.0, atol=1e-6)