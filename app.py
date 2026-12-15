import inspect
import control as ct
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from core.analysis import (
    analyze_system,
    compute_uncomp_vs_comp_comparison,
    generate_export_artifacts,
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
from core.plants import (
    apply_time_delay,
    build_custom_domain_plant,
    get_dc_motor_position,
    get_dc_motor_speed,
    get_frictionless_mass_position,
    get_maglev_system,
    get_prototype_first_order,
    get_prototype_second_order,
)
from core.root_locus import compute_root_locus_data, design_root_locus_compensator, find_critical_gain_range

st.set_page_config(page_title="ControlLab Studio", layout="wide", initial_sidebar_state="expanded")


@st.cache_data(show_spinner=False)
def _cached_critical_gain_range(num_tuple: tuple[float, ...], den_tuple: tuple[float, ...], lang: str) -> dict:
    """Caches critical gain intervals per base open-loop transfer function."""
    return find_critical_gain_range(ct.tf(list(num_tuple), list(den_tuple)), lang=lang)


def _stretch_kw(func) -> dict:
    """Uses width='stretch' on Streamlit >=1.50 and falls back to use_container_width=True on older/stlite builds."""
    return {"width": "stretch"} if "width" in inspect.signature(func).parameters else {"use_container_width": True}

# Custom CSS:
# 1. Keep slider tick labels in natural left-to-right order
# 2. Expand selectbox on hover and widen dropdown popover so no text is truncated
st.markdown(
    """
    <style>
    /* Reverse slider tick labels so max value sits on the left and min value sits on the right */
    [data-testid="stSliderTickBar"] {
        display: flex !important;
        flex-direction: row-reverse !important;
        justify-content: space-between !important;
    }
    [data-baseweb="slider"] > div > div {
        background: rgba(172, 177, 195, 0.32) !important;
    }

    /* Widen opened dropdown menu so long controller/system names appear in full */
    div[data-baseweb="popover"] {
        min-width: 370px !important;
        width: max-content !important;
        max-width: 92vw !important;
    }
    div[data-baseweb="popover"] ul[role="listbox"] {
        min-width: 370px !important;
        width: max-content !important;
    }
    div[data-baseweb="popover"] li[role="option"] {
        white-space: normal !important;
        word-break: break-word !important;
        line-height: 1.35 !important;
        padding-top: 8px !important;
        padding-bottom: 8px !important;
    }

    /* Expand sidebar selectbox smoothly when hovered to reveal full text */
    [data-testid="stSidebar"] [data-baseweb="select"]:hover > div {
        height: auto !important;
        min-height: 38px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"]:hover div,
    [data-testid="stSidebar"] [data-baseweb="select"]:hover span {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.3 !important;
    }
    /* Prevent metric label/value truncation and allow horizontal scroll on wide KaTeX equations */
    [data-testid="stMetricLabel"] > div,
    [data-testid="stMetricLabel"] p {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        line-height: 1.25 !important;
    }
    [data-testid="stMetricValue"] > div {
        font-size: 1.6rem !important;
        white-space: nowrap !important;
    }
    [data-testid="stLatex"] {
        overflow-x: auto !important;
        max-width: 100% !important;
        padding-bottom: 4px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def tf_to_latex(sys_tf: ct.TransferFunction) -> str:
    """Formats a python-control TransferFunction into clean LaTeX."""
    num_list, den_list = ct.tfdata(sys_tf)
    num = np.atleast_1d(np.squeeze(num_list)).astype(float)
    den = np.atleast_1d(np.squeeze(den_list)).astype(float)

    def poly_str(coeffs):
        terms = []
        deg = len(coeffs) - 1
        for i, c in enumerate(coeffs):
            p = deg - i
            if abs(c) < 1e-9:
                continue
            c_fmt = f"{abs(c):g}"
            sign = "-" if c < 0 else "+"
            coeff_part = "" if (p > 0 and (abs(c - 1) < 1e-9 or abs(c + 1) < 1e-9)) else c_fmt
            if p == 0:
                term = c_fmt
            elif p == 1:
                term = f"{coeff_part}s"
            else:
                term = f"{coeff_part}s^{{{p}}}"
            terms.append((sign, term))
        if not terms:
            return "0"
        first_sign, first_term = terms[0]
        res_str = f"-{first_term}" if first_sign == "-" else first_term
        for sgn, trm in terms[1:]:
            res_str += f" {sgn} {trm}"
        return res_str

    return rf"\frac{{{poly_str(num)}}}{{{poly_str(den)}}}"


def poly_to_latex(coeffs: list[float]) -> str:
    terms = []
    deg = len(coeffs) - 1
    for i, c in enumerate(coeffs):
        p = deg - i
        if abs(c) < 1e-9:
            continue
        c_fmt = f"{abs(c):.4g}"
        sign = "-" if c < 0 else "+"
        coeff_part = "" if (p > 0 and (abs(c - 1) < 1e-9 or abs(c + 1) < 1e-9)) else c_fmt
        if p == 0:
            term = c_fmt
        elif p == 1:
            term = f"{coeff_part}s"
        else:
            term = f"{coeff_part}s^{{{p}}}"
        terms.append((sign, term))
    if not terms:
        return "0"
    first_sign, first_term = terms[0]
    res_str = f"-{first_term}" if first_sign == "-" else first_term
    for sgn, trm in terms[1:]:
        res_str += f" {sgn} {trm}"
    return res_str + " = 0"


def format_complex_list(roots: np.ndarray, lang: str = "en") -> str:
    if len(roots) == 0:
        return "None" if lang == "en" else "Yok"
    formatted = []
    for r in roots:
        re, im = float(np.real(r)), float(np.imag(r))
        if abs(im) < 1e-4:
            formatted.append(f"`{re:.2f}`")
        else:
            sign = "+" if im >= 0 else "-"
            formatted.append(f"`{re:.2f} {sign} j{abs(im):.2f}`")
    return ", ".join(formatted)


# ==========================================
# APPLY PENDING ROOT LOCUS DESIGNER ACTION (BEFORE WIDGETS)
# ==========================================
_pending_rl = st.session_state.pop("_pending_rl_apply", None)
if _pending_rl is not None:
    st.session_state["ctrl_select"] = int(_pending_rl["ctrl_idx"])
    for _k_param, _v_param in _pending_rl.get("widget_updates", {}).items():
        st.session_state[_k_param] = _v_param
    st.session_state["use_rl_target_spec"] = True

_pending_sine = st.session_state.pop("_pending_sine_freq", None)
if _pending_sine is not None:
    st.session_state["sine_freq_val"] = float(_pending_sine["val"])
    if "unit_idx" in _pending_sine:
        st.session_state["sine_unit_radio"] = int(_pending_sine["unit_idx"])

# ==========================================
# LANGUAGE SELECTOR (Default: English)
# ==========================================
lang_choice = st.sidebar.radio(
    "Language / Dil",
    ["English", "Türkçe"],
    index=0,
    horizontal=True,
)
lang = "en" if lang_choice == "English" else "tr"
T = TEXTS[lang]

st.title(T["title"])
st.caption(T["caption"])

# ==========================================
# SIDEBAR: 1. Application Domain & Equation Mode
# ==========================================
st.sidebar.header(T["sec1_header"])
domain_idx = st.sidebar.selectbox(
    T["select_domain"],
    range(len(T["domains"])),
    format_func=lambda i: T["domains"][i],
    key="domain_select",
)

show_proto_compare = False

if domain_idx == 0:  # DC Motor — Speed Control
    in_unit, out_unit, def_limit, def_sp = "Voltage (V)", "Angular Velocity (rad/s)", 24.0, 10.0
    ctx = (
        "Controls shaft angular speed ω (rad/s) using armature voltage Va (V)."
        if lang == "en"
        else "Armatür gerilimi Va (V) ile mil açısal hızını ω (rad/s) kontrol eder."
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: T["eq_modes"][i], key="eq_source_radio")
    if eq_idx == 0:
        preset_idx = st.sidebar.selectbox(
            T["model_preset"],
            [0, 1],
            format_func=lambda i: T["dc_speed_presets"][i],
            key="dc_speed_preset",
        )
        R_d, L_d, Kt_d, J_d, b_d, v_d = (2.0, 0.1, 0.2, 0.02, 0.05, 24.0) if preset_idx == 0 else (1.2, 0.08, 0.35, 0.08, 0.12, 48.0)
        with st.sidebar.expander(T["motor_params"], expanded=False):
            R = st.slider("Armature Resistance R (Ω)" if lang == "en" else "Armatür Direnci R (Ω)", 0.5, 10.0, R_d, 0.1)
            L = st.slider("Armature Inductance L (H)" if lang == "en" else "Armatür Endüktansı L (H)", 0.01, 1.0, L_d, 0.01)
            Kt = st.slider("Torque / Back-EMF Constant Kt" if lang == "en" else "Tork / Zıt-EMK Sabiti Kt", 0.05, 1.0, Kt_d, 0.01)
            J = st.slider("Rotor Inertia J (kg·m²)" if lang == "en" else "Rotor Ataleti J (kg·m²)", 0.005, 0.2, J_d, 0.005)
            b = st.slider("Viscous Friction b (N·m·s)" if lang == "en" else "Viskoz Sürtünme b (N·m·s)", 0.01, 0.5, b_d, 0.01)
            v_max = st.number_input("Max Supply Voltage V_max (V)" if lang == "en" else "Maks. Besleme Gerilimi V_max (V)", 5.0, 240.0, v_d, 1.0)
        ex_lbl = f"({T['dc_speed_presets'][preset_idx].split(':')[0]})"
        plant_data = get_dc_motor_speed(R, L, Kt, J, b, v_max, ex_lbl, lang=lang)
    else:
        num_in = st.sidebar.text_input(T["num_label"], value="0.2")
        den_in = st.sidebar.text_input(T["den_label"], value="0.002, 0.045, 0.14")
        v_max = st.sidebar.number_input("Max Supply Voltage V_max (V)" if lang == "en" else "Maks. Besleme Gerilimi V_max (V)", 5.0, 240.0, def_limit, 1.0)
        try:
            plant_data = build_custom_domain_plant(T["domains"][0], num_in, den_in, in_unit, out_unit, v_max, def_sp, ctx)
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

elif domain_idx == 1:  # DC Motor — Position Control
    in_unit, out_unit, def_limit, def_sp = "Voltage (V)", "Angular Position (rad)", 24.0, 1.57
    ctx = (
        "Controls shaft angular position θ (rad) using armature voltage Va (V)."
        if lang == "en"
        else "Armatür gerilimi Va (V) ile mil açısal konumunu θ (rad) kontrol eder."
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: T["eq_modes"][i], key="eq_source_radio")
    if eq_idx == 0:
        preset_idx = st.sidebar.selectbox(
            T["servo_preset"],
            [0, 1],
            format_func=lambda i: T["dc_pos_presets"][i],
            key="dc_pos_preset",
        )
        R_d, L_d, Kt_d, J_d, b_d, v_d = (2.0, 0.1, 0.2, 0.02, 0.05, 24.0) if preset_idx == 0 else (1.5, 0.05, 0.4, 0.05, 0.15, 36.0)
        with st.sidebar.expander(T["servo_params"], expanded=False):
            R = st.slider("Armature Resistance R (Ω)" if lang == "en" else "Armatür Direnci R (Ω)", 0.5, 10.0, R_d, 0.1)
            L = st.slider("Armature Inductance L (H)" if lang == "en" else "Armatür Endüktansı L (H)", 0.01, 1.0, L_d, 0.01)
            Kt = st.slider("Torque / Back-EMF Constant Kt" if lang == "en" else "Tork / Zıt-EMK Sabiti Kt", 0.05, 1.0, Kt_d, 0.01)
            J = st.slider("Rotor Inertia J (kg·m²)" if lang == "en" else "Rotor Ataleti J (kg·m²)", 0.005, 0.2, J_d, 0.005)
            b = st.slider("Viscous Friction b (N·m·s)" if lang == "en" else "Viskoz Sürtünme b (N·m·s)", 0.01, 0.5, b_d, 0.01)
            v_max = st.number_input("Max Supply Voltage V_max (V)" if lang == "en" else "Maks. Besleme Gerilimi V_max (V)", 5.0, 240.0, v_d, 1.0)
        ex_lbl = f"({T['dc_pos_presets'][preset_idx].split(':')[0]})"
        plant_data = get_dc_motor_position(R, L, Kt, J, b, v_max, ex_lbl, lang=lang)
    else:
        num_in = st.sidebar.text_input(T["num_label"], value="0.2")
        den_in = st.sidebar.text_input(T["den_label"], value="0.002, 0.045, 0.14, 0")
        v_max = st.sidebar.number_input("Max Supply Voltage V_max (V)" if lang == "en" else "Maks. Besleme Gerilimi V_max (V)", 5.0, 240.0, def_limit, 1.0)
        try:
            plant_data = build_custom_domain_plant(T["domains"][1], num_in, den_in, in_unit, out_unit, v_max, def_sp, ctx)
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

elif domain_idx == 2:  # Linear Positioning Stage
    in_unit, out_unit, def_limit, def_sp = "Force (N)", "Displacement (m)", 50.0, 1.0
    ctx = (
        "Controls linear displacement x (m) using actuator force F (N)."
        if lang == "en"
        else "Eyleyici kuvveti F (N) ile doğrusal yer değiştirmeyi x (m) kontrol eder."
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: T["eq_modes"][i], key="eq_source_radio")
    if eq_idx == 0:
        preset_idx = st.sidebar.selectbox(
            T["stage_preset"],
            [0, 1],
            format_func=lambda i: T["stage_presets"][i],
            key="stage_preset",
        )
        m_d = 2.0
        b_d = 0.0 if preset_idx == 0 else 1.5
        with st.sidebar.expander(T["stage_params"], expanded=False):
            mass = st.slider("Stage Mass M (kg)" if lang == "en" else "Eksen Kütlesi M (kg)", 0.5, 20.0, m_d, 0.5)
            damping = st.slider("Linear Friction b (N·s/m)" if lang == "en" else "Doğrusal Sürtünme b (N·s/m)", 0.0, 10.0, b_d, 0.1)
            f_max = st.number_input("Max Actuator Force F_max (N)" if lang == "en" else "Maks. Eyleyici Kuvveti F_max (N)", 5.0, 500.0, def_limit, 5.0)
        ex_lbl = f"({T['stage_presets'][preset_idx].split(':')[0]})"
        plant_data = get_frictionless_mass_position(mass, damping, f_max, ex_lbl, lang=lang)
    else:
        num_in = st.sidebar.text_input(T["num_label"], value="1")
        den_in = st.sidebar.text_input(T["den_label"], value="2, 0, 0")
        f_max = st.sidebar.number_input("Max Actuator Force F_max (N)" if lang == "en" else "Maks. Eyleyici Kuvveti F_max (N)", 5.0, 500.0, def_limit, 5.0)
        try:
            plant_data = build_custom_domain_plant(T["domains"][2], num_in, den_in, in_unit, out_unit, f_max, def_sp, ctx)
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

elif domain_idx == 3:  # Magnetic Levitation (Maglev)
    in_unit, out_unit, def_limit, def_sp = "Coil Current (A)", "Ball Position (mm)", 10.0, 5.0
    ctx = (
        "Stabilizes levitated object position y (mm) using electromagnet current I (A)."
        if lang == "en"
        else "Elektromıknatıs akımı I (A) ile havada asılı cismin konumunu y (mm) kararlı tutar."
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: T["eq_modes"][i], key="eq_source_radio")
    if eq_idx == 0:
        preset_idx = st.sidebar.selectbox(
            T["maglev_preset"],
            [0, 1],
            format_func=lambda i: T["maglev_presets"][i],
            key="maglev_preset",
        )
        a_d = 4.0 if preset_idx == 0 else 7.0
        with st.sidebar.expander(T["maglev_params"], expanded=False):
            gain_mag = st.slider("Electromagnetic Gain" if lang == "en" else "Elektromanyetik Kazanç", 10.0, 200.0, 100.0, 10.0)
            pole_a = st.slider("Unstable Pole Location (+a)" if lang == "en" else "Kararsız Kutup Konumu (+a)", 1.0, 12.0, a_d, 0.5)
            i_max = st.number_input("Max Coil Current I_max (A)" if lang == "en" else "Maks. Bobin Akımı I_max (A)", 1.0, 50.0, def_limit, 1.0)
        ex_lbl = f"({T['maglev_presets'][preset_idx].split(':')[0]})"
        plant_data = get_maglev_system(gain_mag, pole_a, i_max, ex_lbl, lang=lang)
    else:
        num_in = st.sidebar.text_input(T["num_label"], value="100")
        den_in = st.sidebar.text_input(T["den_label"], value="1, 0, -16")
        i_max = st.sidebar.number_input("Max Coil Current I_max (A)" if lang == "en" else "Maks. Bobin Akımı I_max (A)", 1.0, 50.0, def_limit, 1.0)
        try:
            plant_data = build_custom_domain_plant(T["domains"][3], num_in, den_in, in_unit, out_unit, i_max, def_sp, ctx)
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

elif domain_idx == 4:  # 1st & 2nd Order Prototype Explorer (ζ, ωn, τ) + Custom G(s)
    in_unit, out_unit, def_limit, def_sp = "Control Input u(t)", "System Output y(t)", 50.0, 1.0
    ctx = (
        "1st/2nd-Order Prototype transfer function G(s) = N(s)/D(s)."
        if lang == "en"
        else "1. veya 2. Derece Prototip transfer fonksiyonu G(s) = N(s)/D(s)."
    )
    proto_modes = (
        ["Standard Parameters (ζ, ωn, τ)", "Custom Transfer Function G(s)"]
        if lang == "en"
        else ["Standart Parametreler (ζ, ωn, τ)", "Özel Transfer Fonksiyonu G(s)"]
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: proto_modes[i], key="eq_source_radio")
    if eq_idx == 0:
        proto_idx = st.sidebar.radio(
            T["proto_order"],
            [0, 1],
            format_func=lambda i: T["proto_orders"][i],
            key="proto_order_radio",
        )
        k_dc = st.sidebar.slider("DC Gain (K_dc)" if lang == "en" else "DC Kazancı (K_dc)", 0.2, 10.0, 1.0, 0.1)
        if proto_idx == 0:
            zeta = st.sidebar.slider("Damping Ratio (ζ)" if lang == "en" else "Sönüm Oranı (ζ)", -0.5, 2.5, 0.35, 0.05)
            wn = st.sidebar.slider("Natural Frequency ωn (rad/s)" if lang == "en" else "Doğal Frekans ωn (rad/s)", 0.5, 20.0, 4.0, 0.5)
            plant_data = get_prototype_second_order(k_dc, zeta, wn, lang=lang)
            st.sidebar.info(f"**{T['damping_regimes'][plant_data['regime_key']]}**")
            show_proto_compare = st.sidebar.checkbox(T["proto_compare_btn"], value=False, key="proto_compare_cb")
        else:
            tau = st.sidebar.slider("Time Constant τ (s)" if lang == "en" else "Zaman Sabiti τ (s)", 0.1, 10.0, 1.5, 0.1)
            plant_data = get_prototype_first_order(k_dc, tau, lang=lang)
    else:
        num_in = st.sidebar.text_input(T["num_label"], value="16")
        den_in = st.sidebar.text_input(T["den_label"], value="1, 2.8, 16")
        u_lim = st.sidebar.number_input("Max Control Effort |u_max|" if lang == "en" else "Maks. Kontrol Sinyali |u_max|", 0.1, 1000.0, def_limit, 1.0)
        try:
            plant_data = build_custom_domain_plant(T["domains"][4], num_in, den_in, in_unit, out_unit, u_lim, def_sp, ctx)
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

else:  # General / Textbook LTI System
    in_unit, out_unit, def_limit, def_sp = "Control Input u(t)", "System Output y(t)", 50.0, 1.0
    ctx = (
        "General Linear Time-Invariant (LTI) transfer function G(s) = N(s)/D(s)."
        if lang == "en"
        else "Genel Doğrusal Zamanla Değişmeyen (LTI) transfer fonksiyonu G(s) = N(s)/D(s)."
    )
    eq_idx = st.sidebar.radio(T["eq_source"], [0, 1], format_func=lambda i: T["eq_modes"][i], key="eq_source_radio")
    if eq_idx == 0:
        preset_idx = st.sidebar.selectbox(
            T["textbook_example"],
            list(range(len(T["textbook_presets"]))),
            format_func=lambda i: T["textbook_presets"][i],
            key="textbook_preset",
        )
        if preset_idx == 0:
            num_in, den_in = "1, 3", "1, 5, 6, 0"
        elif preset_idx == 1:
            num_in, den_in = "10", "1, 2, 5"
        elif preset_idx == 2:
            num_in, den_in = "1", "1, 2, -3"
        elif preset_idx == 3:
            num_in, den_in = "1", "1, 6, 5, 0"
        elif preset_idx == 4:
            # (s+8) / ((s+3)(s+6)(s+10)) = (s+8) / (s^3 + 19s^2 + 108s + 180)
            num_in, den_in = "1, 8", "1, 19, 108, 180"
        elif preset_idx == 5:
            # 1 / (s(s+6)(s+10)) = 1 / (s^3 + 16s^2 + 60s)
            num_in, den_in = "1", "1, 16, 60, 0"
        elif preset_idx == 6:
            # RC Low-Pass Filter: 100 / (s + 100), fc = 100/(2*pi) ≈ 15.92 Hz
            num_in, den_in = "100", "1, 100"
        else:
            # Bode factor decomposition example: 200s / ((s+2)(s+10)) = 200s / (s^2 + 12s + 20)
            num_in, den_in = "200, 0", "1, 12, 20"
        plant_data = build_custom_domain_plant(T["textbook_presets"][preset_idx].split(":")[0], num_in, den_in, in_unit, out_unit, def_limit, def_sp, ctx)
    else:
        num_in = st.sidebar.text_input(
            "Numerator N(s) (e.g., 1, 3 for s + 3)" if lang == "en" else "Pay N(s) (örn. s + 3 için: 1, 3)",
            value="1, 3",
        )
        den_in = st.sidebar.text_input(
            "Denominator D(s) (e.g., 1, 5, 6, 0)" if lang == "en" else "Payda D(s) (örn. 1, 5, 6, 0)",
            value="1, 5, 6, 0",
        )
        u_lim = st.sidebar.number_input("Max Control Effort |u_max|" if lang == "en" else "Maks. Kontrol Sinyali |u_max|", 0.1, 1000.0, def_limit, 1.0)
        try:
            plant_data = build_custom_domain_plant(
                "Custom LTI Plant" if lang == "en" else "Özel LTI Sistemi",
                num_in,
                den_in,
                in_unit,
                out_unit,
                u_lim,
                def_sp,
                ctx,
            )
        except ValueError as err:
            st.error(f"**{T['eq_err_prefix']}** {err}")
            st.stop()

# ==========================================
# SIDEBAR: 2. Controller / Compensator Design
# ==========================================
st.sidebar.header(T["sec2_header"])
ctrl_keys = ["P", "PI", "Lag", "PD", "Lead", "PID_RL", "PID_IND", "LagLead"]
ctrl_idx = st.sidebar.selectbox(
    T["select_ctrl"],
    range(len(ctrl_keys)),
    format_func=lambda i: T["ctrl_types"][i],
    key="ctrl_select",
)
ctrl_key = ctrl_keys[ctrl_idx]

ctrl_params = {}
if ctrl_key == "PI":
    ctrl_params["zi"] = float(st.sidebar.number_input("PI Zero location (z_i)" if lang == "en" else "PI Sıfır Konumu (z_i)", min_value=1e-4, value=2.0, step=0.1, format="%.5g", key="w_pi_zi"))

elif ctrl_key == "Lag":
    z_lag = float(st.sidebar.number_input("Lag Zero (z_lag)" if lang == "en" else "Lag Sıfırı (z_lag)", min_value=1e-4, value=1.0, step=0.01, format="%.5g", key="w_lag_z"))
    p_lag_max = max(1e-5, round(z_lag - 1e-4, 6))
    if "w_lag_p" in st.session_state:
        st.session_state["w_lag_p"] = float(np.clip(float(st.session_state["w_lag_p"]), 1e-5, p_lag_max))
    p_lag_def = min(0.1, p_lag_max)
    ctrl_params["z_lag"] = z_lag
    ctrl_params["p_lag"] = float(st.sidebar.number_input("Lag Pole (p_lag < z_lag)" if lang == "en" else "Lag Kutbu (p_lag < z_lag)", min_value=1e-5, max_value=float(p_lag_max), value=float(p_lag_def), step=0.005, format="%.5g", key="w_lag_p"))

elif ctrl_key == "PD":
    ctrl_params["zd"] = float(st.sidebar.number_input("PD Zero location (z_d)" if lang == "en" else "PD Sıfır Konumu (z_d)", min_value=1e-4, value=4.0, step=0.5, format="%.5g", key="w_pd_zd"))

elif ctrl_key == "Lead":
    z_lead = float(st.sidebar.number_input("Lead Zero (z_lead)" if lang == "en" else "Lead Sıfırı (z_lead)", min_value=1e-4, value=2.0, step=0.5, format="%.5g", key="w_lead_z"))
    p_lead_min = round(z_lead + 0.05, 4)
    if "w_lead_p" in st.session_state and float(st.session_state["w_lead_p"]) < p_lead_min:
        st.session_state["w_lead_p"] = float(p_lead_min)
    p_lead_def = max(18.0, p_lead_min)
    ctrl_params["z_lead"] = z_lead
    ctrl_params["p_lead"] = float(st.sidebar.number_input("Lead Pole (p_lead > z_lead)" if lang == "en" else "Lead Kutbu (p_lead > z_lead)", min_value=float(p_lead_min), value=float(p_lead_def), step=0.5, format="%.5g", key="w_lead_p"))

elif ctrl_key == "PID_RL":
    ctrl_params["z1"] = float(st.sidebar.number_input("PID Zero 1 (z_1)" if lang == "en" else "PID Sıfır 1 (z_1)", min_value=1e-4, value=1.5, step=0.1, format="%.5g", key="w_pidrl_z1"))
    ctrl_params["z2"] = float(st.sidebar.number_input("PID Zero 2 (z_2)" if lang == "en" else "PID Sıfır 2 (z_2)", min_value=1e-4, value=4.0, step=0.5, format="%.5g", key="w_pidrl_z2"))

elif ctrl_key == "PID_IND":
    pid_form_idx = st.sidebar.radio(
        T["pid_form_label"],
        [0, 1],
        format_func=lambda i: T["pid_forms"][i],
        horizontal=True,
        key="pid_form_radio",
    )
    pid_form = "parallel" if pid_form_idx == 0 else "standard"
    ctrl_params["pid_form"] = pid_form

    st.sidebar.markdown(f"**{T['autotune_title']}**")
    col_at1, col_at2 = st.sidebar.columns(2)
    if col_at1.button(T["btn_zn"], **_stretch_kw(col_at1.button)):
        kp_t, ki_t, kd_t = auto_tune_pid(plant_data["tf"], "ZN")
        st.session_state["pid_kp"] = kp_t
        st.session_state["pid_ki"] = ki_t
        st.session_state["pid_kd"] = kd_t
        st.session_state["pid_ti"] = round(kp_t / ki_t, 4) if abs(ki_t) > 1e-9 else 100.0
        st.session_state["pid_td"] = round(kd_t / kp_t, 4) if abs(kp_t) > 1e-9 else 0.0
        st.sidebar.success(T["autotune_msg"].format(method="Ziegler-Nichols", kp=kp_t, ki=ki_t, kd=kd_t))
    if col_at2.button(T["btn_imc"], **_stretch_kw(col_at2.button)):
        kp_t, ki_t, kd_t = auto_tune_pid(plant_data["tf"], "IMC")
        st.session_state["pid_kp"] = kp_t
        st.session_state["pid_ki"] = ki_t
        st.session_state["pid_kd"] = kd_t
        st.session_state["pid_ti"] = round(kp_t / ki_t, 4) if abs(ki_t) > 1e-9 else 100.0
        st.session_state["pid_td"] = round(kd_t / kp_t, 4) if abs(kp_t) > 1e-9 else 0.0
        st.sidebar.success(T["autotune_msg"].format(method="IMC", kp=kp_t, ki=ki_t, kd=kd_t))

    kp_def = float(st.session_state.get("pid_kp", 2.0))
    kp_min = min(0.0, float(np.floor(kp_def * 1.25 - 1.0)))
    kp_max = max(200.0, float(np.ceil(abs(kp_def) * 1.25)))

    if pid_form == "parallel":
        ki_def = float(st.session_state.get("pid_ki", 1.0))
        kd_def = float(st.session_state.get("pid_kd", 0.2))
        ki_min = min(0.0, float(np.floor(ki_def * 1.25 - 1.0)))
        kd_min = min(0.0, float(np.floor(kd_def * 1.25 - 1.0)))
        ki_max = max(200.0, float(np.ceil(abs(ki_def) * 1.25)))
        kd_max = max(100.0, float(np.ceil(abs(kd_def) * 1.25)))

        ctrl_params["kp"] = st.sidebar.slider("Proportional Gain (Kp)" if lang == "en" else "Oransal Kazanç (Kp)", kp_min, kp_max, kp_def, 0.05)
        ctrl_params["ki"] = st.sidebar.slider("Integral Gain (Ki)" if lang == "en" else "İntegral Kazancı (Ki)", ki_min, ki_max, ki_def, 0.05)
        ctrl_params["kd"] = st.sidebar.slider("Derivative Gain (Kd)" if lang == "en" else "Türev Kazancı (Kd)", kd_min, kd_max, kd_def, 0.02)
    else:
        ti_def = float(st.session_state.get("pid_ti", 2.0))
        td_def = float(st.session_state.get("pid_td", 0.1))
        ti_max = max(50.0, float(np.ceil(abs(ti_def) * 1.5)))
        td_max = max(10.0, float(np.ceil(abs(td_def) * 1.5)))
        ctrl_params["kp"] = st.sidebar.slider("Proportional Gain (Kp)" if lang == "en" else "Oransal Kazanç (Kp)", kp_min, kp_max, kp_def, 0.05)
        ctrl_params["ti"] = st.sidebar.slider("Integral Time Ti (s)" if lang == "en" else "İntegral Zamanı Ti (s)", 0.05, ti_max, float(np.clip(ti_def, 0.05, ti_max)), 0.01)
        ctrl_params["td"] = st.sidebar.slider("Derivative Time Td (s)" if lang == "en" else "Türev Zamanı Td (s)", 0.0, td_max, float(np.clip(td_def, 0.0, td_max)), 0.01)

elif ctrl_key == "LagLead":
    z_lag = float(st.sidebar.number_input("Lag Zero (z_lag)" if lang == "en" else "Lag Sıfırı (z_lag)", min_value=1e-4, value=0.8, step=0.01, format="%.5g", key="w_ll_zlag"))
    p_lag_max = max(1e-5, round(z_lag - 1e-4, 6))
    if "w_ll_plag" in st.session_state:
        st.session_state["w_ll_plag"] = float(np.clip(float(st.session_state["w_ll_plag"]), 1e-5, p_lag_max))
    p_lag_def = min(0.08, p_lag_max)
    p_lag = float(st.sidebar.number_input("Lag Pole (p_lag < z_lag)" if lang == "en" else "Lag Kutbu (p_lag < z_lag)", min_value=1e-5, max_value=float(p_lag_max), value=float(p_lag_def), step=0.005, format="%.5g", key="w_ll_plag"))
    z_lead = float(st.sidebar.number_input("Lead Zero (z_lead)" if lang == "en" else "Lead Sıfırı (z_lead)", min_value=1e-4, value=2.5, step=0.5, format="%.5g", key="w_ll_zlead"))
    p_lead_min = round(z_lead + 0.05, 4)
    if "w_ll_plead" in st.session_state and float(st.session_state["w_ll_plead"]) < p_lead_min:
        st.session_state["w_ll_plead"] = float(p_lead_min)
    p_lead_def = max(18.0, p_lead_min)
    p_lead = float(st.sidebar.number_input("Lead Pole (p_lead > z_lead)" if lang == "en" else "Lead Kutbu (p_lead > z_lead)", min_value=float(p_lead_min), value=float(p_lead_def), step=0.5, format="%.5g", key="w_ll_plead"))
    ctrl_params["z_lag"] = z_lag
    ctrl_params["p_lag"] = p_lag
    ctrl_params["z_lead"] = z_lead
    ctrl_params["p_lead"] = p_lead

# ==========================================
# SIDEBAR: 3. Loop Gain (K), Setpoint & Anti-Windup
# ==========================================
st.sidebar.header(T["sec3_header"])
ctrl_data = build_controller(ctrl_key, ctrl_params, lang=lang)

if ctrl_data["uses_k"]:
    high_gain = st.sidebar.checkbox(T["high_gain_mode"], value=False, key="high_gain_mode_cb")
    if high_gain:
        K_gain = float(st.sidebar.number_input(T["loop_gain"], min_value=0.0, value=5.0, step=1.0, format="%.6g", key="w_k_exact"))
    else:
        K_gain = float(st.sidebar.slider(T["loop_gain"], 0.0, 1000.0, 5.0, 0.1, key="w_k_slider"))
    full_controller = ct.tf([K_gain], [1.0]) * ctrl_data["c_unit"]
    effective_k = K_gain
else:
    st.sidebar.caption(T["gain_fixed_note"])
    full_controller = ctrl_data["full_tf"]
    effective_k = float(ctrl_data.get("eq_gain", 1.0))

setpoint = st.sidebar.number_input(
    f"{T['target_setpoint']} [{plant_data['output_unit']}]",
    value=float(plant_data["default_setpoint"]),
    step=0.5,
)

use_two_stage = st.sidebar.checkbox(
    T["two_stage_label"],
    value=False,
    key="use_two_stage",
)
if use_two_stage:
    col_r2, col_t2 = st.sidebar.columns(2)
    setpoint_2 = col_r2.number_input("r₂", value=0.2, step=0.1)
    step_time_2 = col_t2.number_input("t₂ (s)", value=2.0, min_value=0.2, step=0.5)
else:
    setpoint_2, step_time_2 = None, None

anti_windup = st.sidebar.checkbox(
    T["anti_windup_label"],
    value=False,
    key="anti_windup",
)
overlay_uncomp = st.sidebar.checkbox(T["overlay_uncomp"], value=True, key="overlay_uncomp")
show_zeta_rays = st.sidebar.checkbox(T["show_zeta_rays"], value=True, key="show_zeta_rays")
ts_mode = st.sidebar.radio(T["ts_criterion"], ["2%", "5%"], index=0, horizontal=True, key="ts_criterion_radio")

with st.sidebar.expander(T["adv_expander"], expanded=False):
    delay_L = st.slider(
        "Pure Time Delay L (s) [Padé 2nd]" if lang == "en" else "Saf Zaman Gecikmesi L (s) [Padé 2. Der.]",
        0.0,
        3.0,
        0.0,
        0.05,
        key="time_delay_L",
    )
    use_dist = st.checkbox(
        "Inject External Disturbance b(t)" if lang == "en" else "Dış Bozucu Giriş b(t) Uygula",
        value=False,
        key="use_disturbance",
    )
    if use_dist:
        col_d1, col_d2 = st.columns(2)
        dist_amp = col_d1.number_input("b(t) Amp", value=-0.5, step=0.25, key="dist_amp")
        dist_time = col_d2.number_input("t_d (s)", value=3.0, min_value=0.1, step=0.5, key="dist_time")
    else:
        dist_amp, dist_time = 0.0, None

active_plant_tf = apply_time_delay(plant_data["tf"], delay_L, pade_order=2) if delay_L > 0.0 else plant_data["tf"]

# ==========================================
# RUN COMPLETE ANALYSIS PIPELINE
# ==========================================
base_open_loop = ct.series(ctrl_data["c_unit"], active_plant_tf)
_bn, _bd = ct.tfdata(base_open_loop)
_crit_cached = _cached_critical_gain_range(
    tuple(float(x) for x in np.atleast_1d(np.squeeze(_bn))),
    tuple(float(x) for x in np.atleast_1d(np.squeeze(_bd))),
    lang,
)
res = analyze_system(
    active_plant_tf,
    full_controller,
    setpoint,
    plant_data["actuator_limit"],
    setpoint_2=setpoint_2,
    step_time_2=step_time_2,
    anti_windup=anti_windup,
    disturbance_amp=dist_amp,
    disturbance_time=dist_time,
)
rl_data = compute_root_locus_data(
    base_open_loop,
    effective_k,
    k_max=max(150.0, effective_k * 2.0),
    critical_info=_crit_cached,
    lang=lang,
)
freq_data = compute_frequency_analysis(res["open_loop"], res["closed_loop"], active_plant_tf)

# Detect internal vs. BIBO pole-zero cancellation
ol_min_check = ct.minreal(res["open_loop"], tol=1e-7, verbose=False)
has_pz_cancel = len(ct.poles(ol_min_check)) < len(ct.poles(res["open_loop"]))

# ==========================================
# MAIN WORKSPACE: Equations, Stability & Specs
# ==========================================
st.info(
    f"**{plant_data['name']}:** {plant_data['description']}  \n"
    f"**{T['controller_label']}:** {ctrl_data['description']}"
)

col_tf1, col_tf2 = st.columns([1.25, 1.0])
with col_tf1:
    st.markdown(f"**{T['tf_header']}**")
    delay_latex = rf" \cdot e^{{-{delay_L:g}s}}" if delay_L > 0.0 else ""
    st.latex(rf"G(s) = {tf_to_latex(plant_data['tf'])}{delay_latex}")
    st.latex(rf"L(s) = {tf_to_latex(res['open_loop'])}")
    st.latex(rf"T(s) = {tf_to_latex(res['closed_loop'])}")
    if ctrl_key == "PID_RL":
        z1_rl, z2_rl = ctrl_data["z1"], ctrl_data["z2"]
        kp_eq = effective_k * (z1_rl + z2_rl)
        ki_eq = effective_k * z1_rl * z2_rl
        kd_eq = effective_k
        st.latex(
            rf"C_{{\text{{PID}}}}(s) = {effective_k:.4g}\,\frac{{(s + {z1_rl:g})(s + {z2_rl:g})}}{{s}}"
            rf" = {kp_eq:.4g} + \frac{{{ki_eq:.4g}}}{{s}} + {kd_eq:.4g}s"
        )
        st.caption(
            f"Parallel PID Equivalents: K₁ (Kp) = {kp_eq:.3f}, K₂ (Ki) = {ki_eq:.3f}, K₃ (Kd) = {kd_eq:.3f}"
            if lang == "en"
            else f"Paralel PID Eşdeğerleri: K₁ (Kp) = {kp_eq:.3f}, K₂ (Ki) = {ki_eq:.3f}, K₃ (Kd) = {kd_eq:.3f}"
        )
    elif ctrl_key == "PID_IND" and abs(ctrl_data.get("kd", 0.0)) > 1e-9 and abs(ctrl_data.get("ki", 0.0)) > 1e-9:
        z_pid = np.roots([ctrl_data["kd"], ctrl_data["kp"], ctrl_data["ki"]])
        if np.all(np.abs(np.imag(z_pid)) < 1e-3):
            z_r = sorted([-float(np.real(z)) for z in z_pid])
            if abs(z_r[0] - z_r[1]) < 0.02 * max(1.0, abs(z_r[0])):
                st.latex(rf"C_{{\text{{PID}}}}(s) = {ctrl_data['kd']:.4g}\,\frac{{(s + {0.5*(z_r[0]+z_r[1]):.4g})^2}}{{s}}")
            else:
                st.latex(rf"C_{{\text{{PID}}}}(s) = {ctrl_data['kd']:.4g}\,\frac{{(s + {z_r[0]:.3g})(s + {z_r[1]:.3g})}}{{s}}")

with col_tf2:
    st.markdown(f"**{T['stab_header']}**")
    gm_str = "∞ dB" if np.isinf(freq_data["gm_db"]) else f"{freq_data['gm_db']:.1f} dB"
    pm_str = "N/A" if np.isnan(freq_data["pm_deg"]) else f"{freq_data['pm_deg']:.1f}°"
    crit_summary = rl_data["critical_info"]["summary"]
    if res["is_stable"]:
        dom = rl_data["dominant_metrics"]
        st.success(
            rf"**{T['stable_badge']}** | $\zeta = {dom['zeta']:.2f}$, $\omega_n = {dom['wn']:.2f}\ \text{{rad/s}}$ | "
            rf"**GM:** {gm_str}, **PM:** {pm_str}  " + "\n"
            f"**{T['crit_gain_label']}:** `{crit_summary}`"
        )
    elif res.get("is_marginal", False):
        pz_note = ""
        if has_pz_cancel and res["sys_type"] == 0 and not np.isinf(res["kp"]):
            bibo_ess = (1.0 / (1.0 + res["kp"])) * 100.0
            pz_note = (
                f"  \n**Pole-Zero Cancellation Detected:** Reduced BIBO $e_{{ss}} = {bibo_ess:.2f}\\%$, "
                f"while uncancelled internal mode sits on $j\\omega$-axis."
                if lang == "en"
                else f"  \n**Kutup-Sıfır Sadeleşmesi Algılandı:** İndirgenmiş BIBO $e_{{ss}} = {bibo_ess:.2f}\\%$, "
                f"ancak sadeleşmeyen iç mod $j\\omega$ ekseni üzerindedir."
            )
        st.warning(
            rf"**{T['marginal_badge']}**  " + "\n"
            f"**{T['crit_gain_label']}:** `{crit_summary}`{pz_note}"
        )
    elif res.get("has_repeated_jw", False) and freq_data["z_rhp"] == 0:
        st.error(
            rf"**{T['unstable_rep_jw_badge']}**  " + "\n"
            f"**{T['crit_gain_label']}:** `{crit_summary}`"
        )
    else:
        st.error(
            rf"**{T['unstable_badge']}** ($Z = {freq_data['z_rhp']}$ RHP)  " + "\n"
            f"**{T['crit_gain_label']}:** `{crit_summary}`"
        )

# Row 1: Steady-State & Frequency Metrics
specs = res["step_specs"]
bw_val = freq_data.get("bw_rad_s", np.nan)
bw_str = "N/A" if np.isnan(bw_val) else f"{bw_val:.2f} rad/s"
r1c1, r1c2, r1c3, r1c4, r1c5, r1c6 = st.columns(6)
r1c1.metric(T["metrics"]["type"], f"{T['type_prefix']} {res['sys_type']}")
r1c2.metric(T["metrics"]["kp"], "∞" if np.isinf(res["kp"]) else f"{res['kp']:.2f}")
r1c3.metric(T["metrics"]["kv"], "∞" if np.isinf(res["kv"]) else f"{res['kv']:.2f}")
r1c4.metric(T["metrics"]["ess"], "N/A" if np.isnan(res["ess_step_pct"]) else f"{res['ess_step_pct']:.1f}%")
r1c5.metric(T["metrics"]["pm"], pm_str)
r1c6.metric(T["metrics"]["bw"], bw_str)

# Row 2: Full Time-Domain Step Specifications (%OS, td, tr, ts 2%/5%, tp, GM)
ts_val = specs["ts"] if ts_mode == "2%" else specs.get("ts_5", np.nan)
ts_lbl = T["metrics"]["ts"] if ts_mode == "2%" else T["metrics"]["ts5"]
r2c1, r2c2, r2c3, r2c4, r2c5, r2c6 = st.columns(6)
r2c1.metric(T["metrics"]["os"], "N/A" if np.isnan(specs["os_pct"]) else f"{specs['os_pct']:.1f}%")
r2c2.metric(T["metrics"]["td"], "N/A" if np.isnan(specs.get("td", np.nan)) else f"{specs['td']:.2f} s")
r2c3.metric(T["metrics"]["tr"], "N/A" if np.isnan(specs["tr"]) else f"{specs['tr']:.2f} s")
ts_card_str = (
    f"> {float(res['t'][-1]):.0f} s"
    if (res["is_stable"] and np.isnan(ts_val) and np.isfinite(specs["os_pct"]))
    else ("N/A" if np.isnan(ts_val) else f"{ts_val:.2f} s")
)
r2c4.metric(ts_lbl, ts_card_str)
r2c5.metric(T["metrics"]["tp"], "N/A" if np.isnan(specs["tp"]) else f"{specs['tp']:.2f} s")
r2c6.metric(T["metrics"]["gm"], gm_str)

# Closed-Loop Poles Table Expander
with st.expander(T["cl_poles_expander"], expanded=False):
    pole_rows = []
    for idx_p, p in enumerate(res["cl_poles"], start=1):
        re_p, im_p = float(np.real(p)), float(np.imag(p))
        wn_p = float(abs(p))
        zeta_p = float(-re_p / wn_p) if wn_p > 1e-6 else 0.0
        pole_str = f"{re_p:.3f}" if abs(im_p) < 1e-4 else f"{re_p:.3f} {'+' if im_p >= 0 else '-'} j{abs(im_p):.3f}"
        if lang == "en":
            hp_lbl = "LHP (Stable)" if re_p < -1e-5 else ("jω Axis" if abs(re_p) <= 1e-5 else "RHP (Unstable)")
            pole_rows.append({
                "Pole #": f"p{idx_p}",
                "Location (s = σ + jω)": pole_str,
                "Damping Ratio (ζ)": round(zeta_p, 3),
                "Natural Freq ωn (rad/s)": round(wn_p, 3),
                "Half-Plane": hp_lbl,
            })
        else:
            hp_lbl = "LHP (Kararlı)" if re_p < -1e-5 else ("jω Ekseni" if abs(re_p) <= 1e-5 else "RHP (Kararsız)")
            pole_rows.append({
                "Kutup #": f"p{idx_p}",
                "Konum (s = σ + jω)": pole_str,
                "Sönüm Oranı (ζ)": round(zeta_p, 3),
                "Doğal Frekans ωn (rad/s)": round(wn_p, 3),
                "Yarı Düzlem": hp_lbl,
            })
    st.dataframe(pd.DataFrame(pole_rows), hide_index=True, **_stretch_kw(st.dataframe))

# Ziegler-Nichols Full Diagnostic Table (Method 1 / Method 2) & PID Effects Guide
with st.expander(T["zn_expander"], expanded=False):
    zn_info = compute_ziegler_nichols_details(active_plant_tf)
    m_code = zn_info["method_code"]
    if m_code == "method2":
        st.markdown(
            (
                f"**Detected Method:** Ziegler-Nichols **Method 2 (Ultimate Gain / Critical Oscillation)** — "
                f"$K_{{cr}} = {zn_info['K_cr']:.3f}$, $\\omega_{{cr}} = {zn_info['w_cr']:.3f}\\ \\text{{rad/s}}$, "
                f"$P_{{cr}} = {zn_info['P_cr']:.4f}\\ \\text{{s}}$  \n"
                f"**Root-Locus Double-Zero PID Form:** "
                f"$G_c(s) = {zn_info['k_rl_pid']:.4f}\\,\\frac{{(s + {zn_info['double_zero_a']:.4f})^2}}{{s}}$"
            )
            if lang == "en"
            else (
                f"**Tespit Edilen Yöntem:** Ziegler-Nichols **2. Yöntem (Kritik Kazanç / Sürekli Salınım)** — "
                f"$K_{{cr}} = {zn_info['K_cr']:.3f}$, $\\omega_{{cr}} = {zn_info['w_cr']:.3f}\\ \\text{{rad/s}}$, "
                f"$P_{{cr}} = {zn_info['P_cr']:.4f}\\ \\text{{s}}$  \n"
                f"**Kök Yer Eğrisi Çift Sıfırlı PID Formu:** "
                f"$G_c(s) = {zn_info['k_rl_pid']:.4f}\\,\\frac{{(s + {zn_info['double_zero_a']:.4f})^2}}{{s}}$"
            )
        )
    elif m_code == "method1":
        st.markdown(
            (
                f"**Detected Method:** Ziegler-Nichols **Method 1 (Open-Loop Step / FOPDT S-Curve)** — "
                f"$K_{{dc}} = {zn_info['K_dc']:.3f}$, Delay $L = {zn_info['L']:.4f}\\ \\text{{s}}$, "
                f"Time Constant $T = {zn_info['T']:.4f}\\ \\text{{s}}$  \n"
                f"**Root-Locus Double-Zero PID Form:** "
                f"$G_c(s) = {zn_info['k_rl_pid']:.4f}\\,\\frac{{(s + {zn_info['double_zero_a']:.4f})^2}}{{s}}$"
            )
            if lang == "en"
            else (
                f"**Tespit Edilen Yöntem:** Ziegler-Nichols **1. Yöntem (Açık Çevrim S-Eğrisi / FOPDT)** — "
                f"$K_{{dc}} = {zn_info['K_dc']:.3f}$, Gecikme Zamanı $L = {zn_info['L']:.4f}\\ \\text{{s}}$, "
                f"Zaman Sabiti $T = {zn_info['T']:.4f}\\ \\text{{s}}$  \n"
                f"**Kök Yer Eğrisi Çift Sıfırlı PID Formu:** "
                f"$G_c(s) = {zn_info['k_rl_pid']:.4f}\\,\\frac{{(s + {zn_info['double_zero_a']:.4f})^2}}{{s}}$"
            )
        )
    else:
        st.markdown(
            "**Detected Method:** Algebraic Pole-Placement (Open-loop unstable or double-integrator plant — classic ZN Method 1/2 not directly applicable)."
            if lang == "en"
            else "**Tespit Edilen Yöntem:** Cebirsel Kutup Atama (Açık çevrim kararsız veya çift integratörlü sistem — klasik ZN 1/2 doğrudan uygulanamaz)."
        )

    zn_rows_fmt = []
    for row in zn_info["table"]:
        zn_rows_fmt.append({
            "Controller" if lang == "en" else "Denetleyici": row["Type"],
            "Kp": f"{row['Kp']:.4g}",
            "Ti (s)": "∞" if np.isinf(row["Ti"]) else f"{row['Ti']:.4g}",
            "Td (s)": f"{row['Td']:.4g}",
            "Ki = Kp/Ti": f"{row['Ki']:.4g}",
            "Kd = Kp·Td": f"{row['Kd']:.4g}",
        })
    st.dataframe(pd.DataFrame(zn_rows_fmt), hide_index=True, **_stretch_kw(st.dataframe))

    st.markdown(f"**{T['pid_effects_title']}**")
    if lang == "en":
        pid_eff_df = pd.DataFrame([
            {"Parameter (↑)": "Kp (Proportional)", "Rise Time (tr)": "Decreases", "Overshoot (%OS)": "Increases", "Settling Time (ts)": "Small Change", "Steady-State Error (e_ss)": "Decreases"},
            {"Parameter (↑)": "Ki (Integral)", "Rise Time (tr)": "Decreases", "Overshoot (%OS)": "Increases", "Settling Time (ts)": "Increases", "Steady-State Error (e_ss)": "Eliminates (0)"},
            {"Parameter (↑)": "Kd (Derivative)", "Rise Time (tr)": "Small Change", "Overshoot (%OS)": "Decreases", "Settling Time (ts)": "Decreases", "Steady-State Error (e_ss)": "Small Change"},
        ])
    else:
        pid_eff_df = pd.DataFrame([
            {"Parametre (↑)": "Kp (Oransal)", "Yükselme Zamanı (tr)": "Azalır", "Aşma Değeri (%OS)": "Artar", "Yerleşme Zamanı (ts)": "Küçük Değişim", "Kalıcı Hal Hatası (e_ss)": "Azalır"},
            {"Parametre (↑)": "Ki (İntegral)", "Yükselme Zamanı (tr)": "Azalır", "Aşma Değeri (%OS)": "Artar", "Yerleşme Zamanı (ts)": "Artar", "Kalıcı Hal Hatası (e_ss)": "Sıfırlar (Kalmaz)"},
            {"Parametre (↑)": "Kd (Türevsel)", "Yükselme Zamanı (tr)": "Küçük Değişim", "Aşma Değeri (%OS)": "Azalır", "Yerleşme Zamanı (ts)": "Azalır", "Kalıcı Hal Hatası (e_ss)": "Küçük Değişim"},
        ])
    st.dataframe(pid_eff_df, hide_index=True, **_stretch_kw(st.dataframe))

# Circuit Realization Calculator (Smart context-aware inputs per active controller)
with st.expander(T["circuit_expander"], expanded=False):
    c_ref_uF, c2_ref_uF, r1_ref_kohm = 1.0, 0.1, 10.0
    if ctrl_key == "P":
        r1_ref_kohm = float(
            st.number_input(
                "Reference Input Resistor R₁ (kΩ)" if lang == "en" else "Referans Giriş Direnci R₁ (kΩ)",
                0.1,
                1000.0,
                10.0,
                1.0,
                key="circ_r1_kohm",
            )
        )
    elif ctrl_key in ("PID_RL", "PID_IND"):
        c2_ref_uF = float(
            st.number_input(
                "Feedback Capacitor C₂ (µF)" if lang == "en" else "Geri Besleme Kondansatörü C₂ (µF)",
                0.01,
                100.0,
                0.1,
                0.05,
                key="circ_c2_uF",
            )
        )
    else:
        c_ref_uF = float(
            st.number_input(
                "Reference Capacitor C (µF)" if lang == "en" else "Referans Kondansatör C (µF)",
                0.01,
                100.0,
                1.0,
                0.1,
                key="circ_c_uF",
            )
        )

    circ = compute_circuit_realization(
        ctrl_key,
        ctrl_params,
        ctrl_data,
        effective_k,
        c_uF=c_ref_uF,
        c2_uF=c2_ref_uF,
        r1_kohm=r1_ref_kohm,
    )

    col_act, col_pas = st.columns(2)
    with col_act:
        st.markdown("**Active Op-Amp Circuit**" if lang == "en" else "**Aktif Op-Amp Devresi**")
        if circ["active_formula"]:
            st.latex(circ["active_formula"])
        if circ["active_components"]:
            st.table(pd.DataFrame([circ["active_components"]]))
    with col_pas:
        st.markdown("**Passive RC Network**" if lang == "en" else "**Pasif RC Devresi**")
        if circ["passive_components"]:
            st.latex(circ["passive_formula"])
            st.table(pd.DataFrame([circ["passive_components"]]))
        else:
            st.info(
                "Passive RC network applies to Lag, Lead, and Lag-Lead compensators (P gain > 1, PI, PD, and PID require an active Op-Amp)."
                if lang == "en"
                else "Pasif RC devre yalnızca Lag, Lead ve Lag-Lead kompanzatörler için geçerlidir (P kazanç > 1, PI, PD ve PID aktif Op-Amp gerektirir)."
            )
    st.caption(circ["note"])

# Before vs. After Performance Comparison (Independent Collapsible Section)
with st.expander(T["compare_expander"], expanded=False):
    st.markdown(
        "**Uncompensated $G(s)$ vs. Active Controller $C(s)G(s)$**"
        if lang == "en"
        else "**Denetleyicisiz $G(s)$ vs. Aktif Denetleyici $C(s)G(s)$**"
    )
    cmp_rows = compute_uncomp_vs_comp_comparison(active_plant_tf, res, freq_data, ts_mode=ts_mode, lang=lang)
    st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, **_stretch_kw(st.dataframe))

# Export Code & Lab Report (Independent Collapsible Section)
with st.expander(T["export_expander"], expanded=False):
    exp_art = generate_export_artifacts(
        plant_data["name"],
        ctrl_data["description"],
        plant_data["tf"],
        full_controller,
        res,
        freq_data,
        delay_L=delay_L,
        ts_mode=ts_mode,
    )
    exp_t1, exp_t2, exp_t3 = st.tabs(
        ["MATLAB Script (.m)", "Python (python-control)", "Lab Report (.md)"]
        if lang == "en"
        else ["MATLAB Kodu (.m)", "Python (python-control)", "Laboratuvar Raporu (.md)"]
    )
    with exp_t1:
        st.code(exp_art["matlab_code"], language="matlab")
        st.download_button(
            "Download MATLAB Script (.m)" if lang == "en" else "MATLAB Dosyasını İndir (.m)",
            data=exp_art["matlab_code"],
            file_name="controllab_verify.m",
            mime="text/plain",
            key="dl_matlab_m",
        )
    with exp_t2:
        st.code(exp_art["python_code"], language="python")
        st.download_button(
            "Download Python Script (.py)" if lang == "en" else "Python Dosyasını İndir (.py)",
            data=exp_art["python_code"],
            file_name="controllab_verify.py",
            mime="text/x-python",
            key="dl_python_py",
        )
    with exp_t3:
        st.code(exp_art["markdown_report"], language="markdown")
        st.download_button(
            "Download Lab Report (.md)" if lang == "en" else "Raporu İndir (.md)",
            data=exp_art["markdown_report"],
            file_name="controllab_report.md",
            mime="text/markdown",
            key="dl_report_md",
        )

# Actuator Saturation Status
if res["is_saturated"]:
    st.warning(T["sat_warn"].format(peak=res["peak_effort"], unit=plant_data["input_unit"], limit=plant_data["actuator_limit"]))
else:
    st.success(T["sat_ok"].format(peak=res["peak_effort"], unit=plant_data["input_unit"], limit=plant_data["actuator_limit"]))

# Optional 4-Regime Prototype Comparison Chart
if show_proto_compare and domain_idx == 4 and eq_idx == 0:
    with st.container(border=True):
        st.subheader(T["proto_compare_title"])
        t_p = np.linspace(0, 10.0 / max(wn, 0.5), 500)
        fig_proto = go.Figure()
        for z_val, lbl_key, color_p in [
            (0.0, "undamped", "red"),
            (0.3, "underdamped", "cyan"),
            (1.0, "critical", "lime"),
            (2.0, "overdamped", "orange"),
        ]:
            sys_p = ct.tf([k_dc * (wn**2)], [1.0, 2.0 * z_val * wn, wn**2])
            y_p = np.squeeze(ct.step_response(sys_p, T=t_p).outputs)
            fig_proto.add_trace(
                go.Scatter(x=t_p, y=y_p, name=T["damping_regimes"][lbl_key], line=dict(width=2.5, color=color_p))
            )
        fig_proto.add_hline(y=k_dc, line_dash="dash", line_color="gray")
        fig_proto.update_layout(
            xaxis_title="Time (s)" if lang == "en" else "Zaman (s)",
            yaxis_title="Step Output y(t)" if lang == "en" else "Basamak Çıkışı y(t)",
            height=380,
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            margin=dict(b=90),
        )
        st.plotly_chart(fig_proto, **_stretch_kw(st.plotly_chart))

# ==========================================
# TABS: Plots, Routh-Hurwitz & Student Guides
# ==========================================
tab_rl, tab_bode, tab_nyq, tab_nichols, tab_routh, tab_step, tab_u, tab_ramp, tab_sine = st.tabs(T["tabs"])

with tab_rl:
    # Target-Spec Root Locus Designer (PD, PI, Lead, Lag, PID, Lag-Lead + Live Preview + Apply Button)
    custom_design = None
    selected_design_mode = "Auto"
    preview_zeros: list[float] = []
    preview_poles: list[float] = []

    with st.expander(T["rl_designer_expander"], expanded=False):
        st.caption(T["rl_designer_hint"])
        use_target_spec = st.checkbox(
            "Show sgrid & Preview on Root Locus" if lang == "en" else "Kök Yer Eğrisinde sgrid ve Önizlemeyi Göster",
            value=False,
            key="use_rl_target_spec",
        )
        dc2, dc3, dc4, dc5 = st.columns(4)
        design_modes = ["Auto", "PD", "PI", "Lead", "Lag", "PID", "Lag-Lead"]
        selected_design_mode = dc2.selectbox(
            "Compensator Type" if lang == "en" else "Denetleyici Tipi",
            design_modes,
            key="rl_design_mode",
        )
        t_os = dc3.number_input("Target %OS" if lang == "en" else "Hedef %OS", 0.5, 90.0, 20.0, 1.0, key="rl_target_os")
        t_kind = dc4.selectbox("Time Spec" if lang == "en" else "Zaman Kriteri", ["Tp", "Ts (2%)"], key="rl_time_kind")
        t_val = dc5.number_input("Target Time (s)" if lang == "en" else "Hedef Süre (s)", 0.02, 50.0, 0.198, 0.05, format="%.4g", key="rl_target_time")

        # Context-aware optional parameter inputs based on selected compensator type
        opt_c1, opt_c2, opt_c3 = st.columns(3)
        t_chosen_z = 6.0
        t_pi_z1 = 0.5
        t_lag_p = 0.01
        t_lag_factor = 4.713
        if selected_design_mode in ("Auto", "Lead", "Lag", "Lag-Lead"):
            z_lbl = (
                "Chosen Zero z_c (Lead / Lag)"
                if lang == "en"
                else "Seçilen Sıfır z_c (Lead / Lag)"
            )
            t_chosen_z = float(opt_c1.number_input(z_lbl, 0.05, 100.0, 6.0, 0.5, format="%.4g", key="rl_lead_z"))
        if selected_design_mode in ("Auto", "PID"):
            t_pi_z1 = float(
                opt_c2.number_input(
                    "PI Zero z₁ (near origin)" if lang == "en" else "PI Sıfırı z₁ (orijine yakın)",
                    0.01,
                    10.0,
                    0.5,
                    0.1,
                    format="%.4g",
                    key="rl_pi_z1",
                )
            )
        if selected_design_mode == "Lag-Lead":
            t_lag_p = float(opt_c2.number_input("Lag Pole p_lag" if lang == "en" else "Lag Kutbu p_lag", 0.001, 1.0, 0.01, 0.005, format="%.4g", key="rl_ll_plag"))
            t_lag_factor = float(opt_c3.number_input("Error Factor (z_lag/p_lag)" if lang == "en" else "Hata Azaltma Çarpanı", 1.1, 50.0, 4.713, 0.5, format="%.4g", key="rl_ll_fac"))

        custom_design = design_root_locus_compensator(
            active_plant_tf,
            target_os_pct=t_os,
            time_spec_type="Tp" if t_kind == "Tp" else "Ts",
            target_time=t_val,
            lead_zero=t_chosen_z,
            lag_pole=t_lag_p,
            lag_error_factor=t_lag_factor,
            pi_zero=t_pi_z1,
        )
        phase_hint_en = "Lead / PD needed (φ > 0)" if custom_design["phi_req_deg"] >= 0 else "Lag / PI needed (φ < 0)"
        phase_hint_tr = "Lead / PD gerekli (φ > 0)" if custom_design["phi_req_deg"] >= 0 else "Lag / PI gerekli (φ < 0)"
        st.markdown(
            (
                f"**Target Spec:** $\\%OS = {custom_design['target_os_pct']:g}\\% \\Rightarrow \\zeta = {custom_design['zeta']:.3f}$ "
                f"($\\theta = {custom_design['theta_deg']:.2f}^\\circ$) | "
                f"**Target Dominant Pole:** $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$  \n"
                f"**Angle Criterion at $s_d$:** $\\angle G(s_d) = {custom_design['g_angle_deg']:.2f}^\\circ$, "
                f"Required Phase $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.2f}^\\circ$ *({phase_hint_en})*"
            )
            if lang == "en"
            else (
                f"**Hedef Kriter:** $\\%OS = {custom_design['target_os_pct']:g}\\% \\Rightarrow \\zeta = {custom_design['zeta']:.3f}$ "
                f"($\\theta = {custom_design['theta_deg']:.2f}^\\circ$) | "
                f"**Hedef Baskın Kutup:** $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$  \n"
                f"**$s_d$ Noktasında Açı Koşulu:** $\\angle G(s_d) = {custom_design['g_angle_deg']:.2f}^\\circ$, "
                f"Gerekli Faz Katkısı $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.2f}^\\circ$ *({phase_hint_tr})*"
            )
        )

        # Build candidate designs based on selected_design_mode
        candidates: list[dict] = []
        if selected_design_mode in ("Auto", "PD") and custom_design["pd_valid"]:
            k_v = custom_design["pd_k"]
            candidates.append({
                "key": "PD",
                "label": "PD: K(s + z_c)",
                "zeros": [custom_design["pd_z"]],
                "poles": [],
                "k": k_v,
                "row": {"Design": "PD: K(s + z_c)", "Zero(s)": f"{custom_design['pd_z']:.3f}", "Pole(s)": "—", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 3, "widget_updates": {"w_pd_zd": round(custom_design["pd_z"], 4), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })
        if selected_design_mode in ("Auto", "PI") and custom_design["pi_valid"]:
            k_v = custom_design["pi_k"]
            candidates.append({
                "key": "PI",
                "label": "PI: K(s + z_i)/s",
                "zeros": [custom_design["pi_z"]],
                "poles": [0.0],
                "k": k_v,
                "row": {"Design": "PI: K(s + z_i)/s", "Zero(s)": f"{custom_design['pi_z']:.3f}", "Pole(s)": "0", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 1, "widget_updates": {"w_pi_zi": round(custom_design["pi_z"], 4), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })
        if selected_design_mode in ("Auto", "Lead") and custom_design["lead_valid"]:
            k_v = custom_design["lead_k"]
            candidates.append({
                "key": "Lead",
                "label": "Lead: K(s + z_c)/(s + p_c)",
                "zeros": [custom_design["lead_z"]],
                "poles": [custom_design["lead_p"]],
                "k": k_v,
                "row": {"Design": "Lead: K(s + z_c)/(s + p_c)", "Zero(s)": f"{custom_design['lead_z']:.3f}", "Pole(s)": f"{custom_design['lead_p']:.3f}", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 4, "widget_updates": {"w_lead_z": round(custom_design["lead_z"], 4), "w_lead_p": round(custom_design["lead_p"], 4), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })
        if selected_design_mode in ("Auto", "Lag") and custom_design["lag_exact_valid"]:
            k_v = custom_design["lag_exact_k"]
            candidates.append({
                "key": "Lag",
                "label": "Lag: K(s + z_c)/(s + p_c)",
                "zeros": [custom_design["lag_exact_z"]],
                "poles": [custom_design["lag_exact_p"]],
                "k": k_v,
                "row": {"Design": "Lag: K(s + z_c)/(s + p_c)", "Zero(s)": f"{custom_design['lag_exact_z']:.4f}", "Pole(s)": f"{custom_design['lag_exact_p']:.4f}", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 2, "widget_updates": {"w_lag_z": round(custom_design["lag_exact_z"], 5), "w_lag_p": round(custom_design["lag_exact_p"], 5), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })
        if selected_design_mode in ("Auto", "PID") and custom_design["pid_valid"]:
            k_v = custom_design["pid_k"]
            candidates.append({
                "key": "PID",
                "label": "PID: K(s + z₁)(s + z₂)/s",
                "zeros": [custom_design["pid_z1"], custom_design["pid_z2"]],
                "poles": [0.0],
                "k": k_v,
                "row": {"Design": "PID: K(s + z₁)(s + z₂)/s", "Zero(s)": f"{custom_design['pid_z1']:.3f}, {custom_design['pid_z2']:.3f}", "Pole(s)": "0", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 5, "widget_updates": {"w_pidrl_z1": round(custom_design["pid_z1"], 4), "w_pidrl_z2": round(custom_design["pid_z2"], 4), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })
        if selected_design_mode == "Lag-Lead" and custom_design["lag_lead_valid"]:
            k_v = custom_design["lag_lead_k"]
            candidates.append({
                "key": "Lag-Lead",
                "label": "Lag-Lead",
                "zeros": [custom_design["lag_z"], custom_design["lead_z"]],
                "poles": [custom_design["lag_p"], custom_design["lead_p"]],
                "k": k_v,
                "row": {"Design": "Lag-Lead", "Zero(s)": f"{custom_design['lag_z']:.5f}, {custom_design['lead_z']:.3f}", "Pole(s)": f"{custom_design['lag_p']:.4f}, {custom_design['lead_p']:.3f}", "Gain K": f"{k_v:.3f}"},
                "apply": {"ctrl_idx": 7, "widget_updates": {"w_ll_zlag": round(custom_design["lag_z"], 5), "w_ll_plag": round(custom_design["lag_p"], 5), "w_ll_zlead": round(custom_design["lead_z"], 4), "w_ll_plead": round(custom_design["lead_p"], 4), "high_gain_mode_cb": k_v > 1000.0, "w_k_exact" if k_v > 1000.0 else "w_k_slider": round(k_v, 3)}},
            })

        if candidates:
            st.dataframe(pd.DataFrame([c["row"] for c in candidates]), hide_index=True, **_stretch_kw(st.dataframe))
            # Preview the primary candidate's zeros/poles on the Root Locus plot
            primary_cand = candidates[0]
            preview_zeros = primary_cand["zeros"]
            preview_poles = primary_cand["poles"]

            btn_cols = st.columns(len(candidates))
            for idx_c, cand in enumerate(candidates):
                btn_lbl = (
                    f"Apply {cand['key']} to System"
                    if lang == "en"
                    else f"{cand['key']} Tasarımını Uygula"
                )
                if btn_cols[idx_c].button(btn_lbl, key=f"btn_apply_rl_{cand['key']}", **_stretch_kw(btn_cols[idx_c].button)):
                    st.session_state["_pending_rl_apply"] = cand["apply"]
                    st.rerun()
        else:
            # Even when invalid for chosen z_c, preview the chosen z_c so the user sees where -z_c lies on the s-plane
            if selected_design_mode in ("Auto", "Lead", "Lag", "Lag-Lead"):
                preview_zeros = [t_chosen_z]
            st.warning(
                "No valid single real LHP compensator matches this mode & z_c at s_d. Switch Compensator Type (e.g. Auto / Lag / PI when φ < 0, or PD / Lead when φ > 0) or adjust z_c."
                if lang == "en"
                else "Bu mod ve z_c için s_d noktasında geçerli tek gerçek LHP kompanzatör bulunamadı. Denetleyici Tipini değiştirin (φ < 0 için Auto / Lag / PI, φ > 0 için PD / Lead) veya z_c değerini ayarlayın."
            )

    fig_rl = go.Figure()
    branches = rl_data["branches"]
    for b_idx in range(branches.shape[1]):
        fig_rl.add_trace(
            go.Scatter(
                x=np.real(branches[:, b_idx]),
                y=np.imag(branches[:, b_idx]),
                mode="lines",
                name=f"Branch {b_idx + 1}",
                line=dict(width=2.5),
            )
        )

    ol_p = rl_data["ol_poles"]
    if len(ol_p) > 0:
        fig_rl.add_trace(
            go.Scatter(
                x=np.real(ol_p),
                y=np.imag(ol_p),
                mode="markers",
                name="Open-Loop Poles (×)",
                marker=dict(symbol="x", size=12, color="cyan", line=dict(width=2)),
            )
        )

    ol_z = rl_data["ol_zeros"]
    if len(ol_z) > 0:
        fig_rl.add_trace(
            go.Scatter(
                x=np.real(ol_z),
                y=np.imag(ol_z),
                mode="markers",
                name="Open-Loop Zeros (○)",
                marker=dict(symbol="circle-open", size=13, color="lime", line=dict(width=2.5)),
            )
        )

    cl_p = rl_data["current_cl_poles"]
    if len(cl_p) > 0:
        fig_rl.add_trace(
            go.Scatter(
                x=np.real(cl_p),
                y=np.imag(cl_p),
                mode="markers",
                name="Closed-Loop Poles (★)",
                marker=dict(symbol="star", size=15, color="red", line=dict(width=1, color="white")),
            )
        )

    fig_rl.add_vline(x=0, line_width=2, line_color="yellow", annotation_text="jω Axis")
    fig_rl.add_hline(y=0, line_width=1, line_color="gray")

    core_list = [ol_p]
    if len(ol_z) > 0:
        core_list.append(ol_z)
    if custom_design is not None and st.session_state.get("use_rl_target_spec", False):
        core_list.append(np.array([-custom_design["sigma"] + 1j * custom_design["wd"], -custom_design["sigma"] - 1j * custom_design["wd"]]))
    core_pts = np.concatenate(core_list) if core_list else np.array([], dtype=complex)
    core_scale = max(15.0, float(np.max(np.abs(core_pts)))) if len(core_pts) > 0 else 15.0
    max_frame_radius = max(80.0, 4.0 * core_scale)

    extra_pts = [cl_p]
    if custom_design is not None and st.session_state.get("use_rl_target_spec", False):
        if preview_zeros:
            extra_pts.append(np.array([-z + 0j for z in preview_zeros]))
        if preview_poles:
            extra_pts.append(np.array([-p + 0j for p in preview_poles]))
    extra_all = np.concatenate(extra_pts) if extra_pts else np.array([], dtype=complex)
    in_frame_extra = extra_all[np.abs(extra_all) <= max_frame_radius] if len(extra_all) > 0 else np.array([], dtype=complex)
    far_outliers = extra_all[np.abs(extra_all) > max_frame_radius] if len(extra_all) > 0 else np.array([], dtype=complex)

    framed_pts = np.concatenate([core_pts, in_frame_extra]) if (len(core_pts) + len(in_frame_extra)) > 0 else np.array([], dtype=complex)
    if len(framed_pts) > 0:
        x_min = min(-15.0, float(np.min(np.real(framed_pts))) * 1.25 - 2.0)
        x_max = max(5.0, float(np.max(np.real(framed_pts))) * 1.25 + 2.0)
        y_max = max(10.0, float(np.max(np.abs(np.imag(framed_pts)))) * 1.25 + 2.0)
    else:
        x_min, x_max, y_max = -15.0, 5.0, 10.0

    # Optional constant-damping-ratio (zeta = cos(theta)) rays in the Left-Half Plane
    if show_zeta_rays:
        r_ray = float(np.hypot(x_min, y_max))
        for z_ray in [0.3, 0.5, 0.7]:
            theta = float(np.arccos(z_ray))
            xr = -r_ray * np.cos(theta)
            yr = r_ray * np.sin(theta)
            fig_rl.add_trace(
                go.Scatter(
                    x=[0.0, xr, None, 0.0, xr],
                    y=[0.0, yr, None, 0.0, -yr],
                    mode="lines",
                    name=f"ζ = {z_ray}",
                    line=dict(width=1.0, dash="dot", color="rgba(180, 190, 210, 0.45)"),
                    hoverinfo="name",
                )
            )

    # Highlight custom target sgrid(zeta) ray & target dominant pole s_d when RL Designer is enabled
    if custom_design is not None and st.session_state.get("use_rl_target_spec", False):
        r_t = float(np.hypot(x_min, y_max))
        th_t = float(np.arccos(custom_design["zeta"]))
        xr_t, yr_t = -r_t * np.cos(th_t), r_t * np.sin(th_t)
        fig_rl.add_trace(
            go.Scatter(
                x=[0.0, xr_t, None, 0.0, xr_t],
                y=[0.0, yr_t, None, 0.0, -yr_t],
                mode="lines",
                name=f"Target sgrid ζ = {custom_design['zeta']:.3f} ({custom_design['target_os_pct']:g}% OS)",
                line=dict(width=1.8, dash="dash", color="magenta"),
            )
        )
        fig_rl.add_trace(
            go.Scatter(
                x=[-custom_design["sigma"], -custom_design["sigma"]],
                y=[custom_design["wd"], -custom_design["wd"]],
                mode="markers",
                name="Target Pole s_d (◆)",
                marker=dict(symbol="diamond", size=12, color="magenta", line=dict(width=1.5, color="white")),
            )
        )
        if preview_zeros:
            fig_rl.add_trace(
                go.Scatter(
                    x=[-z for z in preview_zeros],
                    y=[0.0] * len(preview_zeros),
                    mode="markers",
                    name="Designed Zero Preview (○)",
                    marker=dict(symbol="circle-open", size=15, color="orange", line=dict(width=2.5)),
                )
            )
        if preview_poles:
            fig_rl.add_trace(
                go.Scatter(
                    x=[-p for p in preview_poles],
                    y=[0.0] * len(preview_poles),
                    mode="markers",
                    name="Designed Pole Preview (×)",
                    marker=dict(symbol="x", size=14, color="orange", line=dict(width=2.5)),
                )
            )

    fig_rl.update_layout(
        title=f"Root Locus — {T['ctrl_types'][ctrl_idx]}",
        xaxis_title="Real Axis σ (s⁻¹)",
        yaxis_title="Imaginary Axis jω (rad/s)",
        xaxis=dict(range=[x_min, x_max], zeroline=False),
        yaxis=dict(range=[-y_max, y_max], zeroline=False),
        height=440,
    )
    st.plotly_chart(fig_rl, **_stretch_kw(st.plotly_chart))
    if len(far_outliers) > 0:
        out_str = format_complex_list(far_outliers)
        st.caption(
            f"Zoomed to dominant poles/zeros (`[{x_min:.1f}, {x_max:.1f}]`). Far-away pole/zero at {out_str} lies outside the default view — use Plotly zoom-out if needed."
            if lang == "en"
            else f"Baskın kutup/sıfır bölgesine odaklanıldı (`[{x_min:.1f}, {x_max:.1f}]`). Uzaktaki kutup/sıfır ({out_str}) varsayılan görünüm dışındadır — görmek için grafiği uzaklaştırabilirsiniz."
        )

    # Compute asymptote geometry for student guide
    n_poles, n_zeros = len(ol_p), len(ol_z)
    asymp_count = max(0, n_poles - n_zeros)
    if asymp_count > 0:
        sigma_a = float((np.sum(np.real(ol_p)) - np.sum(np.real(ol_z))) / asymp_count)
        angles_deg = [((2 * k + 1) * 180.0) / asymp_count for k in range(asymp_count)]
        angles_str = ", ".join(f"{ang:.1f}°" for ang in angles_deg)
        asymp_detail_en = f"Centroid $\\sigma_a = {sigma_a:.2f}$, Angles $\\theta_a = [{angles_str}]$"
        asymp_detail_tr = f"Ağırlık Merkezi (Centroid) $\\sigma_a = {sigma_a:.2f}$, Asimptot Açıları $\\theta_a = [{angles_str}]$"
    else:
        asymp_detail_en = "All branches terminate at finite zeros (no asymptotes to infinity)."
        asymp_detail_tr = "Tüm dallar sonlu sıfırlarda sonlanır (sonsuza giden asimptot yoktur)."

    dom_rl = rl_data["dominant_metrics"]
    if not res["is_stable"]:
        rl_diag_en = (
            "Closed-loop poles are in the RHP or on the $j\\omega$-axis (**Unstable / Marginal**). "
            "Reduce Gain $K$ into the stable range or add a **PD / Lead** compensator to pull branches leftward into LHP."
        )
        rl_diag_tr = (
            "Kapalı çevrim kutupları sağ yarı düzlemde (RHP) veya $j\\omega$ ekseninde (**Kararsız / Sınırda**). "
            "Kazancı ($K$) kararlı aralığa çekin veya dalları sola bükmek için **PD / Lead** kompanzatör ekleyin."
        )
    elif dom_rl["zeta"] < 0.4:
        rl_diag_en = (
            f"Stable but **lightly damped** ($\\zeta = {dom_rl['zeta']:.2f} < 0.4$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s), causing high oscillation/overshoot. "
            "Lower $K$ or add **PD / Lead** phase lead to move `★` closer to the $\\zeta = 0.5\\text{–}0.7$ rays."
        )
        rl_diag_tr = (
            f"Sistem kararlı ancak **düşük sönümlü** ($\\zeta = {dom_rl['zeta']:.2f} < 0.4$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s) — yüksek aşım oluşur. "
            "Kazancı düşürün veya `★` kutuplarını $\\zeta = 0.5\\text{–}0.7$ doğrularına çekmek için **PD / Lead** kullanın."
        )
    elif dom_rl["zeta"] <= 0.85:
        rl_diag_en = (
            f"**Well-damped stable design** ($\\zeta = {dom_rl['zeta']:.2f}$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s). "
            "Dominant `★` poles sit in the classic sweet spot balancing speed and low overshoot."
        )
        rl_diag_tr = (
            f"**İyi sönümlü kararlı tasarım** ($\\zeta = {dom_rl['zeta']:.2f}$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s). "
            "Baskın `★` kutupları hız ve düşük aşım arasında ideal bölgede yer alıyor."
        )
    else:
        rl_diag_en = (
            f"**Heavily damped / overdamped** ($\\zeta = {dom_rl['zeta']:.2f}$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s) — smooth with near-zero overshoot, but may be slower. "
            "Increase $K$ slightly or use **Lead** if faster rise/settling time is desired."
        )
        rl_diag_tr = (
            f"**Yüksek / aşırı sönümlü** ($\\zeta = {dom_rl['zeta']:.2f}$, $\\omega_n = {dom_rl['wn']:.2f}$ rad/s) — aşımsız ve yumuşak, ancak daha yavaş olabilir. "
            "Daha hızlı tepki için $K$'yi artırabilir veya **Lead** ekleyebilirsiniz."
        )

    ctrl_guide_rl = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="root_locus", lang=lang)

    # Dynamic explanation of the Root Locus Auto-Design Calculator when active or configured
    rl_preview_block_en = ""
    rl_preview_block_tr = ""
    if custom_design is not None and st.session_state.get("use_rl_target_spec", False):
        if candidates:
            c0 = candidates[0]
            z_txt = ", ".join(f"`s = -{z:.3g}`" for z in c0["zeros"]) if c0["zeros"] else "None"
            p_txt = ", ".join(f"`s = -{p:.3g}`" for p in c0["poles"]) if c0["poles"] else "None"
            rl_preview_block_en = (
                "\n\n**3. Auto-Design Calculator Preview (Active on Plot Above):**\n"
                f"- **Selected Mode:** `{selected_design_mode}` → Proposed **{c0['label']}** with Zero(s): {z_txt}, Pole(s): {p_txt}, Gain $K = {c0['k']:.3f}$.\n"
                f"- **How It Was Calculated:** Target `%OS = {custom_design['target_os_pct']:g}%` sets damping ratio $\\zeta = {custom_design['zeta']:.3f}$ (magenta dashed `sgrid` rays), and `{t_kind} = {t_val:g} s` pins the target dominant pole at $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$ (magenta `◆`). "
                f"At $s_d$, the bare plant angle is $\\angle G(s_d) = {custom_design['g_angle_deg']:.1f}^\\circ$, so the compensator must contribute $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.1f}^\\circ$ (orange preview `○`/`×`) to satisfy the Angle Criterion ($\\pm 180^\\circ$).\n"
                f"- **Preview vs. Live System:** Right now the left sidebar is still running **`{T['ctrl_types'][ctrl_idx]}`** (`★`). Click **`Apply {c0['key']} to System`** above to switch the live system to this design and snap `★` directly onto `◆`!"
            )
            rl_preview_block_tr = (
                "\n\n**3. Otomatik Tasarım Hesaplayıcısı Önizlemesi (Grafik Üzerinde Aktif):**\n"
                f"- **Seçili Mod:** `{selected_design_mode}` → Önerilen **{c0['label']}** | Sıfır(lar): {z_txt}, Kutup(lar): {p_txt}, Kazanç $K = {c0['k']:.3f}$.\n"
                f"- **Nasıl Hesaplandı?** Hedef `%OS = {custom_design['target_os_pct']:g}%` sönüm oranını $\\zeta = {custom_design['zeta']:.3f}$ (mor kesikli `sgrid` çizgileri) belirler; `{t_kind} = {t_val:g} s` ise hedef baskın kutbu $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$ (mor `◆`) noktasına sabitler. "
                f"Ham sistemin bu noktadaki açısı $\\angle G(s_d) = {custom_design['g_angle_deg']:.1f}^\\circ$ olduğundan, kompanzatör $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.1f}^\\circ$ faz katkısı (turuncu önizleme `○`/`×`) sağlayarak Açı Koşulunu ($\\pm 180^\\circ$) tamamlar.\n"
                f"- **Önizleme vs. Aktif Sistem:** Şu an sol menüde hâlâ **`{T['ctrl_types'][ctrl_idx]}`** (`★`) çalışıyor. Bu tasarımı canlı sisteme aktarıp `★` yıldızlarını `◆` üzerine oturtmak için yukarıdaki **`{c0['key']} Tasarımını Uygula`** butonuna basın!"
            )
        else:
            rl_preview_block_en = (
                "\n\n**3. Auto-Design Calculator Preview:**\n"
                f"- Selected mode **`{selected_design_mode}`** cannot satisfy $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.1f}^\\circ$ at $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$ with a single real LHP compensator for the current $z_c$. Switch mode to **`Auto`** (or `Lag/PI` when $\\phi < 0$, `PD/Lead` when $\\phi > 0$) or adjust $z_c$."
            )
            rl_preview_block_tr = (
                "\n\n**3. Otomatik Tasarım Hesaplayıcısı Önizlemesi:**\n"
                f"- Seçili **`{selected_design_mode}`** modu mevcut $z_c$ ile $s_d = -{custom_design['sigma']:.3f} \\pm j{custom_design['wd']:.3f}$ noktasında $\\phi_{{\\text{{req}}}} = {custom_design['phi_req_deg']:+.1f}^\\circ$ şartını sağlayamıyor. Modu **`Auto`** yapın (veya $\\phi < 0$ için `Lag/PI`, $\\phi > 0$ için `PD/Lead` seçin)."
            )

    with st.container(border=True):
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Root Locus)")
            st.markdown(
                f"- **Live Diagnosis:** {rl_diag_en}\n"
                f"- {ctrl_guide_rl}\n\n"
                "**1. How the Root Locus Curves Are Drawn ($K: 0 \\to \\infty$):**\n"
                f"- **Starting Points — Open-Loop Poles (`×`, $n = {n_poles}$):** {format_complex_list(ol_p)}. When gain $K = 0$, closed-loop poles sit directly on these `×` markers.\n"
                f"- **Ending Points — Open-Loop Zeros (`○`, $m = {n_zeros}$):** {format_complex_list(ol_z)}. As $K \\to \\infty$, $m$ branches terminate on these finite zeros.\n"
                f"- **Asymptotes ($n - m = {asymp_count}$):** Remaining {asymp_count} branch(es) travel toward infinity along {asymp_detail_en}.\n\n"
                "**2. Reading the Active Red Stars (`★`) on the $s$-Plane:**\n"
                f"- **Current Closed-Loop Poles (`★`):** {format_complex_list(cl_p)} | **Critical Stability Gain Range:** `{crit_summary}`.\n"
                "- **Left vs. Right (Stability & Speed):** Every `★` must stay left of the yellow $j\\omega$-axis ($\\sigma < 0$). Further left $\\Rightarrow$ faster settling ($t_s \\approx 4/|\\sigma|$).\n"
                "- **Angle from Negative Real Axis ($\\zeta = \\cos\\theta$):** Higher angle $\\Rightarrow$ lower $\\zeta$ and larger overshoot `%OS`."
                + rl_preview_block_en
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Kök Yer Eğrisi)")
            st.markdown(
                f"- **Canlı Teşhis:** {rl_diag_tr}\n"
                f"- {ctrl_guide_rl}\n\n"
                "**1. Kök Yer Eğrisi Nasıl Oluşur? ($K: 0 \\to \\infty$):**\n"
                f"- **Başlangıç — Açık Çevrim Kutupları (`×`, $n = {n_poles}$):** {format_complex_list(ol_p, lang='tr')}. Kazanç $K = 0$ iken kapalı çevrim kutupları tam bu noktadadır.\n"
                f"- **Bitiş — Açık Çevrim Sıfırları (`○`, $m = {n_zeros}$):** {format_complex_list(ol_z, lang='tr')}. Kazanç arttıkça $m$ adet dal bu sıfırlara ulaşır.\n"
                f"- **Asimptotlar ($n - m = {asymp_count}$):** Kalan {asymp_count} dal sonsuza gider ({asymp_detail_tr}).\n\n"
                "**2. Aktif Kırmızı Yıldızların (`★`) Okunması:**\n"
                f"- **Mevcut Kapalı Çevrim Kutupları (`★`):** {format_complex_list(cl_p, lang='tr')} | **Kritik Kararlılık Kazancı:** `{crit_summary}`.\n"
                "- **Sola/Sağa Hareket:** Tüm `★` işaretleri sarı $j\\omega$ ekseninin solunda ($\\sigma < 0$) olmalıdır. Sola gittikçe sistem hızlanır ($t_s \\approx 4/|\\sigma|$).\n"
                "- **Açı ve Sönüm ($\\zeta = \\cos\\theta$):** Yukarı çıktıkça $\\zeta$ düşer ve aşım (`%OS`) artar."
                + rl_preview_block_tr
            )

with tab_bode:
    bode_view = st.radio(
        "Bode View" if lang == "en" else "Bode Görünümü",
        [0, 1],
        format_func=lambda i: T["bode_views"][i],
        horizontal=True,
        label_visibility="collapsed",
        key="bode_view_mode",
    )

    if bode_view == 0:
        bc1, bc2, bc3 = st.columns([1.6, 1.5, 0.85])
        show_asymp = bc1.checkbox(T["bode_show_asymp"], value=False, key="bode_show_asymp_cb")
        show_factors = bc2.checkbox(T["bode_show_factors"], value=False, key="bode_show_factors_cb")
        if show_asymp or show_factors:
            asymp_target = bc3.radio(
                "Target" if lang == "en" else "Hedef",
                ["L(s)", "G(s)"],
                horizontal=True,
                label_visibility="collapsed",
                key="bode_asymp_target",
            )
            asymp_tf = res["open_loop"] if asymp_target == "L(s)" else active_plant_tf
            asymp_data = compute_bode_asymptotes(asymp_tf, freq_data["omega_bode"])
        else:
            asymp_target = "L(s)"
            asymp_data = None

        fig_bode = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=("Magnitude (dB)", "Phase (deg)")
        )
        if overlay_uncomp:
            fig_bode.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=freq_data["mag_db_uncomp"],
                    name=f"Mag — {T['uncomp_trace']}",
                    line=dict(width=1.8, dash="dash", color="gray"),
                ),
                row=1,
                col=1,
            )
            fig_bode.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=freq_data["phase_deg_uncomp"],
                    name=f"Phase — {T['uncomp_trace']}",
                    line=dict(width=1.8, dash="dash", color="gray"),
                ),
                row=2,
                col=1,
            )

        fig_bode.add_trace(
            go.Scatter(
                x=freq_data["omega_bode"],
                y=freq_data["mag_db"],
                name=f"Mag — {T['comp_trace']}",
                line=dict(width=2.5, color="cyan"),
            ),
            row=1,
            col=1,
        )
        fig_bode.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)

        fig_bode.add_trace(
            go.Scatter(
                x=freq_data["omega_bode"],
                y=freq_data["phase_deg"],
                name=f"Phase — {T['comp_trace']}",
                line=dict(width=2.5, color="orange"),
            ),
            row=2,
            col=1,
        )
        fig_bode.add_hline(y=-180, line_dash="dash", line_color="red", annotation_text="-180°", row=2, col=1)

        if show_asymp and asymp_data is not None:
            fig_bode.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=asymp_data["asymp_mag_db"],
                    name=f"Asymptote Mag ({asymp_target})" if lang == "en" else f"Asimptot Genlik ({asymp_target})",
                    line=dict(width=2.0, dash="dashdot", color="gold"),
                ),
                row=1,
                col=1,
            )
            fig_bode.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=asymp_data["asymp_phase_deg"],
                    name=f"Asymptote Phase ({asymp_target})" if lang == "en" else f"Asimptot Faz ({asymp_target})",
                    line=dict(width=2.0, dash="dashdot", color="gold"),
                ),
                row=2,
                col=1,
            )
            seen_wc: list[float] = []
            for crn in asymp_data["corners"]:
                wc = float(crn["w_c"])
                if any(abs(wc - prev) / max(wc, 1e-6) < 0.03 for prev in seen_wc):
                    continue
                seen_wc.append(wc)
                fig_bode.add_vline(
                    x=wc,
                    line_width=1.0,
                    line_dash="dot",
                    line_color="rgba(255, 215, 0, 0.55)",
                    annotation_text=f"ωc={wc:.3g}",
                    annotation_position="top",
                    row=1,
                    col=1,
                )
                fig_bode.add_vline(x=wc, line_width=1.0, line_dash="dot", line_color="rgba(255, 215, 0, 0.35)", row=2, col=1)

        fig_bode.update_xaxes(type="log", title_text="Frequency ω (rad/s)", row=2, col=1)
        fig_bode.update_xaxes(type="log", row=1, col=1)
        fig_bode.update_yaxes(title_text="Magnitude (dB)", row=1, col=1)
        fig_bode.update_yaxes(title_text="Phase (deg)", row=2, col=1)
        fig_bode.update_layout(title=f"Bode Plot — GM: {gm_str} | PM: {pm_str}", height=480)
        st.plotly_chart(fig_bode, **_stretch_kw(st.plotly_chart))

        if show_asymp and asymp_data is not None:
            kb_val = asymp_data["k_bode"]
            q_ord = asymp_data["origin_order"]
            kb_db = 20.0 * np.log10(max(abs(kb_val), 1e-12))
            st.markdown(
                (
                    f"**Canonical Bode Form ({asymp_target}):** Bode Gain $K_B = {kb_val:.4g}$ (`{kb_db:+.1f} dB`) | "
                    f"Origin Power $(j\\omega)^{{{q_ord}}}$ (Initial Slope: `{20 * q_ord:+d} dB/dec`)"
                )
                if lang == "en"
                else (
                    f"**Standart Bode Formu ({asymp_target}):** Bode Kazancı $K_B = {kb_val:.4g}$ (`{kb_db:+.1f} dB`) | "
                    f"Orijin Derecesi $(j\\omega)^{{{q_ord}}}$ (Başlangıç Eğimi: `{20 * q_ord:+d} dB/dekad`)"
                )
            )
            if asymp_data["corners"]:
                corner_rows = []
                for crn in asymp_data["corners"]:
                    if lang == "en":
                        corner_rows.append({
                            "Corner Freq ωc (rad/s)": f"{crn['w_c']:.4g}",
                            "Factor Type": crn["kind"],
                            "Term": crn["label"],
                            "Slope Change": crn["slope_delta"],
                        })
                    else:
                        corner_rows.append({
                            "Köşe Frekansı ωc (rad/s)": f"{crn['w_c']:.4g}",
                            "Çarpan Tipi": crn["kind"],
                            "Terim": crn["label"],
                            "Eğim Değişimi": crn["slope_delta"].replace("dec", "dekad"),
                        })
                st.dataframe(pd.DataFrame(corner_rows), hide_index=True, **_stretch_kw(st.dataframe))

        if show_factors and asymp_data is not None and asymp_data["factors"]:
            fig_fac = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.09,
                subplot_titles=(
                    f"Individual Factor Magnitudes — {asymp_target} (dB)" if lang == "en" else f"Çarpan Genlik Eğrileri — {asymp_target} (dB)",
                    f"Individual Factor Phases — {asymp_target} (deg)" if lang == "en" else f"Çarpan Faz Eğrileri — {asymp_target} (derece)",
                ),
            )
            for fac in asymp_data["factors"]:
                fig_fac.add_trace(
                    go.Scatter(x=freq_data["omega_bode"], y=fac["mag_db"], name=fac["label"], line=dict(width=1.8, dash="dot")),
                    row=1,
                    col=1,
                )
                fig_fac.add_trace(
                    go.Scatter(
                        x=freq_data["omega_bode"],
                        y=fac["phase_deg"],
                        name=fac["label"],
                        showlegend=False,
                        line=dict(width=1.8, dash="dot"),
                    ),
                    row=2,
                    col=1,
                )
            fig_fac.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=asymp_data["exact_mag_db"],
                    name=f"Total Exact {asymp_target}",
                    line=dict(width=2.8, color="white"),
                ),
                row=1,
                col=1,
            )
            fig_fac.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=asymp_data["exact_phase_deg"],
                    name=f"Total Exact {asymp_target}",
                    showlegend=False,
                    line=dict(width=2.8, color="white"),
                ),
                row=2,
                col=1,
            )
            fig_fac.update_xaxes(type="log", title_text="Frequency ω (rad/s)", row=2, col=1)
            fig_fac.update_xaxes(type="log", row=1, col=1)
            fig_fac.update_yaxes(title_text="Magnitude (dB)", row=1, col=1)
            fig_fac.update_yaxes(title_text="Phase (deg)", row=2, col=1)
            fig_fac.update_layout(height=440)
            st.plotly_chart(fig_fac, **_stretch_kw(st.plotly_chart))

        wcp_txt = "N/A" if np.isnan(freq_data["wcp"]) else f"{freq_data['wcp']:.2f} rad/s"
        wcg_txt = "N/A" if np.isnan(freq_data["wcg"]) else f"{freq_data['wcg']:.2f} rad/s"
        pm_v = freq_data["pm_deg"]
        gm_v = freq_data["gm_db"]
        if not res["is_stable"]:
            bode_diag_en = "Negative or insufficient margins — closed-loop is **unstable/marginal**. Lower gain $K$ or add a **Lead** compensator near $\\omega_{gc}$ to lift phase above $-180^\\circ$."
            bode_diag_tr = "Yetersiz/negatif paylar — kapalı çevrim **kararsız/sınırda**. Kazancı ($K$) azaltın veya $\\omega_{gc}$ civarında fazı yükseltmek için **Lead** kompanzatör ekleyin."
        elif np.isfinite(pm_v) and pm_v < 40.0:
            bode_diag_en = f"Low Phase Margin (**`{pm_v:.1f}°` < 45°**) — expect noticeable ringing/overshoot in step response. Add **Lead** phase boost or reduce $K$ to push `PM` into `45°–65°`."
            bode_diag_tr = f"Düşük Faz Payı (**`{pm_v:.1f}°` < 45°**) — basamak yanıtında yüksek aşım ve salınım görülür. `PM`'yi `45°–65°` bandına çekmek için **Lead** ekleyin veya $K$'yi düşürün."
        elif np.isfinite(pm_v) and pm_v <= 70.0:
            bode_diag_en = f"**Healthy stability margins** (`PM = {pm_str}`, `GM = {gm_str}`) — robust against model uncertainty and time delays with well-damped transient response."
            bode_diag_tr = f"**İdeal kararlılık payları** (`PM = {pm_str}`, `GM = {gm_str}`) — model belirsizliklerine ve gecikmelere karşı dayanıklı, iyi sönümlü tepki."
        else:
            bode_diag_en = f"**High Phase Margin** (`PM = {pm_str}`, `GM = {gm_str}`) — very stable and conservative (minimal overshoot). You can safely raise $K$ if you want higher bandwidth (`BW = {bw_str}`) and faster response."
            bode_diag_tr = f"**Yüksek Faz Payı** (`PM = {pm_str}`, `GM = {gm_str}`) — çok kararlı ve güvenli (düşük aşım). Daha hızlı tepki ve geniş bant (`BG = {bw_str}`) isterseniz $K$'yi artırabilirsiniz."

        ctrl_guide_freq = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="frequency", lang=lang)
        with st.container(border=True):
            if lang == "en":
                st.markdown("### Engineering Interpretation & Student Guide (Bode Frequency Analysis)")
                st.markdown(
                    f"- **Live Diagnosis:** {bode_diag_en}\n"
                    f"- {ctrl_guide_freq}\n"
                    rf"- **Phase Margin ($\text{{PM}} = {pm_str}$ at $\omega_{{gc}} = {wcp_txt}$):** Extra phase lag tolerated before hitting $-180^\circ$ at `0 dB` (target **`45°–65°`**; max tolerable pure delay $\approx \text{{PM}}_{{\text{{rad}}}}/\omega_{{gc}}$)." + "\n"
                    rf"- **Gain Margin ($\text{{GM}} = {gm_str}$ at $\omega_{{pc}} = {wcg_txt}$):** Extra gain headroom before reaching `0 dB` at $-180^\circ$ (target **`> 6 dB`**; $\infty\text{{ dB}}$ means phase never crosses $-180^\circ$)." + "\n"
                    r"- **Asymptotes & Factors:** Toggle the checkboxes above to see corner frequencies $\omega_c$, straight-line slopes ($\pm 20\text{ dB/dec}$ real, $\pm 40\text{ dB/dec}$ 2nd-order), and how individual factors sum in dB."
                )
            else:
                st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Bode Frekans Analizi)")
                st.markdown(
                    f"- **Canlı Teşhis:** {bode_diag_tr}\n"
                    f"- {ctrl_guide_freq}\n"
                    rf"- **Faz Payı ($\text{{PM}} = {pm_str}$, $\omega_{{gc}} = {wcp_txt}$):** `0 dB` kazanç geçişinde $-180^\circ$'ye ulaşmadan önceki faz rezervidir (hedef **`45°–65°`**)." + "\n"
                    rf"- **Kazanç Payı ($\text{{GM}} = {gm_str}$, $\omega_{{pc}} = {wcg_txt}$):** $-180^\circ$ faz noktasında kazancın kaç dB artırılabileceğini gösterir (hedef **`> 6 dB`**; $\infty\text{{ dB}}$ fazın $-180^\circ$'yi kesmediği anlamına gelir)." + "\n"
                    r"- **Asimptotlar ve Çarpanlar:** Elle Bode çizimi için yukarıdaki kutucukları açarak köşe frekanslarını ($\omega_c$) ve her çarpanın dB toplamını görebilirsiniz."
                )

    else:
        # Closed-Loop Frequency Response |T(jw)| — Mr, wr, BW
        mr_rel = freq_data.get("mr_rel", np.nan)
        mr_rel_db = freq_data.get("mr_rel_db", np.nan)
        mr_abs = freq_data.get("mr_abs", np.nan)
        mr_db = freq_data.get("mr_db", np.nan)
        wr_val = freq_data.get("wr_rad_s", np.nan)
        cl_dc_db = freq_data.get("cl_dc_db", np.nan)
        has_res = bool(freq_data.get("has_resonance", False))

        if not res["is_stable"]:
            mr_txt = "Unstable" if lang == "en" else "Kararsız"
            wr_txt = "N/A"
            qual_txt = "Unstable CL" if lang == "en" else "Kararsız KÇ"
        else:
            if np.isfinite(mr_rel):
                mr_txt = f"{mr_rel:.2f} ({mr_rel_db:+.1f} dB)"
                if not has_res:
                    qual_txt = "No Peak (ζ ≥ 0.707)" if lang == "en" else "Rezonans Yok (ζ ≥ 0.707)"
                elif 1.1 <= mr_rel <= 1.5:
                    qual_txt = "Ideal (1.1 – 1.5)" if lang == "en" else "İdeal (1.1 – 1.5)"
                elif mr_rel < 1.1:
                    qual_txt = "Well Damped (< 1.1)" if lang == "en" else "İyi Sönümlü (< 1.1)"
                else:
                    qual_txt = "High Resonance (> 1.5)" if lang == "en" else "Yüksek Rezonans (> 1.5)"
            elif np.isfinite(mr_abs):
                mr_txt = f"{mr_abs:.2f} ({mr_db:+.1f} dB)"
                qual_txt = "Bandpass Peak" if lang == "en" else "Bant Geçiren Tepe"
            else:
                mr_txt = "N/A"
                qual_txt = "N/A"
            wr_txt = (
                "N/A"
                if np.isnan(wr_val)
                else ("0 rad/s (None)" if (not has_res and wr_val == 0.0) else f"{wr_val:.2f} rad/s")
            )

        cm1, cm2, cm3, cm4 = st.columns(4)
        if res["is_stable"] and np.isfinite(mr_rel):
            cm1.metric("Resonant Peak (Mr / DC)" if lang == "en" else "Rezonans Tepesi (Mr / DC)", f"{mr_rel:.2f}", f"{mr_rel_db:+.1f} dB", delta_color="off")
        elif res["is_stable"] and np.isfinite(mr_abs):
            cm1.metric("Resonant Peak (Mr)" if lang == "en" else "Rezonans Tepesi (Mr)", f"{mr_abs:.2f}", f"{mr_db:+.1f} dB", delta_color="off")
        else:
            cm1.metric("Resonant Peak (Mr / DC)" if lang == "en" else "Rezonans Tepesi (Mr / DC)", mr_txt)
        cm2.metric("Resonant Freq (ωr)" if lang == "en" else "Rezonans Frekansı (ωr)", wr_txt)
        cm3.metric(T["metrics"]["bw"], bw_str)
        cm4.metric("Resonance Assessment" if lang == "en" else "Sönüm Değerlendirmesi", qual_txt)

        overlay_2nd = st.checkbox(T["bode_overlay_2nd"], value=False, key="cl_overlay_2nd_cb")

        fig_cl = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=(
                "Closed-Loop Magnitude |T(jω)| (dB)" if lang == "en" else "Kapalı Çevrim Genlik |T(jω)| (dB)",
                "Closed-Loop Phase ∠T(jω) (deg)" if lang == "en" else "Kapalı Çevrim Faz ∠T(jω) (derece)",
            ),
        )
        if overlay_uncomp and not np.all(np.isnan(freq_data["cl_mag_db_uncomp"])):
            fig_cl.add_trace(
                go.Scatter(
                    x=freq_data["omega_bode"],
                    y=freq_data["cl_mag_db_uncomp"],
                    name=f"|T_uncomp(jω)| — {T['uncomp_trace']}",
                    line=dict(width=1.8, dash="dash", color="gray"),
                ),
                row=1,
                col=1,
            )

        fig_cl.add_trace(
            go.Scatter(
                x=freq_data["omega_bode"],
                y=freq_data["cl_mag_db"],
                name=f"|T(jω)| — {T['comp_trace']}",
                line=dict(width=2.8, color="cyan"),
            ),
            row=1,
            col=1,
        )
        fig_cl.add_trace(
            go.Scatter(
                x=freq_data["omega_bode"],
                y=freq_data["cl_phase_deg"],
                name="∠T(jω)",
                line=dict(width=2.4, color="orange"),
            ),
            row=2,
            col=1,
        )

        if overlay_2nd and res["is_stable"]:
            dom_wn = float(rl_data["dominant_metrics"]["wn"])
            wn_ref = dom_wn if dom_wn > 1e-3 else (float(bw_val) if np.isfinite(bw_val) else 4.0)
            dc_offset_db = float(cl_dc_db) if np.isfinite(cl_dc_db) else 0.0
            u_ref = freq_data["omega_bode"] / wn_ref
            for z_ref, col_ref in [(0.2, "#ff6b6b"), (0.4, "#feca57"), (0.707, "#1dd1a1"), (1.0, "#a29bfe")]:
                m_2nd = 1.0 / np.sqrt((1.0 - u_ref**2) ** 2 + (2.0 * z_ref * u_ref) ** 2)
                m_2nd_db = 20.0 * np.log10(np.maximum(m_2nd, 1e-12)) + dc_offset_db
                fig_cl.add_trace(
                    go.Scatter(
                        x=freq_data["omega_bode"],
                        y=m_2nd_db,
                        name=f"2nd-Order Ref (ζ={z_ref})",
                        line=dict(width=1.3, dash="dot", color=col_ref),
                    ),
                    row=1,
                    col=1,
                )

        if res["is_stable"] and np.isfinite(cl_dc_db):
            thresh_db = cl_dc_db - 3.0103
            fig_cl.add_hline(
                y=thresh_db,
                line_dash="dash",
                line_color="lime",
                annotation_text="-3 dB (BW)",
                row=1,
                col=1,
            )
            if np.isfinite(bw_val):
                fig_cl.add_trace(
                    go.Scatter(
                        x=[bw_val],
                        y=[thresh_db],
                        mode="markers",
                        name=f"BW = {bw_val:.2f} rad/s",
                        marker=dict(symbol="star", size=13, color="lime", line=dict(width=1, color="white")),
                    ),
                    row=1,
                    col=1,
                )
        if res["is_stable"] and has_res and np.isfinite(wr_val) and np.isfinite(mr_db):
            fig_cl.add_trace(
                go.Scatter(
                    x=[wr_val],
                    y=[mr_db],
                    mode="markers",
                    name=f"Peak Mr = {mr_rel:.2f} at ωr = {wr_val:.2f} rad/s" if np.isfinite(mr_rel) else f"Peak at ωr = {wr_val:.2f}",
                    marker=dict(symbol="diamond", size=12, color="magenta", line=dict(width=1.5, color="white")),
                ),
                row=1,
                col=1,
            )

        fig_cl.update_xaxes(type="log", title_text="Frequency ω (rad/s)", row=2, col=1)
        fig_cl.update_xaxes(type="log", row=1, col=1)
        fig_cl.update_yaxes(title_text="Magnitude (dB)", row=1, col=1)
        fig_cl.update_yaxes(title_text="Phase (deg)", row=2, col=1)
        fig_cl.update_layout(
            title=f"Closed-Loop |T(jω)| — Mr: {mr_txt} | BW: {bw_str}",
            height=480,
        )
        st.plotly_chart(fig_cl, **_stretch_kw(st.plotly_chart))

        if not res["is_stable"]:
            cl_diag_en = "Closed-loop system is unstable — frequency peak $M_r$ and bandwidth are meaningful only after stabilizing the loop."
            cl_diag_tr = "Kapalı çevrim kararsız — rezonans tepesi $M_r$ ve bant genişliği yalnızca sistem kararlı hale getirildiğinde anlamlıdır."
        elif has_res and np.isfinite(mr_rel) and mr_rel > 1.5:
            cl_diag_en = f"**Excessive resonance** ($M_r = {mr_rel:.2f} > 1.5$ at $\\omega_r = {wr_txt}$), matching high time-domain overshoot (`%OS = {specs['os_pct']:.1f}%`). Add **Lead / PD** damping or lower $K$ to bring $M_r$ into `1.1–1.5`."
            cl_diag_tr = f"**Yüksek rezonans** ($M_r = {mr_rel:.2f} > 1.5$, $\\omega_r = {wr_txt}$) — zaman domeninde yüksek aşıma (`%OS = {specs['os_pct']:.1f}%`) karşılık gelir. $M_r$'yi `1.1–1.5` bandına çekmek için **Lead / PD** ekleyin veya $K$'yi düşürün."
        elif has_res and np.isfinite(mr_rel) and 1.1 <= mr_rel <= 1.5:
            cl_diag_en = f"**Ideal closed-loop resonance** ($M_r = {mr_rel:.2f}$ at $\\omega_r = {wr_txt}$, `BW = {bw_str}`) — classic well-damped speed/overshoot balance."
            cl_diag_tr = f"**İdeal kapalı çevrim rezonansı** ($M_r = {mr_rel:.2f}$, $\\omega_r = {wr_txt}$, `BG = {bw_str}`) — hız ve aşım arasında mükemmel denge."
        else:
            cl_diag_en = f"**No resonant peak** (`Mr = {mr_txt}`, `BW = {bw_str}`) — system is well-damped ($\\zeta \\ge 0.707$). Increase $K$ or add **Lead** if faster tracking (wider `BW`) is needed."
            cl_diag_tr = f"**Rezonans tepesi yok** (`Mr = {mr_txt}`, `BG = {bw_str}`) — sistem iyi sönümlü ($\\zeta \\ge 0.707$). Daha hızlı tepki (geniş `BG`) için $K$'yi artırabilir veya **Lead** ekleyebilirsiniz."

        ctrl_guide_cl = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="frequency", lang=lang)
        with st.container(border=True):
            if lang == "en":
                st.markdown("### Engineering Interpretation & Student Guide (Closed-Loop Resonance & Bandwidth)")
                st.markdown(
                    f"- **Live Diagnosis:** {cl_diag_en}\n"
                    f"- {ctrl_guide_cl}\n"
                    r"- **Formulas (2nd-Order Benchmark):** For $\zeta \le 0.707$, $M_r = \frac{1}{2\zeta\sqrt{1-\zeta^2}}$ at $\omega_r = \omega_n\sqrt{1-2\zeta^2}$; target **$1.1 \le M_r \le 1.5$** (`+0.8 dB` to `+3.5 dB`)." + "\n"
                    rf"- **Bandwidth ($\text{{BW}} = {bw_str}$):** Frequency where $|T(j\omega)|$ falls `-3 dB` below DC (`0.707 × DC`). Higher `BW` shortens rise time $t_r$, while lower `BW` rejects high-frequency sensor noise."
                )
            else:
                st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Kapalı Çevrim Rezonans ve Bant Genişliği)")
                st.markdown(
                    f"- **Canlı Teşhis:** {cl_diag_tr}\n"
                    f"- {ctrl_guide_cl}\n"
                    r"- **Formüller (2. Derece Referansı):** $\zeta \le 0.707$ için $M_r = \frac{1}{2\zeta\sqrt{1-\zeta^2}}$ ve $\omega_r = \omega_n\sqrt{1-2\zeta^2}$; ideal hedef **$1.1 \le M_r \le 1.5$** (`+0.8 dB` – `+3.5 dB`)." + "\n"
                    rf"- **Bant Genişliği ($\text{{BG}} = {bw_str}$):** $|T(j\omega)|$ eğrisinin DC kazancın `-3 dB` (`0.707 × DC`) altına düştüğü frekanstır. Yüksek `BG` hızlı yükselme ($t_r$), düşük `BG` ise daha iyi gürültü bastırma sağlar."
                )

with tab_nyq:
    fig_nyq = go.Figure()
    fig_nyq.add_trace(
        go.Scatter(x=freq_data["nyq_real"], y=freq_data["nyq_imag"], mode="lines", name="L(jω) (ω > 0)", line=dict(width=2.5, color="cyan"))
    )
    fig_nyq.add_trace(
        go.Scatter(x=freq_data["nyq_real"], y=-freq_data["nyq_imag"], mode="lines", name="L(-jω) (ω < 0)", line=dict(width=1.5, dash="dot", color="cyan"))
    )
    fig_nyq.add_trace(
        go.Scatter(
            x=[-1.0],
            y=[0.0],
            mode="markers+text",
            name="Critical Point (-1, 0)",
            text=["(-1, 0)"],
            textposition="bottom left",
            marker=dict(symbol="x", size=14, color="red"),
        )
    )

    r_clip = np.clip(freq_data["nyq_real"], -10.0, 10.0)
    i_clip = np.clip(freq_data["nyq_imag"], -10.0, 10.0)
    bound = max(2.5, float(np.max(np.abs(r_clip))) * 1.2, float(np.max(np.abs(i_clip))) * 1.2)

    fig_nyq.update_layout(
        title="Nyquist Diagram in Complex L(jω)-Plane",
        xaxis_title="Real Axis Re{L(jω)}",
        yaxis_title="Imaginary Axis Im{L(jω)}",
        xaxis=dict(range=[-bound, bound]),
        yaxis=dict(range=[-bound, bound]),
        height=440,
    )
    st.plotly_chart(fig_nyq, **_stretch_kw(st.plotly_chart))

    if freq_data.get("passes_critical", False):
        st.warning(T["nyq_critical_warn"])

    p_nyq, n_nyq, z_nyq = freq_data["p_rhp"], freq_data["n_cw"], freq_data["z_rhp"]
    if freq_data.get("passes_critical", False):
        nyq_diag_en = "Curve passes directly through `(-1, 0)` — closed-loop poles sit on the $j\\omega$-axis (**Marginally Stable / Undamped**). Shift gain $K$ or add phase lead to move away from `(-1, 0)`."
        nyq_diag_tr = "Eğri doğrudan `(-1, 0)` noktasından geçiyor — kapalı çevrim kutupları $j\\omega$ ekseninde (**Sınırda Kararlı**). `(-1, 0)` noktasından uzaklaşmak için $K$'yi değiştirin veya faz avansı ekleyin."
    elif z_nyq == 0 and res["is_stable"]:
        nyq_diag_en = f"**STABLE ($Z = {n_nyq} + {p_nyq} = 0$):** Open-loop has $P = {p_nyq}$ RHP pole(s) and Nyquist makes $N = {n_nyq}$ net encirclement(s), keeping all closed-loop poles strictly in the LHP. The farther `L(jω)` stays from `(-1, 0)`, the larger the stability margins (`GM = {gm_str}`, `PM = {pm_str}`)."
        nyq_diag_tr = f"**KARARLI ($Z = {n_nyq} + {p_nyq} = 0$):** Açık çevrimde $P = {p_nyq}$ RHP kutup var ve Nyquist eğrisi $N = {n_nyq}$ çevreleme yapıyor; tüm kapalı çevrim kutupları LHP'de. Eğri `(-1, 0)` noktasından ne kadar uzaksa kararlılık payları o kadar yüksektir (`GM = {gm_str}`, `PM = {pm_str}`)."
    else:
        nyq_diag_en = f"**UNSTABLE ($Z = {z_nyq}$ RHP pole(s)):** Since $N = {n_nyq}$ and $P = {p_nyq}$ do not satisfy $N = -P$, {z_nyq} pole(s) lie in the RHP. Adjust Gain $K$ (into `{crit_summary}`) or add a **Lead / PD** compensator."
        nyq_diag_tr = f"**KARARSIZ ($Z = {z_nyq}$ adet RHP kutup):** $N = {n_nyq}$ ve $P = {p_nyq}$ değerleri $N = -P$ şartını sağlamıyor. Kazancı (`{crit_summary}` aralığına) ayarlayın veya **Lead / PD** kompanzatör ekleyin."

    ctrl_guide_nyq = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="frequency", lang=lang)
    with st.container(border=True):
        if lang == "en":
            st.markdown(r"### Engineering Interpretation & Student Guide (Nyquist Criterion: $Z = N + P$)")
            st.markdown(
                f"- **Live Verdict:** {nyq_diag_en}\n"
                f"- {ctrl_guide_nyq}\n"
                rf"- **Meaning of Each Term:** **$P = {p_nyq}$** = open-loop poles in RHP, **$N = {n_nyq}$** = net clockwise encirclements of `(-1, 0)` (negative = counter-clockwise), **$Z = {z_nyq}$** = resulting closed-loop RHP poles." + "\n"
                r"- **Stability Rule:** Closed-loop stability requires **$Z = 0$** (equivalently $N = -P$, i.e., $P$ counter-clockwise encirclements) and no passing through `(-1, 0)`."
            )
        else:
            st.markdown(r"### Mühendislik Yorumu ve Öğrenci Rehberi (Nyquist Kriteri: $Z = N + P$)")
            st.markdown(
                f"- **Canlı Karar:** {nyq_diag_tr}\n"
                f"- {ctrl_guide_nyq}\n"
                rf"- **Terimlerin Anlamı:** **$P = {p_nyq}$** = açık çevrim RHP kutup sayısı, **$N = {n_nyq}$** = `(-1, 0)` noktasının saat yönünde çevrelenme sayısı (negatif = saat yönü tersi), **$Z = {z_nyq}$** = kapalı çevrim RHP kutup sayısı." + "\n"
                r"- **Kararlılık Şartı:** Kapalı çevrim kararlılık için **$Z = 0$** ($N = -P$) olmalı ve eğri `(-1, 0)` noktasından geçmemelidir."
            )

with tab_nichols:
    show_m_contours = st.checkbox(T["nichols_show_m"], value=True, key="nichols_show_m_cb")

    # Align phase axis cleanly near the [-360°, 0°] principal branch where (-180°, 0 dB) sits
    ph_ol = np.asarray(freq_data["phase_deg"], dtype=float)
    mg_ol = np.asarray(freq_data["mag_db"], dtype=float)
    w_ol = np.asarray(freq_data["omega_bode"], dtype=float)

    # Shift contours if unwrapped curve crosses 0 dB in a lower 360° band
    near_zero_idx = int(np.argmin(np.abs(mg_ol)))
    ref_ph = float(ph_ol[near_zero_idx]) if len(ph_ol) > 0 else -180.0
    band_shift = float(np.floor((ref_ph + 360.0) / 360.0) * 360.0)
    if -360.0 <= ref_ph <= 0.0:
        band_shift = 0.0
    crit_phase = -180.0 + band_shift

    fig_nich = go.Figure()

    if show_m_contours:
        contours = compute_nichols_contours(
            m_db_levels=(-6.0, -3.0, 0.0, 1.0, 2.0, 3.0, 6.0),
            phase_shift_deg=band_shift,
        )
        for ctr in contours:
            is_key = ctr["m_db"] in (-3.0, 0.0, 3.0)
            col_c = (
                "rgba(46, 204, 113, 0.55)" if ctr["m_db"] == -3.0
                else ("rgba(255, 107, 107, 0.55)" if ctr["m_db"] == 3.0
                      else "rgba(180, 190, 210, 0.32)")
            )
            fig_nich.add_trace(
                go.Scatter(
                    x=ctr["phase_deg"],
                    y=ctr["mag_db"],
                    mode="lines",
                    name=f"M = {ctr['label']}",
                    line=dict(width=1.4 if is_key else 1.0, dash="dot", color=col_c),
                    hoverinfo="name",
                )
            )

    if overlay_uncomp:
        fig_nich.add_trace(
            go.Scatter(
                x=freq_data["phase_deg_uncomp"],
                y=freq_data["mag_db_uncomp"],
                mode="lines",
                name=f"G(jω) — {T['uncomp_trace']}",
                line=dict(width=1.8, dash="dash", color="gray"),
                customdata=w_ol,
                hovertemplate="ω=%{customdata:.3g} rad/s<br>Phase=%{x:.1f}°<br>Mag=%{y:.1f} dB<extra></extra>",
            )
        )

    fig_nich.add_trace(
        go.Scatter(
            x=ph_ol,
            y=mg_ol,
            mode="lines",
            name=f"L(jω) — {T['comp_trace']}",
            line=dict(width=2.8, color="cyan"),
            customdata=w_ol,
            hovertemplate="ω=%{customdata:.3g} rad/s<br>Phase=%{x:.1f}°<br>Mag=%{y:.1f} dB<extra></extra>",
        )
    )

    # Visual GM & PM callout segments anchored at critical point
    if np.isfinite(freq_data["gm_db"]) and not np.isinf(freq_data["gm_db"]):
        fig_nich.add_trace(
            go.Scatter(
                x=[crit_phase, crit_phase],
                y=[0.0, -freq_data["gm_db"]],
                mode="lines",
                name=f"GM = {freq_data['gm_db']:.1f} dB",
                line=dict(width=3.0, color="lime"),
            )
        )
    if np.isfinite(freq_data["pm_deg"]):
        fig_nich.add_trace(
            go.Scatter(
                x=[crit_phase, crit_phase + freq_data["pm_deg"]],
                y=[0.0, 0.0],
                mode="lines",
                name=f"PM = {freq_data['pm_deg']:.1f}°",
                line=dict(width=3.0, color="gold"),
            )
        )

    fig_nich.add_trace(
        go.Scatter(
            x=[crit_phase],
            y=[0.0],
            mode="markers+text",
            name="Critical Point (-180°, 0 dB)",
            text=[f"({crit_phase:g}°, 0 dB)"],
            textposition="top right",
            marker=dict(symbol="x", size=14, color="red", line=dict(width=2)),
        )
    )
    fig_nich.add_hline(y=0, line_width=1, line_dash="dash", line_color="rgba(255,255,255,0.25)")
    fig_nich.add_vline(x=crit_phase, line_width=1, line_dash="dash", line_color="rgba(255,80,80,0.35)")

    fig_nich.update_layout(
        title=f"Nichols Chart (Magnitude–Phase) — GM: {gm_str} | PM: {pm_str}",
        xaxis_title="Open-Loop Phase ∠L(jω) (deg)" if lang == "en" else "Açık Çevrim Faz ∠L(jω) (derece)",
        yaxis_title="Open-Loop Magnitude |L(jω)| (dB)" if lang == "en" else "Açık Çevrim Genlik |L(jω)| (dB)",
        xaxis=dict(range=[crit_phase - 180.0, crit_phase + 180.0], dtick=45),
        yaxis=dict(range=[-40.0, 40.0]),
        height=490,
    )
    st.plotly_chart(fig_nich, **_stretch_kw(st.plotly_chart))

    mr_n_val = freq_data.get("mr_rel", np.nan)
    mr_n_db = freq_data.get("mr_rel_db", np.nan)
    mr_n_str = f"{mr_n_val:.2f} ({mr_n_db:+.1f} dB)" if (res["is_stable"] and np.isfinite(mr_n_val)) else "N/A"
    if not res["is_stable"]:
        nich_diag_en = "Curve encloses or crosses `(-180°, 0 dB)` (**Unstable / Marginal**). Shift curve downward (reduce $K$) or rightward (add **Lead** phase boost)."
        nich_diag_tr = "Eğri `(-180°, 0 dB)` noktasını çevreliyor veya kesiyor (**Kararsız / Sınırda**). Eğriyi aşağı indirmek için $K$'yi azaltın veya sağa kaydırmak için **Lead** ekleyin."
    elif np.isfinite(mr_n_val) and mr_n_val > 1.5:
        nich_diag_en = f"Curve passes close to `(-180°, 0 dB)`, touching high-M contour (**`Mr = {mr_n_str}`**). Lower $K$ slightly or add **Lead** to clear the `+3 dB` oval."
        nich_diag_tr = f"Eğri `(-180°, 0 dB)` noktasına yakın geçerek yüksek-$M$ konturuna temas ediyor (**`Mr = {mr_n_str}`**). `+3 dB` elipsinden uzaklaşmak için $K$'yi azaltın veya **Lead** ekleyin."
    else:
        nich_diag_en = f"**Well-margined trajectory** (`GM = {gm_str}`, `PM = {pm_str}`, `Mr = {mr_n_str}`) — safely clear of the critical point `(-180°, 0 dB)`."
        nich_diag_tr = f"**Sağlam kararlılık yörüngesi** (`GM = {gm_str}`, `PM = {pm_str}`, `Mr = {mr_n_str}`) — kritik `(-180°, 0 dB)` noktasından güvenli mesafede."

    ctrl_guide_nich = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="frequency", lang=lang)
    with st.container(border=True):
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Nichols Magnitude–Phase Chart)")
            st.markdown(
                f"- **Live Diagnosis:** {nich_diag_en}\n"
                f"- {ctrl_guide_nich}\n"
                rf"- **Open-Loop Margins:** Read **Gain Margin (`{gm_str}`)** vertically at `-180°` (green segment) and **Phase Margin (`{pm_str}`)** horizontally at `0 dB` (gold segment) relative to `(-180°, 0 dB)`." + "\n"
                rf"- **Closed-Loop Reading ($M_r$ & `BW`):** The highest Constant-$M$ oval touched tangentially gives **Resonant Peak ($M_r = \text{{{mr_n_str}}}$)**; crossing the **green `-3 dB` contour** gives **Bandwidth (`{bw_str}`)**." + "\n"
                r"- **Effect of Gain $K$:** Changing Loop Gain $K$ simply shifts `L(jω)` vertically up/down without changing its shape!"
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Nichols / Genlik-Faz Eğrisi)")
            st.markdown(
                f"- **Canlı Teşhis:** {nich_diag_tr}\n"
                f"- {ctrl_guide_nich}\n"
                rf"- **Açık Çevrim Payları:** `(-180°, 0 dB)` noktasına göre **Kazanç Payı (`{gm_str}`)** dikeyde (yeşil), **Faz Payı (`{pm_str}`)** ise `0 dB`'de yatayda (altın) doğrudan okunur." + "\n"
                rf"- **Kapalı Çevrim Okuması ($M_r$ ve `BG`):** Eğrinin teğet olduğu en büyük Sabit-$M$ elipsi **Rezonans Tepesini ($M_r = \text{{{mr_n_str}}}$)**, **yeşil `-3 dB` konturu** kesimi ise **Bant Genişliğini (`{bw_str}`)** verir." + "\n"
                r"- **Kazanç $K$ Etkisi:** $K$ değerini değiştirmek eğrinin şeklini bozmadan yalnızca dikey olarak yukarı/aşağı kaydırır!"
            )

with tab_routh:
    routh = res["routh_data"]
    st.subheader(T["routh_title"])
    st.markdown(f"**{T['routh_poly_label']}**")
    st.latex(poly_to_latex(routh["poly_coeffs"]))

    if routh["notes"]:
        for note in routh["notes"]:
            st.info(note)

    cols_count = len(routh["array"][0])
    col_headers = [f"Col {c + 1}" for c in range(cols_count)]
    df_routh = pd.DataFrame(routh["array"], index=routh["row_labels"], columns=col_headers)
    df_routh = df_routh.map(lambda v: f"{v:.4g}")
    st.table(df_routh)

    st.markdown(f"**{T['routh_sign_changes'].format(changes=routh['sign_changes'], rhp=routh['sign_changes'])}**")
    if routh["is_stable"]:
        st.success(T["routh_stable_msg"])
    elif routh.get("has_repeated_jw", False) and routh["sign_changes"] == 0:
        st.error(T["routh_rep_jw_msg"])
    elif routh.get("is_marginal", False):
        marg_routh = (
            "Marginal Stability: 0 RHP roots, but roots lie on the jω-axis (zero row / trailing zero)."
            if lang == "en"
            else "Sınırda Kararlılık: Sağ yarı düzlemde kök yok, ancak jω ekseni üzerinde kök bulunuyor."
        )
        st.warning(marg_routh)
    else:
        st.error(T["routh_unstable_msg"].format(changes=routh["sign_changes"]))

    deg_routh = max(0, len(routh["poly_coeffs"]) - 1)
    first_col_str = ", ".join(f"{row[0]:.3g}" for row in routh["array"])
    ctrl_guide_stab = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="stability", lang=lang)
    with st.container(border=True):
        st.markdown(f"### {T['routh_guide_title']}")
        if lang == "en":
            st.markdown(
                f"- **Live Table Summary:** Degree-$n = {deg_routh}$ characteristic polynomial with first-column values `[{first_col_str}]` → **`{routh['sign_changes']}` sign change(s)**.\n"
                f"- {ctrl_guide_stab}\n"
                f"- **Practical Tip:** Whenever sign changes `> 0`, check the **Root Locus** tab's Critical Gain Range (`{crit_summary}`) to immediately see which gain $K$ restores all-positive first-column entries.\n\n"
                + T["routh_guide_body"]
            )
        else:
            st.markdown(
                f"- **Canlı Tablo Özeti:** $n = {deg_routh}$. dereceden karakteristik polinomun ilk sütun değerleri `[{first_col_str}]` → **`{routh['sign_changes']}` işaret değişimi**.\n"
                f"- {ctrl_guide_stab}\n"
                f"- **Pratik İpucu:** İşaret değişimi `> 0` ise **Kök Yer Eğrisi** sekmesindeki Kritik Kazanç Aralığına (`{crit_summary}`) bakarak tüm ilk sütunu pozitif yapacak $K$ değerini hemen görebilirsiniz.\n\n"
                + T["routh_guide_body"]
            )

with tab_step:
    fig_step = go.Figure()
    if overlay_uncomp:
        fig_step.add_trace(
            go.Scatter(
                x=res["t"],
                y=res["y_step_uncomp"],
                name=T["uncomp_trace"],
                line=dict(width=2, dash="dash", color="gray"),
            )
        )
    fig_step.add_trace(
        go.Scatter(x=res["t"], y=res["y_step"], name=T["comp_trace"], line=dict(width=3, color="cyan"))
    )
    if res.get("y_step_dist") is not None:
        dist_lbl = (
            f"With Disturbance b(t) = {dist_amp:g} at t={dist_time:g}s"
            if lang == "en"
            else f"Bozucu Girişli b(t) = {dist_amp:g} (t={dist_time:g}s)"
        )
        fig_step.add_trace(
            go.Scatter(
                x=res["t"],
                y=res["y_step_dist"],
                name=dist_lbl,
                line=dict(width=2.5, dash="dashdot", color="gold"),
            )
        )
    if res["is_saturated"]:
        sat_lbl = (
            ("Saturated (Conditional Anti-Windup)" if anti_windup else "Saturated (No Anti-Windup)")
            if lang == "en"
            else ("Doyumlu (Koşullu Anti-Windup)" if anti_windup else "Doyumlu (Anti-Windup Yok)")
        )
        fig_step.add_trace(
            go.Scatter(
                x=res["t"],
                y=res["y_step_sat"],
                name=sat_lbl,
                line=dict(width=3, dash="dot", color="magenta"),
            )
        )
    fig_step.add_trace(
        go.Scatter(
            x=res["t"],
            y=res["r_vec"],
            name="Setpoint r(t)",
            line=dict(width=1.8, dash="dash", color="green"),
        )
    )
    fig_step.update_layout(
        title="Closed-Loop Step Response", xaxis_title="Time (s)", yaxis_title=plant_data["output_unit"], height=410
    )
    st.plotly_chart(fig_step, **_stretch_kw(st.plotly_chart))

    with st.container(border=True):
        perf_mode_en = "Saturated Nonlinear" if res["is_saturated"] else "Linear"
        perf_mode_tr = "Doyumlu (Doğrusal Olmayan)" if res["is_saturated"] else "Doğrusal"
        final_y = float(res["y_step_sat"][-1]) if res["is_saturated"] else float(res["y_step"][-1])
        target_end = float(res["r_vec"][-1])
        ess_display = "N/A" if np.isnan(res["ess_step_pct"]) else f"{res['ess_step_pct']:.1f}%"
        os_str = "N/A" if np.isnan(specs["os_pct"]) else f"{specs['os_pct']:.1f}%"
        td_str = "N/A" if np.isnan(specs.get("td", np.nan)) else f"{specs['td']:.2f} s"
        tr_str = "N/A" if np.isnan(specs["tr"]) else f"{specs['tr']:.2f} s"
        ts_active_val = specs["ts"] if ts_mode == "2%" else specs.get("ts_5", np.nan)
        ts_str = (
            f"> {float(res['t'][-1]):.0f} s (still ringing)"
            if (res["is_stable"] and np.isnan(ts_active_val) and np.isfinite(specs["os_pct"]))
            else ("N/A" if np.isnan(ts_active_val) else f"{ts_active_val:.2f} s")
        )
        tp_str = "N/A" if np.isnan(specs["tp"]) else f"{specs['tp']:.2f} s"
        ctrl_guide_time = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="time", lang=lang)

        # Smart actionable advice based on current step behavior
        tips_en, tips_tr = [], []
        if not res["is_stable"]:
            tips_en.append("System is **not strictly stable** — lower $K$ into the stable gain range or switch to **PD / Lead / PID**.")
            tips_tr.append("Sistem **kesin kararlı değil** — $K$'yi kararlı aralığa düşürün veya **PD / Lead / PID** seçin.")
        else:
            if np.isfinite(res["ess_step_pct"]) and abs(res["ess_step_pct"]) > 2.0:
                tips_en.append(f"Steady-state error is **`{res['ess_step_pct']:.1f}%`** (Type 0) — switch to **PI / PID** for `0%` error, or add a **Lag** compensator / raise $K$.")
                tips_tr.append(f"Kalıcı hal hatası **`{res['ess_step_pct']:.1f}%`** (Tip 0) — hatayı sıfırlamak için **PI / PID** seçin ya da **Lag** / daha yüksek $K$ kullanın.")
            if np.isfinite(specs["os_pct"]) and specs["os_pct"] > 25.0:
                tips_en.append(f"High overshoot (**`{specs['os_pct']:.1f}%`**) — add derivative damping (**PD / Lead / PID $K_d$**) or reduce $K$.")
                tips_tr.append(f"Aşım yüksek (**`{specs['os_pct']:.1f}%`**) — türev sönümlemesi (**PD / Lead / PID $K_d$**) artırın veya $K$'yi düşürün.")
            if res["is_saturated"] and not anti_windup:
                tips_en.append("Actuator is **saturated** — check **Enable Conditional Anti-Windup** in the sidebar to prevent integrator windup overshoot.")
                tips_tr.append("Eyleyici **doyumda** — integral şişmesini önlemek için sol menüden **Koşullu Anti-Windup** seçeneğini açın.")
            if delay_L > 0.0:
                tips_en.append(f"Pure time delay **$L = {delay_L:g}$ s** adds phase lag (`-ωL`), increasing overshoot and reducing stability margin.")
                tips_tr.append(f"Saf zaman gecikmesi **$L = {delay_L:g}$ s** faz gecikmesi ekleyerek aşımı artırır ve kararlılık payını azaltır.")
            if res.get("y_step_dist") is not None:
                d_err_end = float(res["y_step_dist"][-1] - target_end)
                tips_en.append(f"External disturbance **$b(t) = {dist_amp:g}$** at $t = {dist_time:g}$ s leaves final offset `{d_err_end:+.3f}` (PI/PID drives this offset to `0`).")
                tips_tr.append(f"Dış bozucu **$b(t) = {dist_amp:g}$** ($t = {dist_time:g}$ s) sonrası son sapma `{d_err_end:+.3f}` (PI/PID bu sapmayı `0` yapar).")
            if not tips_en:
                tips_en.append("Response tracks cleanly with low overshoot and zero saturation — open **Before vs. After Comparison** above to review all gains.")
                tips_tr.append("Yanıt düşük aşım ve doyuma girmeden temiz takip ediyor — tüm iyileşmeleri görmek için yukarıdaki **Önce / Sonra Karşılaştırma** tablosunu açabilirsiniz.")

        kp_disp = "∞" if np.isinf(res["kp"]) else f"{res['kp']:.2f}"
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Step Response)")
            st.markdown(
                f"- {ctrl_guide_time}\n"
                f"- **Steady-State Accuracy:** **Type {res['sys_type']}** system settles at **`{final_y:.3f}`** vs. target **`{target_end:g}`** (Linear step error $e_{{ss}}$ = **`{ess_display}`**, $K_p = {kp_disp}$).\n"
                f"- **Full Transient Specs ({perf_mode_en}):** Overshoot **`%OS = {os_str}`** | Delay Time **`td (50%) = {td_str}`** | Rise Time **`tr (10–90%) = {tr_str}`** | Peak Time **`tp = {tp_str}`** | Settling Time **`ts ({ts_mode}) = {ts_str}`**.\n"
                f"- **Engineering Diagnosis & Next Step:** {' '.join(tips_en)}"
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Basamak Yanıtı)")
            st.markdown(
                f"- {ctrl_guide_time}\n"
                f"- **Kalıcı Hal Doğruluğu:** **Tip {res['sys_type']}** sistem **`{final_y:.3f}`** değerine oturur; hedef **`{target_end:g}`** (Doğrusal basamak hatası $e_{{ss}}$ = **`{ess_display}`**, $K_p = {kp_disp}$).\n"
                f"- **Tüm Geçici Hal Metrikleri ({perf_mode_tr}):** Aşım **`%OS = {os_str}`** | Gecikme **`td (%50) = {td_str}`** | Yükselme **`tr (%10–90) = {tr_str}`** | Tepe **`tp = {tp_str}`** | Yerleşme **`ts ({ts_mode}) = {ts_str}`**.\n"
                f"- **Mühendislik Teşhisi ve Öneri:** {' '.join(tips_tr)}"
            )

with tab_u:
    fig_u = go.Figure()
    if res["is_saturated"]:
        fig_u.add_trace(
            go.Scatter(
                x=res["t"],
                y=res["u_step_raw"],
                name="Raw Controller Demand u_raw(t)",
                line=dict(color="gray", width=2, dash="dot"),
            )
        )
    fig_u.add_trace(
        go.Scatter(
            x=res["t"],
            y=res["u_step_sat"] if res["is_saturated"] else res["u_step"],
            name="Actual Actuator Output u(t)",
            line=dict(color="orange", width=3),
        )
    )
    fig_u.add_hline(y=plant_data["actuator_limit"], line_dash="dash", line_color="red", annotation_text="Max Limit (+)")
    fig_u.add_hline(y=-plant_data["actuator_limit"], line_dash="dash", line_color="red", annotation_text="Max Limit (-)")
    fig_u.update_layout(
        title="Physical Actuator Effort u(t)", xaxis_title="Time (s)", yaxis_title=plant_data["input_unit"], height=400
    )
    st.plotly_chart(fig_u, **_stretch_kw(st.plotly_chart))

    with st.container(border=True):
        raw_peak = float(np.max(np.abs(res["u_step_raw"])))
        final_int = float(res["integrator_state"][-1])
        util_pct = (raw_peak / max(float(plant_data["actuator_limit"]), 1e-9)) * 100.0
        if res["is_saturated"]:
            u_tip_en = (
                f"**Hardware Saturated (`{util_pct:.0f}%` of limit):** Controller asked for `{raw_peak:.2f}` vs. max `{plant_data['actuator_limit']}`. "
                "To avoid sluggish recovery or windup, enable **Conditional Anti-Windup**, lower $K$ / $K_p$, or use a smaller setpoint step."
            )
            u_tip_tr = (
                f"**Donanım Doyumda (sınırın `%{util_pct:.0f}`'i):** Denetleyici `{raw_peak:.2f}` talep etti, donanım sınırı `{plant_data['actuator_limit']}`. "
                "Şişmeyi önlemek için **Koşullu Anti-Windup** açın, $K$/$K_p$'yi düşürün veya referans adımını küçültün."
            )
        else:
            u_tip_en = f"**Healthy Headroom (`{util_pct:.0f}%` of limit):** Actuator operates entirely in its linear region — simulated linear and physical responses match identically."
            u_tip_tr = f"**Güvenli Çalışma Bölgesi (sınırın `%{util_pct:.0f}`'i):** Eyleyici tamamen doğrusal bölgede çalışıyor — teorik ve fiziksel yanıtlar birebir örtüşür."

        ctrl_guide_u = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="time", lang=lang)
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Actuator Effort & Saturation)")
            st.markdown(
                f"- {ctrl_guide_u}\n"
                f"- **Hardware Demand vs. Limit:** Peak demand **`{raw_peak:.2f} {plant_data['input_unit']}`** against physical ceiling **±`{plant_data['actuator_limit']} {plant_data['input_unit']}`**.\n"
                f"- **Anti-Windup & Integrator State:** **{'Conditional Anti-Windup ACTIVE' if anti_windup else 'No Anti-Windup'}** (Final integrator state $I(t_{{end}}) = {final_int:.3f}$).\n"
                f"- **Engineering Diagnosis:** {u_tip_en}"
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Eyleyici Sinyali ve Doyum)")
            st.markdown(
                f"- {ctrl_guide_u}\n"
                f"- **Kontrol Sinyali ve Sınır:** Tepe talep **`{raw_peak:.2f} {plant_data['input_unit']}`**, fiziksel donanım sınırı **±`{plant_data['actuator_limit']} {plant_data['input_unit']}`**.\n"
                f"- **Anti-Windup ve İntegral Durumu:** **{'Koşullu Anti-Windup AKTİF' if anti_windup else 'Anti-Windup Kapalı'}** (Son integral durumu $I(t_{{end}}) = {final_int:.3f}$).\n"
                f"- **Mühendislik Teşhisi:** {u_tip_tr}"
            )

with tab_ramp:
    fig_ramp = go.Figure()
    fig_ramp.add_trace(
        go.Scatter(x=res["t"], y=res["t"], name="Unit Ramp Input r(t) = t", line=dict(dash="dash", color="green"))
    )
    if overlay_uncomp and res.get("y_ramp_uncomp") is not None and not np.all(np.isnan(res["y_ramp_uncomp"])):
        fig_ramp.add_trace(
            go.Scatter(
                x=res["t"],
                y=res["y_ramp_uncomp"],
                name=T["uncomp_trace"],
                line=dict(width=2, dash="dot", color="gray"),
            )
        )
    fig_ramp.add_trace(go.Scatter(x=res["t"], y=res["y_ramp"], name=T["comp_trace"], line=dict(width=3, color="cyan")))
    fig_ramp.update_layout(
        title="Unit Ramp Response (Tracking Moving Targets)", xaxis_title="Time (s)", yaxis_title="Amplitude", height=400
    )
    st.plotly_chart(fig_ramp, **_stretch_kw(st.plotly_chart))

    ramp_err_str = (
        "N/A"
        if np.isnan(res["ess_ramp"])
        else ("∞ (Diverges)" if np.isinf(res["ess_ramp"]) else f"{res['ess_ramp']:.3f}")
    )
    kv_disp = "∞" if np.isinf(res["kv"]) else f"{res['kv']:.2f}"
    if not res["is_stable"]:
        ramp_tip_en = "System is unstable — stabilize the closed loop first before evaluating ramp tracking."
        ramp_tip_tr = "Sistem kararsız — rampa takibini değerlendirmeden önce sistemi kararlı hale getirin."
    elif res["sys_type"] == 0:
        ramp_tip_en = "As a **Type 0** system ($K_v = 0$), the gap between $r(t)=t$ and $y(t)$ grows unboundedly. Switch to **PI / PID** (adds an integrator $1/s \\Rightarrow$ Type 1) to achieve finite constant tracking lag."
        ramp_tip_tr = "**Tip 0** sistemde ($K_v = 0$) rampa hatası zamanla sonsuza büyür. Sabit sonlu hata elde etmek için sisteme integratör ($1/s$) ekleyen **PI / PID** kullanın."
    elif res["sys_type"] == 1:
        ramp_tip_en = f"As a **Type 1** system ($K_v = {kv_disp}$), output tracks the ramp parallel to $r(t)=t$ with constant lag $e_{{ss}} = 1/K_v = {ramp_err_str}$. To shrink this lag, raise $K$ or add a **Lag** compensator ($z_{{\\text{{lag}}}}/p_{{\\text{{lag}}}} > 1$)."
        ramp_tip_tr = f"**Tip 1** sistemde ($K_v = {kv_disp}$) çıkış rampayı sabit $e_{{ss}} = 1/K_v = {ramp_err_str}$ gecikmesiyle paralel takip eder. Bu hatayı küçültmek için $K$'yi artırın veya **Lag** kompanzatör ekleyin."
    else:
        ramp_tip_en = "**Type ≥ 2** system ($K_v = \\infty$) — achieves **zero steady-state ramp error** ($e_{ss} = 0$), tracking moving targets with zero lag!"
        ramp_tip_tr = "**Tip ≥ 2** sistem ($K_v = \\infty$) — hareketli rampa referansını **sıfır kalıcı hal hatasıyla** ($e_{ss} = 0$) takip eder!"

    ctrl_guide_ramp = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="time", lang=lang)
    with st.container(border=True):
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Unit Ramp Tracking)")
            st.markdown(
                f"- {ctrl_guide_ramp}\n"
                f"- **Velocity Constant & Error:** **Type {res['sys_type']}** | $K_v = \\mathbf{{{kv_disp}}}$ | Steady-State Ramp Error $e_{{ss}} = 1/K_v = \\mathbf{{{ramp_err_str}}}$.\n"
                f"- **Live Diagnosis & How to Improve:** {ramp_tip_en}\n"
                "- **Visual Check:** Compare the solid cyan **Compensated** curve against the dashed green reference $r(t) = t$ and dotted gray **Uncompensated** curve to see how your controller reduced tracking lag."
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Birim Rampa Takibi)")
            st.markdown(
                f"- {ctrl_guide_ramp}\n"
                f"- **Hız Sabiti ve Hata:** **Tip {res['sys_type']}** | $K_v = \\mathbf{{{kv_disp}}}$ | Kalıcı Hal Rampa Hatası $e_{{ss}} = 1/K_v = \\mathbf{{{ramp_err_str}}}$.\n"
                f"- **Canlı Teşhis ve İyileştirme:** {ramp_tip_tr}\n"
                "- **Görsel Kontrol:** Mavi **Denetleyicili** eğriyi yeşil $r(t)=t$ referansı ve gri **Denetleyicisiz** eğriyle karşılaştırarak takip iyileşmesini doğrudan görebilirsiniz."
            )

with tab_sine:
    sc1, sc2, sc3, sc4 = st.columns([1.3, 1.0, 1.1, 0.9])
    sine_target_idx = sc1.radio(
        T["sine_target_label"],
        [0, 1],
        format_func=lambda i: T["sine_targets"][i],
        horizontal=True,
        key="sine_target_radio",
    )
    sine_unit_idx = sc2.radio(
        T["sine_unit_label"],
        [0, 1],
        format_func=lambda i: "Hz (f)" if i == 0 else "rad/s (ω)",
        horizontal=True,
        key="sine_unit_radio",
    )
    freq_lbl = "Frequency f (Hz)" if sine_unit_idx == 0 else "Angular Freq ω (rad/s)"
    if lang == "tr":
        freq_lbl = "Frekans f (Hz)" if sine_unit_idx == 0 else "Açısal Frekans ω (rad/s)"
    sine_freq_val = float(
        sc3.number_input(freq_lbl, min_value=0.01, value=1.0, step=0.5, format="%.4g", key="sine_freq_val")
    )
    sine_amp = float(
        sc4.number_input(
            "Amplitude A" if lang == "en" else "Genlik A",
            min_value=0.1,
            max_value=100.0,
            value=1.0,
            step=0.5,
            key="sine_amp_val",
        )
    )

    # Smart 1-click frequency presets (Row 1) + clean view checkboxes (Row 2) so zero labels truncate
    sp1, sp2, sp3 = st.columns(3)
    use_bw_presets = bool(sine_target_idx == 0 and np.isfinite(bw_val) and bw_val > 0.05)
    if use_bw_presets:
        if sine_unit_idx == 0:
            bw_hz = bw_val / (2.0 * np.pi)
            p_vals = [round(max(0.01, 0.2 * bw_hz), 3), round(max(0.01, bw_hz), 3), round(max(0.05, 5.0 * bw_hz), 3)]
            p_lbls = [f"Low: 0.2×BW ({p_vals[0]:g} Hz)", f"Cutoff: BW -3dB ({p_vals[1]:g} Hz)", f"High: 5×BW ({p_vals[2]:g} Hz)"]
        else:
            p_vals = [round(max(0.05, 0.2 * bw_val), 3), round(max(0.05, bw_val), 3), round(max(0.1, 5.0 * bw_val), 3)]
            p_lbls = [f"Low: 0.2×BW ({p_vals[0]:g} rad/s)", f"Cutoff: BW -3dB ({p_vals[1]:g} rad/s)", f"High: 5×BW ({p_vals[2]:g} rad/s)"]
    else:
        p_vals = [1.0, 10.0, 100.0]
        p_lbls = ["1 Hz", "10 Hz", "100 Hz"] if sine_unit_idx == 0 else ["1 rad/s", "10 rad/s", "100 rad/s"]

    if sp1.button(p_lbls[0], key="btn_sine_p1", **_stretch_kw(sp1.button)):
        st.session_state["_pending_sine_freq"] = {"val": p_vals[0]}
        st.rerun()
    if sp2.button(p_lbls[1], key="btn_sine_p2", **_stretch_kw(sp2.button)):
        st.session_state["_pending_sine_freq"] = {"val": p_vals[1]}
        st.rerun()
    if sp3.button(p_lbls[2], key="btn_sine_p3", **_stretch_kw(sp3.button)):
        st.session_state["_pending_sine_freq"] = {"val": p_vals[2]}
        st.rerun()

    so1, so2 = st.columns(2)
    sine_ss_win = so1.checkbox(T["sine_ss_window"], value=False, key="sine_ss_win_cb")
    sine_show_ss = so2.checkbox(T["sine_overlay_ss"], value=True, key="sine_overlay_ss_cb")

    sine_sys = res["closed_loop"] if sine_target_idx == 0 else active_plant_tf
    sine_freq_hz = sine_freq_val if sine_unit_idx == 0 else (sine_freq_val / (2.0 * np.pi))
    sine_res = simulate_sinusoidal_response(
        sine_sys,
        freq_hz=sine_freq_hz,
        amplitude=sine_amp,
        n_cycles=5,
        steady_state_view=sine_ss_win,
    )

    if not sine_res["is_stable"]:
        st.warning(
            "Selected system is NOT strictly stable — time response grows or oscillates without reaching a bounded sinusoidal steady state."
            if lang == "en"
            else "Seçili sistem kesin kararlı değil — zaman yanıtı sınırlı bir sinüzoidal kalıcı hale ulaşmadan büyür veya salınır."
        )

    sm1, sm2, sm3, sm4 = st.columns(4)
    g_lin = sine_res["gain_lin"]
    g_db = sine_res["gain_db"]
    ph_d = sine_res["phase_deg"]
    dt_s = sine_res["time_shift_s"]
    if np.isfinite(g_lin):
        sm1.metric("Gain |H(jω)|" if lang == "en" else "Kazanç |H(jω)|", f"{g_lin:.3f}", f"{g_db:+.1f} dB", delta_color="off")
    else:
        sm1.metric("Gain |H(jω)|" if lang == "en" else "Kazanç |H(jω)|", "N/A")
    sm2.metric(
        "Steady-State Out Amp" if lang == "en" else "Kalıcı Hal Çıkış Genliği",
        f"{sine_res['out_amp_ss']:.3f}" if np.isfinite(sine_res["out_amp_ss"]) else "N/A",
    )
    sm3.metric(
        "Phase Shift ∠H(jω)" if lang == "en" else "Faz Kayması ∠H(jω)",
        f"{ph_d:+.1f}°" if np.isfinite(ph_d) else "N/A",
    )
    if np.isfinite(dt_s):
        dt_str = f"{dt_s * 1000.0:+.2f} ms" if abs(dt_s) < 0.1 else f"{dt_s:+.4f} s"
    else:
        dt_str = "N/A"
    sm4.metric(
        "Time Lag Δt = -φ/ω" if lang == "en" else "Zaman Gecikmesi Δt = -φ/ω",
        dt_str,
    )

    fig_sine = go.Figure()
    fig_sine.add_trace(
        go.Scatter(
            x=sine_res["t"],
            y=sine_res["u_in"],
            name=f"Input u(t) = {sine_amp:g}·sin({sine_res['omega_rad_s']:.3g}t)",
            line=dict(width=2.0, dash="dash", color="lime"),
        )
    )
    fig_sine.add_trace(
        go.Scatter(
            x=sine_res["t"],
            y=sine_res["y_out"],
            name=f"Output y(t) — {T['sine_targets'][sine_target_idx]}",
            line=dict(width=2.8, color="cyan"),
        )
    )
    if sine_show_ss and sine_res["is_stable"] and not np.all(np.isnan(sine_res["y_ss"])):
        fig_sine.add_trace(
            go.Scatter(
                x=sine_res["t"],
                y=sine_res["y_ss"],
                name="Analytical Steady-State y_ss(t)" if lang == "en" else "Analitik Kalıcı Hal y_ss(t)",
                line=dict(width=1.8, dash="dot", color="orange"),
            )
        )
    fig_sine.update_layout(
        title=(
            f"Sinusoidal Input Test — f = {sine_res['freq_hz']:.3g} Hz (ω = {sine_res['omega_rad_s']:.3g} rad/s)"
            if lang == "en"
            else f"Sinüzoidal Giriş Testi — f = {sine_res['freq_hz']:.3g} Hz (ω = {sine_res['omega_rad_s']:.3g} rad/s)"
        ),
        xaxis_title="Time (s)" if lang == "en" else "Zaman (s)",
        yaxis_title="Amplitude" if lang == "en" else "Genlik",
        height=420,
    )
    st.plotly_chart(fig_sine, **_stretch_kw(st.plotly_chart))

    # Evaluate band relative to DC gain (so Type 0 plants with DC != 1 classify -3 dB cutoff accurately!)
    dc_ref_lin = np.nan
    try:
        dc_s = float(abs(ct.dcgain(sine_sys)))
        if np.isfinite(dc_s) and dc_s > 1e-6:
            dc_ref_lin = dc_s
    except Exception:
        dc_ref_lin = np.nan
    g_rel_lin = (g_lin / dc_ref_lin) if (np.isfinite(g_lin) and np.isfinite(dc_ref_lin)) else g_lin
    g_rel_db = float(20.0 * np.log10(max(g_rel_lin, 1e-12))) if np.isfinite(g_rel_lin) else g_db

    if not sine_res["is_stable"]:
        sine_band_en = "**Unstable System:** Output grows unboundedly rather than settling into a steady sinusoid."
        sine_band_tr = "**Kararsız Sistem:** Çıkış sabit bir sinüs dalgasına oturmak yerine büyüyerek kararsızlaşır."
    elif np.isfinite(g_rel_lin) and g_rel_lin > 1.1:
        sine_band_en = f"**Resonant Amplification (`|H| = {g_lin:.2f}`, `{g_rel_db:+.1f} dB` vs. DC):** Input frequency lies near the system's resonant peak — output exceeds DC gain!"
        sine_band_tr = f"**Rezonans Yükseltmesi (`|H| = {g_lin:.2f}`, DC'ye göre `{g_rel_db:+.1f} dB`):** Giriş frekansı rezonans tepesine yakın — çıkış DC kazancın üzerine çıkıyor!"
    elif np.isfinite(g_rel_db) and g_rel_db >= -3.5:
        sine_band_en = f"**Passband / Near -3 dB Cutoff (`|H| = {g_lin:.2f}`, `{g_rel_db:+.1f} dB` vs. DC):** Signal passes cleanly; right at the `-3 dB` bandwidth cutoff, amplitude is `0.707 × DC`."
        sine_band_tr = f"**Geçirme Bandı / -3 dB Kesim Yakını (`|H| = {g_lin:.2f}`, DC'ye göre `{g_rel_db:+.1f} dB`):** Sinyal güçlü şekilde geçiyor; `-3 dB` bant genişliğinde genlik `0.707 × DC` olur."
    else:
        sine_band_en = f"**Attenuated Stopband (`|H| = {g_lin:.3f}`, `{g_rel_db:+.1f} dB` vs. DC):** Frequency is well above system bandwidth — high-frequency signals and noise are strongly suppressed."
        sine_band_tr = f"**Zayıflatma Bandı (`|H| = {g_lin:.3f}`, DC'ye göre `{g_rel_db:+.1f} dB`):** Frekans bant genişliğinin oldukça üzerinde — yüksek frekanslı sinyaller ve gürültü güçlü biçimde bastırılıyor."

    ctrl_guide_sine = describe_active_controller_guide(ctrl_key, ctrl_params, ctrl_data, effective_k, context="frequency", lang=lang)
    with st.container(border=True):
        if lang == "en":
            st.markdown("### Engineering Interpretation & Student Guide (Sinusoidal Steady-State Response)")
            st.markdown(
                f"- **Frequency Band Diagnosis:** {sine_band_en}\n"
                + (f"- {ctrl_guide_sine}\n" if sine_target_idx == 0 else "- **Testing Mode — Open-Loop Bare Plant $G(s)$:** Controller $C(s)$ is bypassed so you see the pure frequency response of the plant/filter itself.\n")
                + rf"- **Exact Time ↔ Bode Match:** Driving the system with $u(t) = {sine_amp:g}\sin({sine_res['omega_rad_s']:.3g}t)$ yields steady-state output amplitude **`{sine_res['out_amp_ss']:.3f}`** (`|H(jω)| = {g_lin:.3f}`, `{g_db:+.1f} dB`), phase shift **`{ph_d:+.1f}°`**, and time shift **`{dt_str}`** — matching the exact Bode magnitude and phase at $\omega = {sine_res['omega_rad_s']:.3g}$ rad/s!" + "\n"
                r"- **Hands-On Tip:** Click the `0.2×BW` / `BW -3dB` / `5×BW` buttons above (or select **Textbook Example 7: RC Filter `100/(s+100)`** in `G(s)` mode at `1 / 10 / 100 Hz`) and toggle **Steady-State Window** to inspect pure phase shift."
            )
        else:
            st.markdown("### Mühendislik Yorumu ve Öğrenci Rehberi (Sinüzoidal Kalıcı Hal Yanıtı)")
            st.markdown(
                f"- **Frekans Bandı Teşhisi:** {sine_band_tr}\n"
                + (f"- {ctrl_guide_sine}\n" if sine_target_idx == 0 else "- **Test Modu — Açık Çevrim Ham Sistem $G(s)$:** Denetleyici $C(s)$ devre dışıdır; doğrudan sistemin/filtrenin kendi sinüzoidal yanıtını görürsünüz.\n")
                + rf"- **Zaman ↔ Bode Birebir Eşleşmesi:** $u(t) = {sine_amp:g}\sin({sine_res['omega_rad_s']:.3g}t)$ girişi, kalıcı halde **`{sine_res['out_amp_ss']:.3f}`** genlik (`|H(jω)| = {g_lin:.3f}`, `{g_db:+.1f} dB`), **`{ph_d:+.1f}°`** faz kayması ve **`{dt_str}`** zaman kayması üretir — $\omega = {sine_res['omega_rad_s']:.3g}$ rad/s noktasındaki Bode değeriyle birebir aynıdır!" + "\n"
                r"- **Deney İpucu:** Yukarıdaki hızlı frekans butonlarını (veya **Örnek 7: RC Filtre `100/(s+100)`** ile `G(s)` modunda `1 / 10 / 100 Hz`) deneyip **Kalıcı Hal Penceresi** kutusunu açarak saf faz kaymasını inceleyebilirsiniz."
            )