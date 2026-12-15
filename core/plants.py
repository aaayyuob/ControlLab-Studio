import control as ct
import numpy as np


def parse_poly_string(poly_str: str, label: str = "Polynomial") -> list[float]:
    """Parses comma/space-separated polynomial coefficients (highest power first)."""
    cleaned = poly_str.replace(";", ",").replace(" ", ",")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{label} cannot be empty. Enter comma-separated numbers (e.g., 1, 5, 6).")
    try:
        coeffs = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{label} contains invalid text. Use numbers separated by commas.") from exc
    if any(not np.isfinite(c) for c in coeffs):
        raise ValueError(f"{label} cannot contain NaN or Inf values.")
    if all(abs(c) < 1e-12 for c in coeffs):
        raise ValueError(f"{label} cannot be all zeros.")
    # Strip leading zeros so polynomial degree reflects the true highest non-zero power
    while len(coeffs) > 1 and abs(coeffs[0]) < 1e-12:
        coeffs.pop(0)
    return coeffs


def build_custom_domain_plant(
    name: str,
    num_str: str,
    den_str: str,
    input_unit: str,
    output_unit: str,
    actuator_limit: float,
    default_setpoint: float,
    description: str,
) -> dict:
    num = parse_poly_string(num_str)
    den = parse_poly_string(den_str)
    if len(num) > len(den):
        raise ValueError("Improper transfer function: Numerator degree cannot exceed Denominator degree.")
    sys_tf = ct.tf(num, den)
    return {
        "name": name,
        "tf": sys_tf,
        "input_unit": input_unit,
        "output_unit": output_unit,
        "actuator_limit": float(actuator_limit),
        "default_setpoint": float(default_setpoint),
        "description": description,
    }


def get_dc_motor_speed(R: float, L: float, Kt: float, J: float, b: float, v_max: float, label: str = "", lang: str = "en") -> dict:
    num = [Kt]
    den = [J * L, J * R + b * L, b * R + Kt**2]
    desc = (
        f"Armature-controlled DC motor speed model (R={R}Ω, L={L}H, Kt={Kt}, J={J} kg·m², b={b})."
        if lang == "en"
        else f"Armatür kontrollü DC motor hız modeli (R={R}Ω, L={L}H, Kt={Kt}, J={J} kg·m², b={b})."
    )
    return {
        "name": f"DC Motor Speed {label}".strip(),
        "tf": ct.tf(num, den),
        "input_unit": "Voltage (V)",
        "output_unit": "Angular Velocity (rad/s)",
        "actuator_limit": float(v_max),
        "default_setpoint": 10.0,
        "description": desc,
    }


def get_dc_motor_position(R: float, L: float, Kt: float, J: float, b: float, v_max: float, label: str = "", lang: str = "en") -> dict:
    num = [Kt]
    den = [J * L, J * R + b * L, b * R + Kt**2, 0.0]
    desc = (
        f"DC servo motor shaft position model with inherent integrator 1/s (R={R}Ω, L={L}H, Kt={Kt}, J={J}, b={b})."
        if lang == "en"
        else f"İntegratör (1/s) içeren DC servo motor mil konum modeli (R={R}Ω, L={L}H, Kt={Kt}, J={J}, b={b})."
    )
    return {
        "name": f"DC Motor Position {label}".strip(),
        "tf": ct.tf(num, den),
        "input_unit": "Voltage (V)",
        "output_unit": "Angular Position (rad)",
        "actuator_limit": float(v_max),
        "default_setpoint": 1.57,
        "description": desc,
    }


def get_frictionless_mass_position(mass: float, damping: float, f_max: float, label: str = "", lang: str = "en") -> dict:
    num = [1.0]
    den = [mass, damping, 0.0]
    desc = (
        f"Linear mechanical stage G(s) = 1 / ({mass}s² + {damping}s)."
        if lang == "en"
        else f"Doğrusal mekanik konumlandırma ekseni G(s) = 1 / ({mass}s² + {damping}s)."
    )
    return {
        "name": f"Linear Stage {label}".strip(),
        "tf": ct.tf(num, den),
        "input_unit": "Force (N)",
        "output_unit": "Displacement (m)",
        "actuator_limit": float(f_max),
        "default_setpoint": 1.0,
        "description": desc,
    }


def get_maglev_system(gain: float, pole_a: float, i_max: float, label: str = "", lang: str = "en") -> dict:
    num = [gain]
    den = [1.0, 0.0, -(pole_a**2)]
    desc = (
        f"Open-loop unstable Magnetic Levitation G(s) = {gain} / (s² - {pole_a**2:.1f}) with RHP pole at +{pole_a}."
        if lang == "en"
        else f"Açık çevrim kararsız Manyetik Levitasyon G(s) = {gain} / (s² - {pole_a**2:.1f}), RHP kutbu +{pole_a} noktasında."
    )
    return {
        "name": f"Maglev System {label}".strip(),
        "tf": ct.tf(num, den),
        "input_unit": "Coil Current (A)",
        "output_unit": "Ball Position (mm)",
        "actuator_limit": float(i_max),
        "default_setpoint": 5.0,
        "description": desc,
    }


def get_prototype_first_order(k_dc: float, tau: float, lang: str = "en") -> dict:
    num = [k_dc]
    den = [tau, 1.0]
    desc = (
        f"Standard 1st-Order Prototype G(s) = {k_dc:g} / ({tau:g}s + 1). Time constant τ = {tau:g} s (63.2% rise at t = τ)."
        if lang == "en"
        else f"Standart 1. Derece Prototip G(s) = {k_dc:g} / ({tau:g}s + 1). Zaman sabiti τ = {tau:g} s (t = τ anında %63.2 değerine ulaşır)."
    )
    return {
        "name": "1st-Order Prototype",
        "tf": ct.tf(num, den),
        "input_unit": "Control Input u(t)",
        "output_unit": "System Output y(t)",
        "actuator_limit": 50.0,
        "default_setpoint": 1.0,
        "description": desc,
        "regime_key": "first_order",
    }


def apply_time_delay(plant_tf: ct.TransferFunction, delay_sec: float, pade_order: int = 2) -> ct.TransferFunction:
    """Applies a Padé approximation of exp(-L*s) time delay to a plant transfer function."""
    if delay_sec <= 1e-6:
        return plant_tf
    num_d, den_d = ct.pade(float(delay_sec), int(pade_order))
    return ct.series(plant_tf, ct.tf(num_d, den_d))


def get_prototype_second_order(k_dc: float, zeta: float, wn: float, lang: str = "en") -> dict:
    num = [k_dc * (wn**2)]
    den = [1.0, 2.0 * zeta * wn, wn**2]
    if zeta < -1e-6:
        regime_key = "negative_damped"
    elif abs(zeta) <= 1e-6:
        regime_key = "undamped"
    elif zeta < 1.0 - 1e-6:
        regime_key = "underdamped"
    elif abs(zeta - 1.0) <= 1e-6:
        regime_key = "critical"
    else:
        regime_key = "overdamped"

    desc = (
        f"Standard 2nd-Order Prototype G(s) = {k_dc * wn**2:g} / (s² + {2*zeta*wn:g}s + {wn**2:g}) with ζ = {zeta:.2f}, ωn = {wn:.2f} rad/s."
        if lang == "en"
        else f"Standart 2. Derece Prototip G(s) = {k_dc * wn**2:g} / (s² + {2*zeta*wn:g}s + {wn**2:g}), ζ = {zeta:.2f}, ωn = {wn:.2f} rad/s."
    )
    return {
        "name": "2nd-Order Prototype",
        "tf": ct.tf(num, den),
        "input_unit": "Control Input u(t)",
        "output_unit": "System Output y(t)",
        "actuator_limit": 50.0,
        "default_setpoint": 1.0,
        "description": desc,
        "regime_key": regime_key,
    }