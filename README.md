<div align="center">

# 🎛️ ControlLab Studio

### Interactive Control Systems Engineering Workbench — Time & Frequency Analysis, Root Locus Auto-Design, Ziegler-Nichols PID, Nonlinear Saturation & RC Circuit Realization

[![Live Unified App](https://img.shields.io/badge/🚀_Launch_App-Smart_Failover_Link-2563EB?style=for-the-badge)](https://controllab-studio.aaayyuob.workers.dev/)
[![Streamlit Cloud](https://img.shields.io/badge/Streamlit_Cloud-Primary-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://controllab-studio.streamlit.app/)
[![Hugging Face Static](https://img.shields.io/badge/HF_Static_(stlite)-Serverless_Mirror-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://aaayuob-controllab.static.hf.space/)
[![Tests](https://img.shields.io/badge/Pytest-38%2F38_Passing-16A34A?style=for-the-badge&logo=pytest&logoColor=white)](#running-the-test-suite)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](LICENSE)
[![Languages](https://img.shields.io/badge/UI_Languages-English_%7C_Türkçe-6366F1?style=for-the-badge)](#bilingual-interface-english--türkçe)

</div>

---

## 🌐 Live Demo Links

ControlLab Studio is deployed on **two independent free platforms** connected behind a **single smart failover link**:

| Access Point | URL | Best For |
| :--- | :--- | :--- |
| **🚀 Unified Smart Link *(Recommended)*** | **[controllab-studio.aaayyuob.workers.dev](https://controllab-studio.aaayyuob.workers.dev/)** | Automatically routes to **Streamlit Cloud** when fast & healthy, and seamlessly switches to **Hugging Face Static (`stlite`)** under heavy load or sleep. |
| **☁️ Primary Server (Streamlit Cloud)** | **[controllab-studio.streamlit.app](https://controllab-studio.streamlit.app/)** | Instant load time with full server-side Python execution. |
| **⚡ Serverless Mirror (Hugging Face Static)** | **[aaayuob-controllab.static.hf.space](https://aaayuob-controllab.static.hf.space/)** | Runs 100% inside your browser via WebAssembly (`stlite` / Pyodide) — **zero server load, supports unlimited simultaneous students, never sleeps**. |

> **Tip:** You can test either backend manually through the unified link by appending `?server=streamlit` or `?server=hf`.

![ControlLab Studio Live Walkthrough](docs/screenshots/demo.gif)

---

## ✨ What Is ControlLab Studio?

**ControlLab Studio** is a full-featured, interactive web workbench designed for **Control Systems Engineering** students, instructors, and engineers. Instead of switching between MATLAB scripts, hand-drawn Routh tables, and circuit calculators, you can model physical or textbook plants, design compensators analytically, verify every classical stability criterion, simulate real-world nonlinearities (saturation, windup, pure time delay, external disturbances), and compute real hardware resistor/capacitor values — all in real time in your browser.

### Core Capabilities at a Glance
- **6 Engineering Plant Domains (19 Built-in Models + Custom $G(s)$):**
  - **DC Motor — Speed Control** (Type 0, adjustable $R, L, K_t, J, b, V_{\max}$)
  - **DC Motor — Position Control** (Type 1 servo with inherent $1/s$)
  - **Linear Positioning Stage** (Type 2 frictionless air-bearing / satellite & Type 1 damped rail)
  - **Magnetic Levitation (Maglev)** (open-loop unstable RHP poles at $+4$ and $+7$)
  - **1st & 2nd-Order Prototype Explorer ($\zeta, \omega_n, \tau$)** including **all 5 damping regimes** ($\zeta < 0$ negatively damped, $\zeta = 0$ undamped, $0 < \zeta < 1$ underdamped, $\zeta = 1$ critical, $\zeta > 1$ overdamped) + **4-Regime Comparison Chart**
  - **General / Textbook LTI Systems** with 8 classic worked examples (including ZN $1/(s(s+1)(s+5))$, RL PID $(s+8)/((s+3)(s+6)(s+10))$, RL Lag-Lead $1/(s(s+6)(s+10))$, **RC Low-Pass Filter $100/(s+100)$**, and **Bode Factor Example $200s/((s+2)(s+10))$**) plus custom polynomial $N(s)/D(s)$ input with automatic improper-TF validation
- **8 Controller & Compensator Structures:**
  - `P`, `PI`, `Lag`, `PD`, `Lead`, `PID (Root Locus Form: K(s+z₁)(s+z₂)/s)` with live parallel $(K_p, K_i, K_d)$ equivalents, `PID (Industrial: Parallel Kp/Ki/Kd & Standard/ISA Kp/Ti/Td)` with **Ziegler-Nichols** & **IMC** Auto-Tune, and `Lag-Lead`
  - Extended precision numeric inputs + **Loop Gain slider (`0 – 1,000`)** and **Exact / Unlimited Gain Mode (`K > 1,000`)** for textbook designs
- **Interactive Engineering Design Calculators & Code Export:**
  - **Root Locus Auto-Design Calculator (`Angle & Magnitude Criterion` + `sgrid`)**: Enter target `%OS` and `Tp` or `Ts`, preview `sgrid(ζ)`, target pole $s_d$, and proposed zeros/poles right on the $s$-plane, then click **Apply** to load the designed `PD`, `PI`, `Lead`, `Lag`, `PID`, or `Lag-Lead` compensator directly into the live system
  - **Ziegler-Nichols Tuning Table & PID Effects Guide**: Automatic detection of Method 1 (FOPDT $L, T$), Method 2 (Ultimate Gain $K_{cr}, \omega_{cr}, P_{cr}$), or Algebraic Pole Placement, full **P / PI / PID** tuning table, Root-Locus double-zero PID form, and manual fine-tuning guide
  - **Smart Circuit Realization Calculator**: Computes exact **Active Op-Amp** and **Passive RC** resistor/capacitor values ($R_1, R_2, C_1, C_2$) with context-aware inputs (`R₁` for `P`, `C` for `PI/PD/Lag/Lead/Lag-Lead`, `C₂` for `PID`)
  - **Before vs. After Comparison & 1-Click Code Export**: Side-by-side Uncompensated vs. Compensated metrics table (`Δ` improvements) plus auto-generated, downloadable **MATLAB (`.m`)**, **Python (`python-control`)**, and **Markdown Lab Report (`.md`)** scripts matching your exact active design
- **9 Synchronized Analysis Tabs + Student Interpretation Guides:**
  1. **Root Locus** with asymptotes, critical stability gain intervals (including conditionally stable multi-interval systems), constant-$\zeta$ damping rays, and custom `sgrid` overlay
  2. **Bode & Closed-Loop $|T(j\omega)|$** with two clean views:
     - *Open-Loop Bode $L(j\omega)$*: Gain Margin (`GM`), Phase Margin (`PM`), crossover frequencies ($\omega_{gc}, \omega_{pc}$), **Straight-Line Asymptotic Approximation & Corner Frequencies Table**, and **Individual Factor-by-Factor Bode Decomposition** (for either $L(s)$ or bare plant $G(s)$)
     - *Closed-Loop $|T(j\omega)|$*: **Resonant Peak ($M_r$)**, **Resonant Frequency ($\omega_r$)**, **$-3\text{ dB}$ Bandwidth (`BW`)**, damping quality badge (`Ideal: 1.1 ≤ Mr ≤ 1.5`), and optional **Standard 2nd-Order Reference Curves ($\zeta = 0.2, 0.4, 0.707, 1.0$)**
  3. **Nyquist** ($Z = N + P$) using Cauchy's Argument Principle along an indented/shifted contour with critical-point crossing detection
  4. **Nichols Chart (`Magnitude–Phase`)** plotting $|L(j\omega)|_{\text{dB}}$ vs. $\angle L(j\omega)^\circ$ with **Closed-Loop Constant-$M$ Contours (`-6` to `+6 dB`)**, critical point `(-180°, 0 dB)`, and visual `GM` / `PM` callout segments
  5. **Routh-Hurwitz** stability table handling all special cases automatically (zero in first column with $\epsilon = 10^{-7}$, entire row of zeros via auxiliary polynomial derivative, trailing zeros, and repeated $j\omega$-axis root instability detection)
  6. **Step** closed-loop response with uncompensated overlay, **exact RK4 nonlinear actuator saturation** (including algebraic-loop solving for biproper plants), **2-Stage Step Windup Test**, **Conditional Integration Anti-Windup**, **Padé Time Delay $e^{-Ls}$**, and **External Disturbance Rejection $b(t)$**
  7. **Actuator $u(t)$** showing raw controller demand vs. hardware-clamped output and integrator state
  8. **Ramp** unit ramp tracking comparing reference $r(t) = t$, uncompensated response, and compensated tracking error ($e_{ss} = 1/K_v$)
  9. **Sine Test** (`A·sin(2πft)`) interactive sinusoidal input simulator for either Closed-Loop $T(s)$ or Open-Loop Plant $G(s)$ with `Hz` / `rad/s` units, 1-click Bandwidth or `1 / 10 / 100 Hz` presets, Steady-State Window toggle, and live Gain $|H(j\omega)|$, Phase Shift $\angle H(j\omega)$, and Time Lag $\Delta t$ readouts

---

## 📖 Complete User & Student Guide (How to Use ControlLab Studio)

Whether you are studying for a Control Systems exam, completing a lab assignment, or verifying a controller design, follow the layout and hands-on tutorials below to get the most out of every tool in the workbench.

### 🧭 Understanding the Workspace Layout

The screen is divided into **two clear areas**:

1. **Left Sidebar — Live Simulation Controls (changes take effect immediately):**
   - **Language / Dil**: Switch seamlessly between **English** and **Türkçe** at any time without losing your selected plant or controller.
   - **Section 1 — System Domain & Equation**: Choose a physical plant, prototype ($\zeta, \omega_n, \tau$), or **Custom Transfer Function $G(s)$** (enter comma- or space-separated coefficients from highest power of $s$ to lowest, e.g., `1, 6, 5, 0` for $s^3 + 6s^2 + 5s$).
   - **Section 2 — Active Controller (Live / Manual)**: Controls the **currently active controller** running on the plant right now. Any edit here updates all 12 metrics and all 9 plots immediately.
   - **Section 3 — Loop Gain ($K$), Setpoint & Simulation Options**:
     - Adjust loop gain $K$ directly from `0` to `1,000` (or check **Exact / Unlimited Gain Input** to enter any arbitrarily large $K$).
     - Set target reference setpoint, **2-Stage Step Sequence** (for testing integrator windup), **Conditional Anti-Windup**, **Uncompensated Overlay**, **Constant-$\zeta$ Rays**, and **Settling Criterion (`2%` vs `5%`)**.
     - Expand **Advanced: Time Delay $e^{-Ls}$ & Disturbance $b(t)$** to add pure transport lag (2nd-order Padé) or inject an external load disturbance step $b(t)$ at time $t_d$.

2. **Main Workspace — Live Equations, Metrics, Design Tools & 9 Tabs:**
   - **Top Cards**: Exact LaTeX equations for $G(s)$, $L(s) = C(s)G(s)$, and $T(s) = \frac{L(s)}{1+L(s)}$, plus the **Closed-Loop Stability Badge**, dominant $(\zeta, \omega_n)$, margins (`GM`, `PM`), and **Critical Gain Range**.
   - **12 Live Engineering Metrics**: Two rows of real-time steady-state, frequency-domain, and time-domain metrics.
   - **5 Collapsible Engineering Tools** (right under the metrics):
     - *Closed-Loop Poles Table* (exact locations $\sigma \pm j\omega$, $\zeta$, $\omega_n$, half-plane status)
     - *Ziegler-Nichols Tuning Table & PID Effects Guide*
     - *Circuit Realization Calculator*
     - *Before vs. After Performance Comparison* (Uncompensated vs. Compensated metrics table)
     - *Export Code & Lab Report* (`MATLAB .m` / `Python .py` / `Markdown .md`)
   - **9 Interactive Plotly Tabs**: Zoom, pan, hover any curve for exact coordinates, or double-click to reset view. Every tab includes an **upgraded live-diagnosed Engineering Interpretation & Student Guide** explaining all displayed values plus actionable tuning tips.

---

### 🎯 Tutorial 1: Designing a PID / PD / Lead / Lag Compensator from Target Specs (`Auto-Design Calculator`)

Suppose a homework or exam problem asks:
> *For $G(s) = \frac{s+8}{(s+3)(s+6)(s+10)}$, design a controller achieving **20% Overshoot** ($\zeta = 0.456$), **Peak Time $T_p = 0.198\text{ s}$**, and **zero steady-state step error**.*

**How to solve & verify it in 30 seconds:**
1. In the sidebar under **1. System Domain & Equation**, select **General / Textbook LTI System** → **Example 5: RL PID Design Plant: `(s+8) / (s+3)(s+6)(s+10)`**.
2. Open the **Root Locus ($s$-Plane)** tab and expand **Auto-Design Calculator (Angle & Magnitude / sgrid — Preview Only → Click Apply)**.
   - *Note:* This calculator computes designs for the bare plant $G(s)$ for preview only; your active controller in the left sidebar remains unchanged until you click **Apply**.
3. Check **Show sgrid & Preview**, leave **Compensator Type** on `Auto` (or choose `PD`, `PI`, `Lead`, `Lag`, `PID`, or `Lag-Lead`), set **Target %OS** = `20.0`, **Time Spec** = `Tp`, **Target Time** = `0.198`, and **PI Zero $z_1$** = `0.5`.
4. Read the exact Angle Criterion math computed live:
   - Target pole $s_d = -8.128 \pm j15.867$ ($\zeta = 0.456$, $\theta = 117.13^\circ$)
   - $\angle G(s_d) = -198.36^\circ \Rightarrow$ Required phase $\phi_{\text{req}} = +18.36^\circ$ (*Lead / PD needed*)
   - Candidate table gives exact **`PD` ($z_c = 55.933, K = 5.336$)**, **`Lead`**, and **`PID` ($z_1 = 0.500, z_2 = 52.176, K = 5.814$)**.
5. Click **`Apply PID to System`** (or `Apply PD to System`). The sidebar automatically loads the controller, switches to the exact $K$, and the **red closed-loop stars (`★`) snap directly onto the magenta target poles (`◆`)**!
6. Look under $T(s)$ to read the expanded parallel PID gains $K_1\,(K_p)$, $K_2\,(K_i)$, $K_3\,(K_d)$, then click **Step Response** to verify `%OS`, $t_p$, and $e_{ss} = 0\%$.

![Root Locus Auto-Design Calculator with sgrid and Applied PID](docs/screenshots/02_root_locus_autodesign.png)

> **What if $\phi_{\text{req}} < 0$?** The calculator automatically tells you *`Lag / PI needed (φ < 0)`* and computes exact **Lag** and **PI** compensators to place the pole right on $s_d$!

---

### ⚙️ Tutorial 2: Ziegler-Nichols PID Tuning (Method 1 & Method 2) + Manual Fine-Tuning

Suppose you want to tune a PID controller for $G(s) = \frac{1}{s(s+1)(s+5)}$ using **Ziegler-Nichols** and then reduce its overshoot:

1. Select **General / Textbook LTI System** → **Example 4: ZN Textbook Plant: `1 / s(s+1)(s+5)`**.
2. Expand **Ziegler-Nichols Tuning Table (P / PI / PID) & PID Effects Guide** right below the metrics:
   - ControlLab Studio automatically identifies **Method 2 (Ultimate Gain)**: $K_{cr} = 30.000$, $\omega_{cr} = 2.236\text{ rad/s}$, $P_{cr} = 2.8099\text{ s}$.
   - Displays the complete **P, PI, and PID** table (`Kp = 18`, `Ti = 1.405 s`, `Td = 0.3512 s`, `Ki = 12.81`, `Kd = 6.322`) and the equivalent double-zero Root-Locus form $G_c(s) = 6.3223\frac{(s + 1.4235)^2}{s}$.
   - *(For self-regulating Type-0 plants like DC Motor Speed or 1st-Order Prototypes, it automatically runs **Method 1** and displays $K_{dc}$, delay $L$, and time constant $T$!)*
3. In **2. Active Controller**, select **PID — Industrial (Kp, Ki, Kd) + Auto-Tune**:
   - Choose between **Parallel (`Kp, Ki, Kd`)** or **Standard / ISA (`Kp, Ti, Td`)** parameterization!
   - Click **`ZN Auto-Tune`** (fast, ~62% OS on Example 4) or **`IMC Smooth`** (low overshoot, well-damped).
4. Use the built-in **PID Gain Effects Reference Table** right inside the expander to fine-tune manually — for example, switch to **Standard / ISA** mode and set `Kp = 18`, `Ti = 3.077 s`, `Td = 0.7692 s` to watch overshoot drop from **`~62%`** down to **`~18%`**!

---

### 🔌 Tutorial 3: Computing Real Hardware Resistor & Capacitor Values (`Circuit Realization Calculator`)

Once you are happy with your controller $C(s)$, expand **Circuit Realization Calculator (Active Op-Amp & Passive RC — R, C Values)**:
- The input adapts automatically to your active controller:
  - **`P` controller**: Enter your chosen input resistor **`R₁ (kΩ)`** → computes **`R₂ = K · R₁`**.
  - **`PI`, `PD`, `Lag`, `Lead`, `Lag-Lead`**: Enter your chosen reference capacitor **`C (µF)`** → computes exact **`R₁, R₂`** (and **`R₃, R₄, R₅`** for Lag-Lead).
  - **`PID`**: Enter your chosen feedback capacitor **`C₂ (µF)`** → computes exact **`R₁, R₂, C₁`** for a single-op-amp PID circuit.
- For **Lag**, **Lead**, and **Lag-Lead**, both **Active Op-Amp Circuit** and **Passive RC Network** equations and exact component values appear side by side!

![Ziegler-Nichols Tuning Table, PID Effects Guide & Circuit Realization Calculator](docs/screenshots/03_zn_and_circuit.png)

---

### 📈 Tutorial 4: Frequency Response, Bode Asymptotes, Nichols Chart & Sinusoidal Testing

1. **Bode & $|T(j\omega)|$ Tab — Open-Loop Bode, Asymptotes & Factor Decomposition**:
   - Compare the **Compensated** loop (solid cyan/orange) directly against the **Uncompensated** plant (dashed gray).
   - Check **`Show Straight-Line Asymptotes & Corners`** to overlay gold hand-sketching asymptotes ($\pm 20\text{ dB/dec}$, $\pm 40\text{ dB/dec}$), vertical corner-frequency lines ($\omega_c$), canonical Bode Gain $K_B$, and a Corner Frequencies table.
   - Check **`Show Individual Factor Decomposition`** (try **Textbook Example 8: `200s / (s+2)(s+10)`** in `G(s)` mode!) to plot every factor's curve individually alongside the exact sum.
2. **Bode & $|T(j\omega)|$ Tab — Closed-Loop Resonance ($M_r, \omega_r, \text{BW}$)**:
   - Switch the view radio to **`Closed-Loop |T(jω)| (Mr, ωr, BW)`** to inspect **Resonant Peak $M_r$** (target `1.1 – 1.5`), **Resonant Frequency $\omega_r$**, and **$-3\text{ dB}$ Bandwidth (`BW`)** marked directly on $|T(j\omega)|$, plus optional **2nd-Order Reference Curves ($\zeta = 0.2, 0.4, 0.707, 1.0$)**.
3. **Nyquist & Nichols Tabs**:
   - **Nyquist Tab**: Inspect the complex $L(j\omega)$ trajectory around `(-1, 0)` and verify $Z = N + P$ (`P` = open-loop RHP poles, `N` = clockwise encirclements, `Z` = closed-loop RHP poles).
   - **Nichols Tab**: View $|L(j\omega)|_{\text{dB}}$ vs. $\angle L(j\omega)^\circ$ overlaid on **Closed-Loop Constant-$M$ Contours (`-6` to `+6 dB`)** to read `GM` (vertical green), `PM` (horizontal gold), $M_r$ (highest tangent oval), and `BW` (crossing of the green `-3 dB` contour) in one single plot!
4. **Sine Test Tab (`A·sin(2πft)`)**:
   - Select **Textbook Example 7: RC Low-Pass Filter `100 / (s + 100)`** (`f_c ≈ 15.9 Hz`), switch **System to Test** to **`Open-Loop Plant G(s)`**, and click **`1 Hz`**, **`10 Hz`**, and **`100 Hz`** to watch the output amplitude attenuate and phase lag approach `-90°` in real time — or test any **Closed-Loop $T(s)$** at `0.2×BW`, `1.0×BW (-3 dB)`, and `5×BW`!
5. **Routh-Hurwitz Tab**:
   - Inspect the full symbolic characteristic equation $D_{cl}(s) = 0$ and complete Routh array from $s^n$ to $s^0$, with automatic annotations for all special cases ($\epsilon = 10^{-7}$, auxiliary polynomial derivative, and repeated $j\omega$-axis roots).

![Bode Plot Frequency Analysis](docs/screenshots/04_bode_plot.png)

---

### ⚡ Tutorial 5: Nonlinear Actuator Saturation, Integrator Windup, Delay & Disturbance Rejection

Real motors and actuators have physical voltage/force/current limits (e.g., `±24 V` on the Lab DC Motor). Test how nonlinear limits affect your controller:
1. Select **DC Motor — Speed Control (Example 1)** and **PI (Proportional-Integral)** controller (`K = 5.8`, setpoint = `10 rad/s`).
2. In the sidebar, check **`2-Stage Step Sequence (Windup Test)`** (`r₁ = 10 → r₂ = 0.2` at `t₂ = 2.0 s`).
3. Click the **Step Response** and **Actuator Effort $u(t)$** tabs:
   - First leave **`Enable Conditional Anti-Windup`** **unchecked** to see classic integrator windup (huge overshoot and slow recovery after $t_2$).
   - Then check **`Enable Conditional Anti-Windup`** and watch the magenta saturated response track cleanly without windup!
4. Expand **`Advanced: Time Delay e^(-Ls) & Disturbance b(t)`**:
   - Increase **`Pure Time Delay L (s)`** to see Phase Margin drop in real time and observe how delay destabilizes high-gain loops.
   - Check **`Inject External Disturbance b(t)`** to compare how a **P** controller suffers a permanent offset under load disturbance while **PI / PID** drives the steady-state disturbance error completely back to zero!

![Closed-Loop Step Response with 2-Stage Saturation & Conditional Anti-Windup](docs/screenshots/05_step_antiwindup.png)

---

### 📐 Engineering Metrics Reference

| Metric | Meaning | Formula / Criterion |
| :--- | :--- | :--- |
| **System Type** | Number of pure integrators ($1/s^N$) in minimal open-loop $L(s)$ | Determines step, ramp, and parabolic tracking capability |
| **Position Const ($K_p$)** | Static position error constant | $\lim_{s \to 0} L(s)$ |
| **Velocity Const ($K_v$)** | Static velocity error constant | $\lim_{s \to 0} s L(s)$ |
| **Step Error ($e_{ss}$)** | Linear steady-state step tracking error (%) | $\frac{1}{1 + K_p} \times 100\%$ (Type 0), $0\%$ (Type $\ge 1$) |
| **Phase Margin (`PM`)** | Extra phase lag tolerated before instability | $180^\circ + \angle L(j\omega_{gc})$ (target $45^\circ\text{–}65^\circ$) |
| **Gain Margin (`GM`)** | Gain headroom at $-180^\circ$ phase crossover | $-20\log_{10}|L(j\omega_{pc})|\text{ dB}$ |
| **Bandwidth (`BW -3dB`)** | Closed-loop $-3\text{ dB}$ frequency ($\omega_{BW}$ / $BG$) | Higher `BW` $\Rightarrow$ faster rise time $t_r$ |
| **Resonant Peak (`Mr`) & Freq (`ωr`)** | Closed-loop peak $\max_\omega |T(j\omega)| / |T(0)|$ and its frequency | $M_r = \frac{1}{2\zeta\sqrt{1-\zeta^2}}$ ($\zeta \le 0.707$; target `1.1 – 1.5`), $\omega_r = \omega_n\sqrt{1-2\zeta^2}$ |
| **Overshoot (`%OS`)** | Peak percentage above final steady-state value | $\frac{y_{\max} - y_{\infty}}{y_{\infty}} \times 100\%$ |
| **Delay Time (`td 50%`)** | Time to first reach 50% of final value | $\approx \frac{1 + 0.7\zeta}{\omega_n}$ |
| **Rise Time (`tr`)** | Time to rise from 10% to 90% of final value | $t_{90\%} - t_{10\%}$ |
| **Settling Time (`ts 2% / 5%`)** | Time to remain permanently within `±2%` or `±5%` band | Toggleable in sidebar (`2%` $\approx 4/\zeta\omega_n$, `5%` $\approx 3/\zeta\omega_n$) |
| **Peak Time (`tp`)** | Time to reach the first overshoot peak | $\approx \frac{\pi}{\omega_d}$ |

---

## 🌍 Bilingual Interface (English | Türkçe)

Switch instantly between **English** and **Türkçe** from the top-left radio selector. Every widget uses stable session keys so your selected plant, controller, parameters, and active plots are **preserved seamlessly** across language switches.

---

## 🏗️ Project Architecture

```text
ControlLab-Studio/
├── app.py                              # Main Streamlit UI, Plotly visualizations, caching & interactive designers
├── core/
│   ├── __init__.py
│   ├── plants.py                       # Physical plant models, prototypes (ζ, ωn, τ), polynomial parser & Padé delay
│   ├── controllers.py                  # 8 controllers, ZN/IMC auto-tune, ZN Method 1/2 tables & Op-Amp/RC circuit calculator
│   ├── analysis.py                     # Routh-Hurwitz (all special cases), RK4 saturation, anti-windup, disturbance & sine response
│   ├── frequency.py                    # Bode margins, asymptotes/factors, closed-loop Mr/wr/BW, Nichols M-contours & Nyquist
│   ├── root_locus.py                   # Fast vectorized critical-gain intervals, branches & Angle/Magnitude target designer
│   └── i18n.py                         # Complete English & Turkish localization dictionary
├── tests/
│   ├── test_verification.py            # Analytical textbook & nonlinear anti-windup verification tests
│   └── test_edge_cases.py              # Regression tests (biproper loops, ZN, Nise Ch. 9, RC circuits, Mr/wr, Bode/Nichols/Sine)
├── docs/
│   └── screenshots/                    # Animated walkthrough demo.gif & live showcase screenshots
├── index.html                          # Serverless WebAssembly entrypoint (@stlite/browser) for HF Static / GitHub Pages
├── cloudflare-worker/
│   └── worker.js                       # Free Cloudflare Worker smart failover gateway (Streamlit Cloud → HF Static)
├── .github/workflows/
│   └── sync_to_hf.yml                  # Automatic GitHub → Hugging Face Static Space CI sync (auto-injects HF header)
├── LICENSE                             # MIT License
├── pytest.ini                          # Pytest root configuration
└── requirements.txt                    # Python dependencies
```

---

## 💻 Local Installation & Usage

### Prerequisites
- Python `3.10+`

### Quick Start
```bash
git clone https://github.com/aaayyuob/ControlLab-Studio.git
cd ControlLab-Studio
pip install -r requirements.txt
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 🧪 Running the Test Suite

ControlLab Studio includes **38 automated unit and regression tests** verifying exact analytical formulas, textbook examples (Ogata & Nise Ch. 9–10), closed-loop resonance ($M_r, \omega_r$), Nichols constant-$M$ contours, Bode asymptotic decomposition, sinusoidal steady-state response, Before/After comparisons, MATLAB/Python export generation, Routh-Hurwitz special cases, Nyquist consistency, RK4 nonlinear saturation & algebraic loops, conditional stability intervals, and bilingual parity:

```bash
pytest -v
```

---

## 🚀 Dual-Platform Deployment Architecture (100% Free)

This repository runs simultaneously on **two free hosting platforms** with zero code duplication:

1. **Streamlit Community Cloud** (Primary): Automatically redeploys from `main` using `app.py` and `requirements.txt`.
2. **Hugging Face Static Space (`stlite`)** (Serverless Mirror): Automatically synced on every push to `main` via `.github/workflows/sync_to_hf.yml` (using the `HF_TOKEN` repository secret) and served client-side through `index.html`.
3. **Cloudflare Workers Gateway (`cloudflare-worker/worker.js`)**: Health-checks `https://controllab-studio.streamlit.app/~/+/_stcore/health` with a 3-second timeout and automatically redirects visitors to the Hugging Face Static mirror if the primary server is overloaded, slow, or asleep.

---

## 🛠️ Tech Stack

- **UI & Hosting:** [Streamlit](https://streamlit.io/), [stlite (Pyodide/WebAssembly)](https://github.com/whitphx/stlite), [Cloudflare Workers](https://workers.cloudflare.com/)
- **Control & Scientific Computing:** [python-control](https://python-control.readthedocs.io/), [SciPy](https://scipy.org/), [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/)
- **Interactive Visualization:** [Plotly](https://plotly.com/python/)
- **Testing:** [pytest](https://docs.pytest.org/)

---

## 📬 Contact

For questions, feedback, bug reports, or academic collaboration:
- **Email:** [ayuob@euploading.com](mailto:ayuob@euploading.com)
- **GitHub:** [github.com/aaayyuob/ControlLab-Studio](https://github.com/aaayyuob/ControlLab-Studio)

---

## 📄 License

This project is open source and licensed under the **[MIT License](LICENSE)** — free for students, educators, researchers, and engineers to use, modify, and share.
