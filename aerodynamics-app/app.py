# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# =========================
# PAGE SETUP (must be first)
# =========================
st.set_page_config(page_title="Aeroplane Aerodynamics Simulator", layout="wide")

# =========================
# GLOBAL STYLE (NO WHITE!)
# =========================
st.markdown("""
<style>
/* Light blue + light green gradient (no white) */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(135deg, #cfefff 0%, #d7fbe8 100%);
  color: #0b1f2a;
}

/* Sidebar tinted */
[data-testid="stSidebar"] {
  background: linear-gradient(135deg, #bfe2ff 0%, #c9ffe1 100%);
}

/* Big animated heading: black -> red -> green gradient + bounce */
.big-heading {
  font-size: 4.8rem !important;
  font-weight: 800;
  line-height: 1.1;
  background: linear-gradient(90deg, #000000, #d90429, #007f3b, #000000);
  background-size: 300% 300%;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: gradientShift 4s ease infinite, bounce 1.6s ease-in-out infinite;
  text-align: center;
  letter-spacing: 1px;
  padding: 8px 0 6px;
  margin-bottom: 0.2rem;
}
@keyframes gradientShift {
  0% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
@keyframes bounce {
  0%,100% { transform: translateY(0); }
  50% { transform: translateY(-10px); }
}

/* Section headings */
.sub-heading {
  font-size: 1.6rem;
  font-weight: 700;
  color: #0a6e3a;
  margin: 8px 0 12px;
}

/* Feature cards (translucent, no white) */
.feature-card {
  background: rgba(0, 69, 139, 0.10); /* blue tint */
  border: 1px solid rgba(0, 69, 139, 0.15);
  border-radius: 14px;
  padding: 16px;
  box-shadow: 0 6px 18px rgba(0,0,0,0.08);
}

/* Plot containers (soft tinted panel) */
.plot-wrap {
  background: rgba(0, 127, 59, 0.08); /* green tint */
  border: 1px solid rgba(0, 127, 59, 0.15);
  border-radius: 14px;
  padding: 12px;
  box-shadow: 0 6px 18px rgba(0,0,0,0.08);
}

/* Animated buttons */
.stButton > button {
  background: linear-gradient(90deg, #118ab2, #06d6a0);
  color: #042a2b;
  font-weight: 700;
  border: none;
  border-radius: 12px;
  padding: 0.6rem 1.2rem;
  transition: transform 0.18s ease, box-shadow 0.18s ease, filter 0.18s ease;
}
.stButton > button:hover {
  transform: translateY(-2px) scale(1.03);
  box-shadow: 0 10px 22px rgba(0,0,0,0.18);
  filter: brightness(1.08);
}
.stButton > button:active {
  transform: translateY(0) scale(0.99);
}

/* Info badges without white */
.badge {
  display: inline-block;
  padding: 6px 10px;
  border-radius: 10px;
  margin: 4px 6px 0 0;
  background: rgba(17,138,178,0.15);
  border: 1px solid rgba(17,138,178,0.25);
  font-weight: 700;
  color: #0b3b52;
}
</style>
""", unsafe_allow_html=True)

# ===========
# APP HEADER
# ===========
st.markdown('<div class="big-heading">Aeroplane Aerodynamics Simulator</div>', unsafe_allow_html=True)
st.markdown(
    "###  Explore how **altitude**, **speed**, and **angle of attack** change lift, drag, pressure, and Mach.\n"
    "Use the controls in the sidebar to tweak conditions and see everything update."
)

# ===================
# SIDEBAR CONTROLS
# ===================
st.sidebar.header(" Flight Conditions")
altitude = st.sidebar.slider("Altitude (m)", 0, 20000, 5000, 500)
velocity = st.sidebar.slider("True Airspeed (m/s)", 50, 400, 210, 5)
aoa_deg = st.sidebar.slider("Angle of Attack (°)", 0, 18, 6, 1)
wing_area = st.sidebar.slider("Wing Area S (m²)", 10, 250, 38, 1)
weight_N = st.sidebar.slider("Aircraft Weight W (N)", 20000, 300000, 90000, 1000)

# Optional ISA tweak (temperature offset)
isa_delta_T = st.sidebar.slider("Temperature Deviation from ISA (°C)", -20, 20, 0, 1)

# ===============
# CORE PHYSICS
# ===============
# ISA (troposphere + lower stratosphere simple)
R = 287.05
GAMMA = 1.4
g = 9.80665
T0 = 288.15 + isa_delta_T  # include delta
P0 = 101325.0
L = 0.0065

def isa_atmosphere(h):
    if h <= 11000:
        T = T0 - L*h
        P = P0 * (T/T0)**(g/(R*L))
    else:
        T = T0 - L*11000.0
        P_11 = P0 * (T/T0)**(g/(R*L))
        P = P_11 * np.exp(-g*(h-11000)/(R*T))
    rho = P/(R*T)
    a = np.sqrt(GAMMA*R*T)
    return P, T, rho, a

P, T, rho, a = isa_atmosphere(altitude)
Mach = velocity / a

# Aerodynamics (simple linear lift curve + parabolic drag)
aoa_rad = np.radians(aoa_deg)
Cl = 2*np.pi*aoa_rad                                  # thin airfoil approx (pre-stall)
Cd0 = 0.02                                            # zero-lift drag
AR = 8.5                                              # aspect ratio (typical single-aisle)
k = 1/(np.pi*AR*0.8)                                  # induced drag factor (e≈0.8)
Cd = Cd0 + k*Cl**2

q = 0.5 * rho * velocity**2                           # dynamic pressure
Lift = q * wing_area * Cl
Drag = q * wing_area * Cd

# ===============
# FEATURE BLOCKS
# ===============
st.markdown('<div class="sub-heading"> Quick Feature Calculators</div>', unsafe_allow_html=True)
fc1, fc2 = st.columns(2)

with fc1:
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.markdown("#### 🛫 Lift & Stall Speed")
    st.markdown(
        f"<span class='badge'>ρ: {rho:.3f} kg/m³</span>"
        f"<span class='badge'>q: {q:,.0f} Pa</span>"
        f"<span class='badge'>Cl: {Cl:.2f}</span>",
        unsafe_allow_html=True
    )
    # Stall: Vs = sqrt(2W/(ρ S Cl_max)) – assume a reasonable Cl_max
    Cl_max = 1.5
    Vs = np.sqrt((2*weight_N)/(rho*wing_area*Cl_max))
    st.write(f"**Estimated Stall Speed (Cl_max={Cl_max:.1f})**: `{Vs:.1f} m/s`")
    st.write(f"**Current Lift**: `{Lift/1000:.1f} kN` &nbsp;|&nbsp; **Current Drag**: `{Drag/1000:.1f} kN`")
    if st.button("Recalculate Lift/Drag"):
        st.success("Lift/Drag updated using current controls (auto-updates anyway).")
    st.markdown('</div>', unsafe_allow_html=True)

with fc2:
    st.markdown('<div class="feature-card">', unsafe_allow_html=True)
    st.markdown("#### 🌡️ ISA Air Density & Dynamic Pressure")
    st.write(f"**Pressure (P):** `{P/1000:.1f} kPa`  |  **Temperature (T):** `{T:.1f} K`")
    st.write(f"**Speed of Sound (a):** `{a:.1f} m/s`  |  **Mach:** `{Mach:.2f}`")
    st.write(f"**Dynamic Pressure (q):** `{q:,.0f} Pa`")
    if st.button(" Snapshot Metrics"):
        st.info("Snapshot saved in memory (for this run).")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# ====================================
# HELPER: CREATE NON-WHITE FIGURE AXES
# ====================================
def make_fig_ax(bg_hex="#cfefff"):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.patch.set_facecolor(bg_hex)   # figure background (no white)
    ax.set_facecolor(bg_hex)          # axes background (no white)
    ax.grid(True, linestyle="--", alpha=0.35, color="#0b1f2a")
    for spine in ax.spines.values():
        spine.set_color("#0b1f2a")
    ax.tick_params(colors="#0b1f2a")
    return fig, ax

# =========
# GRAPHS
# =========
st.markdown('<div class="sub-heading"> Visualizations</div>', unsafe_allow_html=True)

# 1) Lift vs Velocity
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    vel_range = np.linspace(50, 400, 120)
    lift_curve = 0.5 * rho * vel_range**2 * wing_area * Cl
    fig1, ax1 = make_fig_ax("#cfefff")  # light blue
    ax1.plot(vel_range, lift_curve/1000, linewidth=2.5, color="#d90429")
    ax1.set_title("Lift vs Velocity", color="#0b1f2a", fontsize=14)
    ax1.set_xlabel("Velocity (m/s)", color="#0b1f2a")
    ax1.set_ylabel("Lift (kN)", color="#0b1f2a")
    st.pyplot(fig1, use_container_width=True)
    st.markdown(
        "**Explanation:** Lift scales with dynamic pressure `q = ½ρV²`. "
        "At fixed altitude and AoA, doubling speed **quadruples** lift."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# 2) Drag vs Velocity
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    drag_curve = 0.5 * rho * vel_range**2 * wing_area * (Cd0 + k*Cl**2)
    fig2, ax2 = make_fig_ax("#d7fbe8")  # light green
    ax2.plot(vel_range, drag_curve/1000, linewidth=2.5, color="#007f3b")
    ax2.set_title("Drag vs Velocity", color="#0b1f2a", fontsize=14)
    ax2.set_xlabel("Velocity (m/s)", color="#0b1f2a")
    ax2.set_ylabel("Drag (kN)", color="#0b1f2a")
    st.pyplot(fig2, use_container_width=True)
    st.markdown(
        "**Explanation:** Parasite drag grows with `V²`. Induced drag (from lift) falls as speed rises. "
        "Total drag typically shows a **U-shape** with a minimum at an efficient cruise speed."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# 3) Pressure vs Altitude (ISA)
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    alt_range = np.linspace(0, 20000, 150)
    P_alt, T_alt, rho_alt, a_alt = [], [], [], []
    for h in alt_range:
        P_h, T_h, rho_h, a_h = isa_atmosphere(h)
        P_alt.append(P_h); T_alt.append(T_h); rho_alt.append(rho_h); a_alt.append(a_h)
    P_alt = np.array(P_alt)/1000  # kPa
    fig3, ax3 = make_fig_ax("#cfefff")
    ax3.plot(alt_range, P_alt, linewidth=2.5, color="#118ab2")
    ax3.set_title("Static Pressure vs Altitude (ISA)", color="#0b1f2a", fontsize=14)
    ax3.set_xlabel("Altitude (m)", color="#0b1f2a")
    ax3.set_ylabel("Pressure (kPa)", color="#0b1f2a")
    st.pyplot(fig3, use_container_width=True)
    st.markdown(
        "**Explanation:** Atmospheric pressure **drops** with altitude. "
        "Lower pressure/density reduces lift for the same speed and AoA."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# 4) Lift vs Angle of Attack
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    aoa_plot = np.linspace(0, 18, 91)
    Cl_plot = 2*np.pi*np.radians(aoa_plot)
    lift_aoa = 0.5 * rho * velocity**2 * wing_area * Cl_plot
    fig4, ax4 = make_fig_ax("#d7fbe8")
    ax4.plot(aoa_plot, lift_aoa/1000, linewidth=2.5, color="#0b3b52")
    ax4.axvline(16, color="#d90429", linestyle="--", linewidth=2, label="Typical Stall AoA")
    ax4.legend(facecolor="#d7fbe8")
    ax4.set_title("Lift vs Angle of Attack", color="#0b1f2a", fontsize=14)
    ax4.set_xlabel("Angle of Attack (°)", color="#0b1f2a")
    ax4.set_ylabel("Lift (kN)", color="#0b1f2a")
    st.pyplot(fig4, use_container_width=True)
    st.markdown(
        "**Explanation:** Lift rises roughly **linearly** with AoA until near stall (≈14–18° for many wings), "
        "after which lift collapses due to flow separation."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# 5) Air Density vs Altitude
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    fig5, ax5 = make_fig_ax("#cfefff")
    ax5.plot(alt_range, rho_alt, linewidth=2.5, color="#06d6a0")
    ax5.set_title("Air Density vs Altitude (ISA)", color="#0b1f2a", fontsize=14)
    ax5.set_xlabel("Altitude (m)", color="#0b1f2a")
    ax5.set_ylabel("Density (kg/m³)", color="#0b1f2a")
    st.pyplot(fig5, use_container_width=True)
    st.markdown(
        "**Explanation:** Density decreases with altitude. Lower density means **less q (½ρV²)** for the same V, "
        "so aircraft need **higher speeds** to generate the same lift."
    )
    st.markdown('</div>', unsafe_allow_html=True)

# 6) Mach Number vs Velocity (at current altitude)
with st.container():
    st.markdown('<div class="plot-wrap">', unsafe_allow_html=True)
    vel_range2 = np.linspace(50, 400, 120)
    Mach_curve = vel_range2 / a
    fig6, ax6 = make_fig_ax("#d7fbe8")
    ax6.plot(vel_range2, Mach_curve, linewidth=2.5, color="#ff7f11")
    ax6.axhline(1.0, color="#d90429", linestyle="--", linewidth=2, label="Mach 1")
    ax6.legend(facecolor="#d7fbe8")
    ax6.set_title("Mach Number vs Velocity (current altitude)", color="#0b1f2a", fontsize=14)
    ax6.set_xlabel("Velocity (m/s)", color="#0b1f2a")
    ax6.set_ylabel("Mach", color="#0b1f2a")
    st.pyplot(fig6, use_container_width=True)
    st.markdown(
        "**Explanation:** At the current altitude, the local speed of sound is "
        f"`a = {a:.1f} m/s`. As velocity approaches `a`, compressibility effects grow and "
        "wave drag increases dramatically near **Mach 1**."
    )
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")

# =========
# THEORY
# =========
st.markdown('<div class="sub-heading"> Aerodynamics Theory</div>', unsafe_allow_html=True)
with st.expander("Show/Hide Theory"):
    st.markdown(r"""
**International Standard Atmosphere (ISA)**  
For altitude \(h\) (troposphere):
\[
T(h) = T_0 - Lh,\quad
P(h) = P_0 \left(\frac{T(h)}{T_0}\right)^{\frac{g}{RL}},\quad
\rho(h) = \frac{P(h)}{RT(h)},\quad
a(h) = \sqrt{\gamma RT(h)}
\]

**Dynamic Pressure**  
\[
q = \frac{1}{2}\rho V^2
\]

**Lift & Drag (simplified)**  
\[
L = q\,S\,C_L,\quad D = q\,S\,C_D
\]
For a thin airfoil at small angles (pre-stall):
\[
C_L \approx 2\pi \alpha \quad (\alpha \text{ in radians})
\]
A common drag model:
\[
C_D = C_{D0} + k\,C_L^2, \quad k = \frac{1}{\pi ARe}
\]

**Mach Number**  
\[
M = \frac{V}{a},\quad a = \sqrt{\gamma RT}
\]

**Stall Speed** (assuming \(C_{L,\max}\)):
\[
V_s = \sqrt{\frac{2W}{\rho S C_{L,\max}}}
\]
""")

# =========
# FOOTER
# =========
st.markdown(
    "<p style='text-align:center; font-weight:700; color:#0b3b52;'>Made by Bilal Waseem </p>",
    unsafe_allow_html=True
)
