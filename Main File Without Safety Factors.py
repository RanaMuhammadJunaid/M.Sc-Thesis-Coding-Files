"""
COMPOSITE BEAM – SIMPLY SUPPORTED (POINT LOAD AT MIDSPAN)
Standards & References:
 - EN 1994-1-1:2004 (Eurocode 4), §§ 6.2.1, 6.6.3.1, Annex B
 - Johnson, R.P. (2018). Composite Structures of Steel and Concrete, 4th Ed.
 - Oehlers & Bradford (1995). Composite Steel and Concrete Structural Members
Author: Rana Muhammad Junaid
"""

import numpy as np
import matplotlib.pyplot as plt
RUN_TAG = "NO_SAFETY"  
OUTDIR = "compare_oneL"

# All key formulas are taken from Eurocodes and peer-reviewed papers.
# 1) Slip modulus per stud (initial stiffness):
#    k_stud = 100 * d^2 * sqrt(f_ck)   [N/mm]   (EN 1994-1-1 Annex B, push-out)  ← EC4 Annex B
#    Source: EN 1994-1-1:2004, Annex B (standard push test and slip modulus).
#
# 2) Stud design shear resistance (solid slab, no decking):
#    P_Rd = min( 0.8 f_uk * (pi d^2/4),   0.29 * alpha * d^2 * sqrt(f_ck * E_cm) ) / gamma_V
#    with alpha = 1.0 when h/d >= 4 (our case).
#    Sources: EN 1994-1-1 Eq. (6.18) & (6.19); Designers’ Guide to EN 1994-1-1/-2.
#
# 3) Concrete modulus:
#    E_cm = 22 * (f_cm/10)^0.3 [GPa], with f_cm = f_ck + 8  (EN 1992-1-1 §3.1.3)
#
# 4) Fatigue degradation of stiffness: (We don't use this anymore)
#    Oehlers & Coughlan observed a ~linear loss of stud stiffness with fatigue life.
#    We use: k(N) = k0 * max(0, 1 - N/Nf).  (linear in cycles to failure Nf)
#    Nf calibrated for phi=22 mm studs in C35 from Xu et al. fatigue push-out (≈ 2.87–3.28 million cycles).
#    Here we take Nf = 3.10e6 cycles and show curves at N = 1.55e6 cycles (mid-life).
# 5) Poorly-welded / initial damage reduction on stiffness:(30 % is just an assumption)
#    Literature shows different reductions in shear capacity and stiffness with initial damage / weld defects.
#    We adopt alpha_poor = 0.70 (≈30% stiffness reduction) as a moderate value.

# 6) Plastic slip (fatigue slip) is calculated from the Hanswille & Porsch (2009) paper Formula.
#
# 7) Deflections are calculated based on kinematic relationships and then moments due to fatigue slip is calculated.
# References:
#  - EN 1994-1-1:2004 Annex B (slip modulus; push-out)
#  - EN 1994-1-1 Eq. (6.18)–(6.19) / Designers’ Guide (stud resistance; alpha=1 for h/d≥4)
#  - EN 1992-1-1 §3.1.3 (E_cm formula)
#  - Oehlers & Coughlan (1986/1990): linear stiffness–life trend under fatigue
#  - Xu et al. (2021, Applied Sciences): 22 mm studs, C35, fatigue lives ~2.9–3.3 million cycles
#  - Qi et al. (2017): initial damage/weld-defect study; stiffness decreases with damage; capacity drop 8–57%
# ============================================================

# === INPUT PARAMETERS ===
L = float(input("Enter span length L [m]: "))

# --- MATERIALS ---
E_c = 34e9       # Concrete C35/45 [Pa]
E_s = 210e9      # Steel S355 [Pa]
f_ck = 35.0      # MPa (cylinder strength)
fy = 355e6       # Pa (S355 characteristic yield strength)

# EC2 modulus for resistance calc (GPa → Pa later)
f_cm = f_ck + 8.0                             # MPa (EN 1992-1-1 §3.1.2(6))
E_cm_GPa = 22.0 * (f_cm/10.0)**0.3            # GPa (EN 1992-1-1 §3.1.3)
E_cm = E_cm_GPa * 1e9                         # Pa

# --- GEOMETRY ---
t_c = 0.20       # concrete slab thickness [m]
b_eff = (L/8)    # effective width ~ L/8 for simply supported beam case

# --- SHEAR STUDS / LAYOUT ---
d_stud = 0.022   # stud diameter [m]
h_stud = 0.125    #  Porsch stud height [m] (100 mm; h/d >= 4.0 → alpha = 1.0 in EC4 resistance)
s_stud = 0.20    # longitudinal spacing [m]
n_stud = 2       # studs per group (two rows)

# # --- STEEL SECTION: HEB 300 (S355) ---
# A_s = 0.01491      # m^2 (Cross-Sectional Area)
# # All the values below are taken for the strong axis
# I_s = 2.517e-4     # m^4 (Moment of Inertia, Iy)
# W_el_s = 1.68e-3   # m^3 (Elastic Section Modulus, Wel,y)
# W_pl_s = 1.87e-3   # m^3 (Plastic Section Modulus, Wpl,y)
# h_s = 0.30         # m (Total Height)
# weight_s = 117 * 9.81   # N/m (Self-weight per linear meter, 117 kg/m * g)

# # --- STEEL SECTION: HEB 450 (S355) ---
# A_s = 0.0218      # m^2 (Cross-Sectional Area)
# # All the values below are taken for the strong axis
# I_s = 7.989e-4     # m^4 (Moment of Inertia, Iy)
# W_el_s = 3.550e-3   # m^3 (Elastic Section Modulus, Wel,y)
# W_pl_s = 3.982e-3   # m^3 (Plastic Section Modulus, Wpl,y)
# h_s = 0.450         # m (Total Height)
# weight_s = 171*9.81   # N/m (Self-weight per linear meter)


# --- STEEL SECTION: HEB 500 (S355) ---
A_s = 0.02386      # m^2 (Cross-Sectional Area)
# All the values below are taken for the strong axis
I_s = 1.072e-3     # m^4 (Moment of Inertia, Iy)
W_el_s = 4.290e-3   # m^3 (Elastic Section Modulus, Wel,y)
W_pl_s = 4.810e-3   # m^3 (Plastic Section Modulus, Wpl,y)
h_s = 0.50         # m (Total Height)
weight_s = 1834   # N/m (Self-weight per linear meter)

# === CONCRETE SECTION ===
A_c = b_eff * t_c
I_c = b_eff * t_c**3 / 12
y_c_centroid = h_s/2 + t_c/2  # approximate centroid distance [m] (Ask Nina)

# === PER-STUD SLIP MODULUS (EC4 Annex B) ===
# k_stud_good in N/mm per stud
k_stud_good_N_per_mm = 100.0 * (d_stud*1e3)**2 * np.sqrt(f_ck)   # EN 1994-1-1 Annex B
# distributed (per unit length) stiffness for beam model: convert N/mm → N/m, apply rows/spacing
k_stud_good_N_per_m = k_stud_good_N_per_mm * 1e3       # N/m per stud
k_s_good = (n_stud * k_stud_good_N_per_m) / s_stud     # N/m^2 (distributed in stud group)

# === STUD RESISTANCE P_Rd (per stud), EC4 Eq. 6.18–6.19 ===
f_uk = 450e6                      # Pa (typical headed stud ultimate tensile strength)
gamma_Vs = 1.25                   # EC4 partial factor (steel-governed)
gamma_Vc = 1.50                   # EC4 partial factor (concrete-governed)
alpha = 1.0 if (h_stud / d_stud) >= 4.0 else (0.2*(h_stud/d_stud + 1.0))  # α per EC4
A_stud = np.pi * (d_stud**2) / 4.0      # m^2

P_Rd_steel = 0.8 * f_uk * A_stud 
P_Rd_conc  = 0.29 * alpha * (d_stud**2) * np.sqrt((f_ck*1e6) * E_cm)   # (Pa*Pa)^0.5 → N
P_Rd = min(P_Rd_steel, P_Rd_conc) / 1e3      # kN per stud

# === TARGET POINT LOAD P: COMBINED SHEAR + BENDING (M_Rd) ====================
# Step 1 – Shear-controlled load from stud criterion (as before)

K_s = 0.60  # National Annex working factor for service/fatigue

# P_Rd is per stud in kN; result P_shear_kN is the allowable point load [kN]
P_shear_kN = (2 * y_c_centroid * K_s * P_Rd * n_stud) / (s_stud)  # [kN]

# Step 2 – Bending-controlled load from plastic resistance M_pl,Rd of the composite section

# Design parameters for bending check (must be consistent with plastic_check)
fy        = 355e6     # Pa
gamma_M0  = 1.00
alpha_cc  = 0.85
gamma_c   = 1.50
gamma_G   = 1.00      # ULS factor for self-weight
gamma_Q   = 1.00      # ULS factor for point load

f_yd = fy / gamma_M0           # Pa
f_cd = (f_ck * 1e6) / gamma_c  # Pa (0.85 applied explicitly below)

# HEB 450 compression geometry 
b_f = 0.300   # m  flange width
t_f = 0.026   # m  flange thickness
t_w = 0.014   # m  web thickness
# Resultant in steel (tension)
Ns = A_s * f_yd                              # [N]

# Trial PNA in slab
xp_trial = Ns / (0.85 * f_cd * b_eff)        # [m] from slab top
ys_from_top = t_c + h_s / 2.0                # [m]

if xp_trial <= t_c + 1e-12:
    # --- PNA in slab ---
    Nc = 0.85 * f_cd * b_eff * xp_trial      # [N]
    xc_from_top = xp_trial / 2.0             # [m]
    z_pl = ys_from_top - xc_from_top         # [m]
    M_Rd = Ns * z_pl                         # [N·m]
else:
    # --- PNA in steel (slab fully in compression) ---
    Nc = 0.85 * f_cd * b_eff * t_c           # [N]
    Npress = Ns - Nc                         # [N] steel compression at 2·f_yd
    y_top_steel = t_c                        # [m]

    # Capacity of top flange at 2·f_yd
    cap_flange = 2.0 * f_yd * b_f * t_f      # [N]
    if Npress <= cap_flange + 1e-12:
        # compression only in flange
        h_star = Npress / (2.0 * f_yd * b_f)          # [m]
        y_press = y_top_steel + h_star / 2.0          # [m]
    else:
        # flange + web compression block
        N_in_web = Npress - cap_flange                # [N]
        h_web = N_in_web / (2.0 * f_yd * t_w)         # [m]
        h_star = t_f + h_web                          # [m]

        y_flange_c = y_top_steel + t_f / 2.0          # [m]
        y_web_top  = y_top_steel + t_f                # [m]
        y_web_c    = y_web_top + h_web / 2.0          # [m]

        Aeq_flange = b_f * t_f
        Aeq_web    = t_w * h_web
        y_press = (Aeq_flange * y_flange_c + Aeq_web * y_web_c) / (Aeq_flange + Aeq_web)

    # plastic moment from resultants about slab top
    xc_from_top = t_c / 2.0                           # [m]
    M_Rd = (Ns * ys_from_top) + (Nc * xc_from_top) - (Npress * y_press)  # [N·m]

# Self-weight moment (ULS)
M_G = gamma_G * weight_s * L**2 / 8.0                 # [N·m]

# Bending-controlled point load P_MRd such that M_Ed = M_Rd:
# M_Ed = gamma_Q * P * L / 4 + M_G
P_MRd_N  = (4.0 * (M_Rd - M_G)) / (gamma_Q * L)       # [N]
P_MRd_kN = max(0.0, P_MRd_N / 1e3)                    # [kN]

# Step 3 – Combined design load: minimum of shear-controlled & bending-controlled, then 95%

P_max_kN    = min(P_shear_kN, P_MRd_kN)
P_design_kN = 0.95 * P_max_kN
P            = P_design_kN * 1e3                      # [N] <-- this P is used everywhere below

print("\n=== SERVICE / ULS COMBINED TARGET POINT LOAD ===")
print("Shear-based limit (studs, service/fatigue):")
print(f"  P_shear* = {P_shear_kN:.2f} kN (S_stud = K_s · P_Rd)")

print("\nBending-based limit (plastic M_Rd, ULS):")
print(f"  M_Rd,pl  = {M_Rd/1e3:.1f} kN·m")
print(f"  P_M,Rd*  = {P_MRd_kN:.2f} kN (from M_Rd and span L)")

print("\nCombined design load with 0.95 factor:")
print(f"  Governing P_max*   = {P_max_kN:.2f} kN  (min of shear & bending)")
print(f"  Applied P_design   = {P_design_kN:.2f} kN  (0.95 · P_max*)")


# P_u0 (Static Capacity, WITHOUT safety factors - for Hanswille formula)
P_u0_steel = 0.8 * f_uk * A_stud
P_u0_conc  = 0.29 * alpha * d_stud**2 * np.sqrt((f_ck*1e6)*E_cm)
P_u0       = min(P_u0_steel, P_u0_conc)  # [N]
Pu0_kN = P_u0 / 1e3  # [kN]

# PLASTIC SLIP δ_pl,N (Hanswille) 
# Using image 9 of Hanswille & Porsch (2009):
# δ_pl,N = D1 * ( (N/Nf) / (1 - N/Nf) )^(1/D2)
# D1 = 0.049 * exp(5.04 * (Pmax/Pu0))
# ξ  = (Pmax - 0.5 ΔP)/Pu0
# D2 = 24.865 ξ² - 11.522 ξ + 3.054
# Design assumption (can be tuned or replaced by exact test parameters):
ratio_N_over_Nf = 15/30.0  # N/Nf,cal (Mid-Life Fatigue)
Pmax_kN   = K_s * P_Rd               # Pmax ≈ Ks Pu0 (service)
DeltaP_kN = 0.45 * Pmax_kN              # assume ΔP ≈ 0.45 Pmax (fatigue range)

D1 = 0.049 * np.exp(5.04 * (Pmax_kN / Pu0_kN))
xi = (Pmax_kN - 0.5*DeltaP_kN) / Pu0_kN
D2 = 24.865*xi**2 - 11.522*xi + 3.054

ratio = ratio_N_over_Nf
delta_pl_N_mm = D1 * (ratio / (1.0 - ratio))**(1.0 / D2)

print(f"Plastic slip from fatigue (Hanswille): δ_pl,N ≈ {delta_pl_N_mm:.3f} mm\n") 

# Deflection and Bending Moment from the Fatigue Slip

# 1. Geometric properties
# h_c is the distance between centroids of steel and concrete
h_c = (h_s / 2.0) + (t_c / 2.0)

# 2. Total Slip (Δu) – use value from Hanswille model
Delta_u = delta_pl_N_mm / 1000.0  # [m] (mm → m)

if Delta_u > 0.0:
    delta_psi = 2.0 * Delta_u / h_c            # [rad]
    kappa_fatigue = delta_psi     # [1/m]
else:
    delta_psi = 0.0
    kappa_fatigue = 0.0

# 4. Downward deflection at midspan from rotation (triangle relation)
#    Δw = (L/2) · tan(Δψ)
w_fatigue = 0.5 * L * np.tan(delta_psi)      # [m]

# 5. Reverse Calculate Bending Moment (M_fatigue) at midspan
#    M_fatigue = E_s I_s κ_fatigue
M_fatigue = E_s * I_s * kappa_fatigue       # [N·m]

# 5a. Steel stress & utilisation from slip moment only
sigma_s_slip_Pa = M_fatigue / W_el_s if W_el_s > 0.0 else 0.0   # [Pa]
sigma_s_slip_MPa = sigma_s_slip_Pa / 1e6                        # [MPa]
steel_capacity_MPa = fy / 1e6                                   # fy in MPa
util_steel_slip = (sigma_s_slip_MPa / steel_capacity_MPa) if steel_capacity_MPa > 0.0 else 0.0

print("\n=== FATIGUE INDUCED EFFECTS (Reverse Calculation) ===")
print(f"Initial Plastic Slip (Delta u)   = {delta_pl_N_mm:.3f} mm")
print(f"Rotation difference Δψ(midspan)  = {delta_psi:.6f} rad")
print(f"Induced Curvature (kappa)        = {kappa_fatigue:.6f} 1/m")
print(f"Derived Midspan Deflection (w)   = {w_fatigue*1000:.3f} mm")
print(f"Moment carried by Steel (M_fat)  = {M_fatigue/1000:.2f} kNm")
print(f"Steel stress from slip moment    = {sigma_s_slip_MPa:.2f} MPa")
print(f"Steel utilisation from slip only = {util_steel_slip:.3f} of fy")
print("Note: This M_fatigue is already carried by the steel and is removed from the external load for the composite part.")

# Update the 'Rest' Moment for the summary (Superposition)
# M_rest is the moment the composite section must carry *after* steel has taken M_fatigue
# External Moment (M_ext) = P*L/4 + weight (Point load max moment + self weight)
M_ext_mid = (P * L / 4.0) + (weight_s * L**2 / 8.0)   # [N·m]
M_rest_composite = max(0.0, M_ext_mid - M_fatigue)    # [N·m]

# Composite stiffness for the rest load (springs still active)
eta_good = 1.0 / (1.0 + (np.pi**2 * E_s * I_s) / (k_s_good * L**2))
EI_composite = E_s * I_s + E_c * I_c + eta_good * E_s * A_s * h_c**2  # [N·m²]

# 6. Steel stress from the "rest" moment on the composite section
#    κ_rest = M_rest / (E·I_composite)
if EI_composite > 0.0:
    kappa_rest = M_rest_composite / EI_composite          # [1/m]
    y_s_rel = -h_c / 2.0                                   # [m] approx. steel fibre distance
    sigma_s_rest_Pa = E_s * kappa_rest * abs(y_s_rel)      # [Pa]
else:
    kappa_rest = 0.0
    sigma_s_rest_Pa = 0.0

sigma_s_rest_MPa = sigma_s_rest_Pa / 1e6                   # [MPa]
sigma_s_total_MPa = sigma_s_slip_MPa + sigma_s_rest_MPa    # [MPa]
util_steel_rest = (sigma_s_rest_MPa / steel_capacity_MPa) if steel_capacity_MPa > 0.0 else 0.0
util_steel_total = (sigma_s_total_MPa / steel_capacity_MPa) if steel_capacity_MPa > 0.0 else 0.0

# 7. Additional elastic deflection for the rest load only
#    Treat remaining moment as coming from an equivalent midspan point load.
if L > 0.0:
    P_rest_equiv = 4.0 * M_rest_composite / L   # [N]
else:
    P_rest_equiv = 0.0

w_rest_elastic = (P_rest_equiv * L**3) / (48.0 * EI_composite) if EI_composite > 0.0 else 0.0  # [m]

# Total deflection in fatigue case = slip-induced + elastic from rest load
w_total_fatigue_case = w_fatigue + w_rest_elastic

print(f"\nExternal Moment (M_ext)              = {M_ext_mid/1000:.2f} kNm")
print(f"Remaining Moment for Composite (M_R) = {M_rest_composite/1000:.2f} kNm")
print(f"Steel stress from rest load          = {sigma_s_rest_MPa:.2f} MPa")
print(f"Total steel stress (slip + rest)     = {sigma_s_total_MPa:.2f} MPa")
print(f"Steel utilisation from rest load     = {util_steel_rest:.3f}")
print(f"Total steel utilisation (slip+rest)  = {util_steel_total:.3f}")
print(f"Total Deflection (w_fat + w_el)      = {w_total_fatigue_case*1000:.3f} mm")
print("=======================================================\n")

# === BENDING MOMENT DIAGRAM: external vs slip vs rest (composite) ===========

def bending_moment_field(P_point, w_uniform, L_span, x_vec):
    """
    Simply supported beam:
      - point load P_point at midspan
      - uniform load w_uniform over the whole span
    Returns bending moment M(x) [N·m].
    """
    # Point load part (symmetric triangle)
    M_P = np.where(
        x_vec <= L_span / 2.0,
        0.5 * P_point * x_vec,               # 0 ≤ x ≤ L/2
        0.5 * P_point * (L_span - x_vec)     # L/2 ≤ x ≤ L
    )

    # Uniform load part: M_w(x) = w x (L − x) / 2
    M_w = w_uniform * x_vec * (L_span - x_vec) / 2.0

    return M_P + M_w


# x-grid for diagrams
x_bmd = np.linspace(0.0, L, 400)

# External bending moment (P + self-weight)
M_ext_x = bending_moment_field(P, weight_s, L, x_bmd)        # [N·m]

# Scale factor so that midspan of "rest" diagram = M_rest_composite
if M_ext_mid > 0.0:
    factor_rest = M_rest_composite / M_ext_mid
else:
    factor_rest = 0.0

# Moment seen by composite part (springs) and moment carried by steel (slip)
M_rest_x = factor_rest * M_ext_x                             # [N·m]
M_slip_x = M_ext_x - M_rest_x                                # [N·m]

# Sanity check: at midspan, M_slip ≈ M_fatigue
# (Not printed, but useful if you want to debug)
# print("Check M_slip(mid) vs M_fatigue: ",
#       M_slip_x[len(x_bmd)//2]/1e3, "kNm  vs", M_fatigue/1e3, "kNm")

plt.figure(figsize=(10, 6))
plt.plot(x_bmd, M_ext_x/1e3, label="External M(x): P + self-weight", linewidth=2.0)
plt.plot(x_bmd, M_rest_x/1e3, label="Moment on composite (rest)", linewidth=2.0)
plt.plot(x_bmd, M_slip_x/1e3, "--", label="Moment carried by steel (slip)", linewidth=2.0)

plt.axhline(0.0, color="k", linewidth=0.8)
plt.xlabel("Span position x [m]")
plt.ylabel("Bending moment M(x) [kNm]")
plt.title("Bending Moment Diagram – external vs slip vs composite rest")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# STIFFNESS REDUCTION DUE TO POORLY WELDED STUDS
# === POOR WELD REDUCTION (initial damage / weld defect literature) ===
alpha_poor = 0.70  # ~30% reduction of initial stiffness

# === FOUR CASES (per-stud initial stiffness basis for load–slip curves) ===
cases = [
    ("Well-welded (baseline)",                 k_stud_good_N_per_mm, 1.0),
    ("Poorly-welded (no fatigue)",             alpha_poor * k_stud_good_N_per_mm, 1.0),
    ("Well-welded + fatigue (mid-life)",       k_stud_good_N_per_mm, 1.0),
    ("Poorly-welded + fatigue (mid-life)",     alpha_poor * k_stud_good_N_per_mm, 1.0),
]

# === CASE-BY-CASE RESPONSE (η, EI_eq, slip, stresses) =======================
def case_response(k_s_case):
    eta = 1.0 / (1.0 + (np.pi**2 * E_s * I_s) / (k_s_case * L**2))
    EI_eq = E_s * I_s + E_c * I_c + eta * E_s * A_s * h_c**2

    # Global effects (point load + self-weight)
    M_max = P * L / 4.0
    w_self = weight_s
    M_self = w_self * L**2 / 8.0
    M_tot = M_max + M_self

    # Midspan deflection
    delta_P    = (P * L**3)            / (48.0  * EI_eq)
    delta_self = (5.0 * w_self * L**4) / (384.0 * EI_eq)
    delta_tot  = delta_P + delta_self

    # Interface slip (uses case-specific k_s)
    s_max = (P * L) / (8.0 * k_s_case)

    # Curvature and fiber stresses
    kappa = M_tot / EI_eq
    y_s = -h_c / 2.0
    y_c = +h_c / 2.0
    sigma_s_MPa = (E_s * kappa * abs(y_s)) / 1e6
    sigma_c_MPa = (E_c * kappa * abs(y_c)) / 1e6

    return dict(eta=eta, EI_eq=EI_eq, M_tot=M_tot, delta_tot=delta_tot,
                s_max=s_max, kappa=kappa,
                sigma_s_MPa=sigma_s_MPa, sigma_c_MPa=sigma_c_MPa)

# Build distributed stiffness for each case from your per-stud list `cases`
k_s_cases = []
for (name, k0_N_per_mm, phi_ret) in cases:
    factor = (k0_N_per_mm / k_stud_good_N_per_mm) * phi_ret
    k_s_cases.append((name, factor * k_s_good))

# Compute responses for all cases
case_results = [(name, ks, case_response(ks)) for (name, ks) in k_s_cases]

# === DEFLECTION SHAPES FOR DIFFERENT STIFFNESS CASES =========================
# Uses EI_eq of each case to show how connector stiffness changes w(x)
# under the same loading (midspan point load P + self-weight).

x_defl_cases = np.linspace(0.0, L, 400)

def deflection_field_case(P_point, L_span, x_vec, w_uniform, EI_eq_case):
    """
    Simply supported beam:
      - point load P_point at midspan
      - uniform load w_uniform over the entire span

    Returns deflection w(x) in [m] for a given equivalent stiffness EI_eq_case.
    """
    x_vec = np.asarray(x_vec)

    # Point load at midspan:
    #  0 <= x <= L/2:   w_P = P x (3L^2 - 4x^2) / (48 E I)
    #  L/2 <= x <= L:   w_P = P (L-x) [3L^2 - 4(L-x)^2] / (48 E I)
    w_point = np.where(
        x_vec <= L_span / 2.0,
        P_point * x_vec * (3.0 * L_span**2 - 4.0 * x_vec**2) / (48.0 * EI_eq_case),
        P_point * (L_span - x_vec)
        * (3.0 * L_span**2 - 4.0 * (L_span - x_vec)**2) / (48.0 * EI_eq_case),
    )

    # Uniform load over span:
    #  w_udl(x) = w x (L^3 - 2Lx^2 + x^3) / (24 E I)
    w_udl = (
        w_uniform
        * x_vec
        * (L_span**3 - 2.0 * L_span * x_vec**2 + x_vec**3)
        / (24.0 * EI_eq_case)
    )

    return w_point + w_udl  # [m]

# index closest to midspan
idx_mid_defl = np.argmin(np.abs(x_defl_cases - L / 2.0))

plt.figure(figsize=(10, 6))
for name, ks, R in case_results:
    w_case = deflection_field_case(P, L, x_defl_cases, weight_s, R["EI_eq"])
    w_mid_mm = w_case[idx_mid_defl] * 1e3  # [mm]

    plt.plot(
        x_defl_cases,
        w_case * 1e3,
        linewidth=2,
        label=f"{name}  (w_mid = {w_mid_mm:.2f} mm)",
    )

plt.xlabel("Span position x [m]")
plt.ylabel("Deflection w(x) [mm]")
plt.title("Deflection shapes for different connector stiffness cases (Interface Slip)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# === BENDING MOMENT DIAGRAMS FOR DIFFERENT STIFFNESS CASES ===================
# Statics (and thus M(x)) depend only on loads + supports, not stiffness.
# The curves overlap for all cases, but are labelled with M_mid so the
# reader immediately sees the actual value.

x_bmd_cases = np.linspace(0.0, L, 400)
M_ext_cases = bending_moment_field(P, weight_s, L, x_bmd_cases)  # [N·m]

# index closest to midspan
idx_mid_bmd = np.argmin(np.abs(x_bmd_cases - L / 2.0))
M_mid_kNm = M_ext_cases[idx_mid_bmd] / 1e3  # [kNm]

plt.figure(figsize=(10, 6))
for name, ks, R in case_results:
    plt.plot(
        x_bmd_cases,
        M_ext_cases / 1e3,
        linewidth=2,
        label=f"{name}  (M_mid = {M_mid_kNm:.1f} kNm)",
    )

plt.axhline(0.0, color="k", linewidth=0.8)
plt.xlabel("Span position x [m]")
plt.ylabel("Bending moment M(x) [kNm]")
plt.title("Bending moment diagrams for different stiffness cases")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()



# === SUMMARY TABLE (unchanged) ==============================================
print("\n=== SUMMARY: Per-case stiffness, interaction, deflection, slip, stresses ===")
hdr = (f"{'Case':38s} {'α·φ':>6} {'k_stud,eff [N/mm]':>18} "
       f"{'k_s,eff [GN/m^2]':>16} {'η':>6} {'EI_eq [GN·m^2]':>16} "
       f"{'δ_total [mm]':>14} {'s_max [mm]':>12} {'σ_s [MPa]':>12} {'σ_c [MPa]':>12}")
print(hdr)
print("-" * len(hdr))

rows = []
for (name_case, k0_N_per_mm, phi_ret), (name_res, ks_eff, R) in zip(cases, case_results):
    factor = (k0_N_per_mm / k_stud_good_N_per_mm) * phi_ret
    kstud_eff = k0_N_per_mm * phi_ret
    EIeq_GNm2 = R["EI_eq"] / 1e9

    print(f"{name_case:38s} {factor:6.3f} {kstud_eff:18.1f} "
          f"{ks_eff/1e9:16.3f} {R['eta']:6.3f} {EIeq_GNm2:16.3f} "
          f"{R['delta_tot']*1e3:14.3f} {R['s_max']*1e3:12.3f} "
          f"{R['sigma_s_MPa']:12.2f} {R['sigma_c_MPa']:12.2f}")

    rows.append([
        name_case,
        f"{factor:.6f}",
        f"{kstud_eff:.3f}",
        f"{ks_eff:.6e}",
        f"{R['eta']:.6f}",
        f"{R['EI_eq']:.6e}",
        f"{R['delta_tot']*1e3:.3f}",
        f"{R['s_max']*1e3:.3f}",
        f"{R['sigma_s_MPa']:.3f}",
        f"{R['sigma_c_MPa']:.3f}",
    ])

# Optional: write to CSV for documentation/repro
import csv
with open("case_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "Case", "alpha_phi_factor [-]",
        "k_stud_eff [N/mm]", "k_s_eff [N/m^2]",
        "eta [-]", "EI_eq [N·m^2]",
        "delta_total [mm]", "s_max [mm]",
        "sigma_steel [MPa]", "sigma_concrete [MPa]"
    ])
    w.writerows(rows)
print("Saved: case_summary.csv")


# === PRINT PER-CASE TABLE =====================================================
print("\n=== CASE-BY-CASE RESULTS (stiffness, η, EI_eq, stresses, slip) ===")
print(f"Span L = {L:.2f} m, Midspan point load P = {P/1e3:.2f} kN")
print(f"Concrete area A_c = {A_c:.4f} m², Concrete inertia I_c = {I_c:.4e} m⁴")
print(f"EC4 baseline distributed stiffness k_s_good = {k_s_good/1e9:.3f}×10^9 N/m²")
print(f"Stud resistance P_Rd (per stud) = {P_Rd:.1f} kN\n")

for name, ks, R in case_results:
    print(f"--- {name} ---")
    print(f"k_s (distributed)               = {ks/1e9:.3f}×10^9 N/m²")
    print(f"η (degree of interaction)       = {R['eta']:.3f}")
    print(f"E·I_eq                          = {R['EI_eq']/1e8:.3f}×10^8 N·m²")
    print(f"Max bending moment (incl. self) = {R['M_tot']/1e3:.2f} kN·m")
    print(f"Midspan deflection δ_total      = {R['delta_tot']*1e3:.3f} mm")
    print(f"Interface slip s_max            = {R['s_max']*1e3:.3f} mm")
    print(f"Steel stress σ_s                = {R['sigma_s_MPa']:.2f} MPa")
    print(f"Concrete stress σ_c             = {R['sigma_c_MPa']:.2f} MPa\n")


# === PLASTIC SECTION CHECK (PNA in slab) + SAFETY (ULS) =====================
# Using the same TUM slide formulas:
#   Ns = A_s * f_yd  (steel in full tension at design yield)
#   Nc = 0.85 * f_cd * b_eff * x_p  (rectangular concrete block)
#   Equilibrium: Ns = Nc  ->  x_p = Ns / (0.85 f_cd b_eff)
# Plastic lever arm: z = y_s - x_c,  with y_s = t_c + h_s/2  and x_c = x_p/2
# Plastic resistance: M_pl,Rd = Ns * z   (valid only if x_p <= t_c)

# ---- plastic resistance (valid only if xp <= t_c)
b_f = 0.300   # m  flange width
t_f = 0.026   # m  flange thickness
t_w = 0.014   # m  web thickness
# ---------------------------------------------------------------------------------------------------

# === PLASTIC SECTION CHECK (auto NA)
# S355: fy = 355 MPa  → set design strengths/partial factors per your NA:
fy        = 355e6   # Pa (characteristic yield)
gamma_M0  = 1.00    # steel partial factor for resistance
alpha_cc  = 0.85    # EC2 coefficient
gamma_c   = 1.50    # concrete partial factor
gamma_G   = 1.00    # ULS factor for self-weight (set per EN 1990/NA)
gamma_Q   = 1.00    # ULS factor for point load
alpha_cc = 0.85   # Long-term effect coefficient (Eurocode 2)

f_yd = fy / gamma_M0
f_cd = alpha_cc * (f_ck * 1e6) / gamma_c  # [Pa] Design concrete strength (includes 0.85)

def plastic_check():
    """
    Returns a dict with:
      regime: 'PNA_in_slab' or 'PNA_in_steel'
      xp: PNA depth from slab top [m] (if in slab) else None
      h_star: height of steel compression block [m] (if in steel) else 0
      y_press: centroid of steel compression block from slab top [m] (if in steel) else None
      Ns, Nc, Npress: resultants [N]
      Mpl_Rd: plastic resistance [N·m]
      M_Ed: ULS design moment [N·m]
      util: M_Ed / Mpl_Rd [-]
    """
    Ns = A_s * f_yd                       # steel tension resultant
    # try PNA in slab
    xp = Ns / (0.85 * f_cd * b_eff)       # m from slab top
    ys_from_top = t_c + h_s/2.0           # steel resultant loc. from slab top

    if xp <= t_c + 1e-12:
        # slab governs (slide model)
        Nc = 0.85 * f_cd * b_eff * xp
        xc_from_top = xp / 2.0
        z_pl = ys_from_top - xc_from_top
        Mpl_Rd = Ns * z_pl
        regime = "PNA_in_slab"
        h_star = 0.0
        y_press = None
        Npress = 0.0
    else:
        # PNA in steel (slides Ü1.21–Ü1.23): full slab compression + steel block at 2·fyd
        Nc = 0.85 * f_cd * b_eff * t_c     # full slab
        Npress = Ns - Nc                   # steel compression resultant at 2·fyd
        y_top_steel = t_c
        # capacity of flange at 2·fyd:
        cap_flange = 2.0 * f_yd * b_f * t_f
        if Npress <= cap_flange:
            h_star = Npress / (2.0 * f_yd * b_f)
            y_press = y_top_steel + h_star/2.0
        else:
            N_in_web = Npress - cap_flange
            h_web = N_in_web / (2.0 * f_yd * t_w)
            h_star = t_f + h_web
            # centroid of flange+web block:
            y_flange_c = y_top_steel + t_f/2.0
            y_web_top  = y_top_steel + t_f
            y_web_c    = y_web_top + h_web/2.0
            Aeq_flange = b_f * t_f
            Aeq_web    = t_w * h_web
            y_press = (Aeq_flange*y_flange_c + Aeq_web*y_web_c) / (Aeq_flange + Aeq_web)
        # plastic moment from resultants about slab top:
        xc_from_top = t_c/2.0
        Mpl_Rd = (Ns * ys_from_top) + (Nc * xc_from_top) - (Npress * y_press)
        regime = "PNA_in_steel"
        xp = None

    # ULS design effect
    M_Q = gamma_Q * P * L / 4.0
    M_G = gamma_G * weight_s * L**2 / 8.0
    M_Ed = M_Q + M_G
    M_rest_composite = max(0.0, M_ext_mid - M_fatigue) 
    M_rest_beam= M_rest_composite
    util = M_rest_composite / Mpl_Rd

    return dict(regime=regime, xp=xp, h_star=h_star, y_press=y_press,
                Ns=Ns, Nc=Nc, Npress=Npress, Mpl_Rd=Mpl_Rd, M_Ed=M_Ed, M_rest_beam=M_rest_beam, util=util)

# ---- run plastic check and print
pl = plastic_check()
print("\n=== PLASTIC SECTION CHECK (no plots) ===")
if pl["regime"] == "PNA_in_slab":
    print(f"Regime: PNA in slab  |  x_p = {pl['xp']*1e3:.1f} mm")
else:
    print("Regime: PNA in steel |  steel compression block used at 2·f_yd")
    print(f"  h* = {pl['h_star']*1e3:.1f} mm,  y* = {pl['y_press']*1e3:.1f} mm from slab top")
print(f"Ns = {pl['Ns']/1e3:.1f} kN,  Nc = {pl['Nc']/1e3:.1f} kN,  Npress = {pl['Npress']/1e3:.1f} kN")
print(f"M_pl,Rd = {pl['Mpl_Rd']/1e3:.1f} kN·m,  M_rest_composite = {pl['M_rest_beam']/1e3:.1f} kN·m")
print(f"Utilization η_M = {pl['util']:.3f}  →  {'SAFE' if pl['util']<=1.0 else 'NOT SAFE'}")

# === PARTIAL COMPOSITE / UTILISATION DIAGRAM (PDF FORMULAS) ==================
# 1) Section-level forces and moments
#    (using f_yd, f_cd, b_eff, etc. from the main script)

h_web = h_s - 2.0 * t_f                        # [m] web height (same as your snippet)

N_a_total   = A_s * f_yd                       # [N] max tensile force in steel
N_c_slab_max = b_eff * t_c * f_cd              # [N] max compressive concrete force
N_c_f       = min(N_a_total, N_c_slab_max)     # [N] governing force for full interaction
M_pl_a      = W_pl_s * f_yd                    # [N·m] plastic steel moment (η = 0)

print("\n--- PARTIAL COMPOSITE DATA (from PDF model) ---")
print(f"Max Steel Force N_a:  {N_a_total/1e3:.1f} kN")
print(f"Max Conc Force N_c,f: {N_c_f/1e3:.1f} kN")
print(f"Plastic steel moment M_pl,a: {M_pl_a/1e3:.1f} kNm")

eta_values_pdf = [0.0, 0.25, 0.50, 0.75, 1.0]


def calc_M_Rd_PDF(eta):
    """
    Calculates M_Rd for a given degree of connection (eta)
    using the specific simplified formulas from the exercise PDF.
    """
    # 1. Concrete Force (force transferred by studs)
    N_c = eta * N_c_f

    # 2. Depth of compression block in concrete slab
    x_pl_c = N_c / (f_cd * b_eff)

    # 3. Lever arm z
    z = (h_s / 2.0) + t_c - (x_pl_c / 2.0)

    # 4. Reduced steel moment (M_red)
    #    Decide if compression fits in web or goes into flange
    h_star = N_c / (f_yd * t_w)   # required compression height in web if all in web

    if h_star <= h_web:
        # === CASE 1: PNA in WEB (Low eta) ===
        M_reduction = f_yd * t_w * (h_star**2 / 4.0)
        M_steel_contribution = M_pl_a - M_reduction
    else:
        # === CASE 2: PNA in FLANGE (High eta) ===
        t_a = (N_a_total - N_c) / (2.0 * f_yd * b_f)
        M_steel_contribution = f_yd * b_f * t_a * (h_s - t_a)

    # 5. Total resistance
    M_Rd = (N_c * z) + M_steel_contribution
    return M_Rd


# 2) Evaluate M_Rd(η) and plot your partial composite diagram
eta_values = [0.0, 0.25, 0.50, 0.75, 1.0]
M_Rd_values = [calc_M_Rd_PDF(eta) for eta in eta_values]   # [N·m]
M_Rd_kNm = [m / 1e3 for m in M_Rd_values]                  # [kNm]

# Design moment from your plastic_check (ULS effect of loads)
M_Ed_kNm = pl["M_Ed"] / 1e3    # [kNm]
print("\nEta       | M_Rd [kNm]")
print("-" * 26)
for e, m in zip(eta_values, M_Rd_kNm):
    print(f"{e:<9.2f} | {m:<10.1f}")


plt.style.use('ggplot')

plt.figure(figsize=(10, 7))

# Linear interpolation between η=0 and η=1 (orange line)
plt.plot([0, 1], [M_Rd_kNm[0], M_Rd_kNm[-1]],
         color='orange', linestyle='-', label='Linear Interpolation', zorder=1)

# Actual partial connection curve (blue line with markers)
plt.plot(eta_values, M_Rd_kNm,
         marker='o', linestyle='-', color='blue',
         label='Partial Connection Curve M_Rd(η)', zorder=2)

# ULS design moment as horizontal line
plt.axhline(M_Ed_kNm, color='red', linestyle='--', linewidth=2.0,
            label=f"Design moment M_Ed = {M_Ed_kNm:.0f} kNm")

for i, m in enumerate(M_Rd_kNm):
    offset = 0.05 * max(M_Rd_kNm)   # small vertical offset
    plt.text(eta_values[i], m + offset,
             f"η={eta_values[i]}\n{m:.0f} kNm",
             ha='center', fontsize=9, fontweight='bold',
             bbox=dict(facecolor='white', alpha=0.8,
                       edgecolor='none', pad=1))

plt.title("Partial Composite Diagram (HEB 300, S355, C35)", fontsize=14)
plt.xlabel("Degree of Connection η", fontsize=12)
plt.ylabel("Bending Resistance $M_{Rd}$ [kNm]", fontsize=12)
plt.ylim(0, max(M_Rd_kNm) * 1.3)
plt.xlim(0, 1.0)
plt.legend()
plt.tight_layout()
plt.show()


# 3) Optional: utilisation diagram μ(η) = M_Ed / M_Rd(η)
util_values = [M_Ed_kNm / m if m > 0.0 else np.nan for m in M_Rd_kNm]

plt.figure(figsize=(10, 6))
plt.plot(eta_values, util_values, marker='o', linestyle='-')
for e, u in zip(eta_values, util_values):
    plt.text(e, u + 0.03, f"{u:.2f}", ha='center',
             fontsize=9, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1))

plt.axhline(1.0, color='red', linestyle='--', linewidth=1.5, label="μ = 1.0")
plt.xlabel("Degree of Connection η")
plt.ylabel("Utilisation μ = M_Ed / M_Rd(η)")
plt.title("Utilisation vs Degree of Connection")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# === STUD SHEAR LIMIT (plastic constant shear) ===============================
def stud_shear_limit_check(Ns, L, n_stud, s_stud, P_Rd, limit_factor=0.60):
    """
    Plastic longitudinal shear, constant over the span:
      q_pl = 2*Ns/L  [kN/m]
      S_per_stud = q_pl * s_stud / n_stud  [kN]
    Limit: S_per_stud <= limit_factor * P_Rd  (default 0.60)
    Returns a dict with q_pl, S, limit, utilization, and spacing suggestion.
    """
    q_pl = 2.0 * Ns / L
    S_per_stud = q_pl * s_stud / n_stud
    limit = limit_factor * P_Rd
    util = S_per_stud / limit
    # spacing to satisfy the limit (keeping the same studs per group):
    s_req = (n_stud * limit * L) / (2.0 * Ns)
    return dict(q_pl=q_pl, S=S_per_stud, limit=limit, util=util, s_required=s_req)

stud_chk = stud_shear_limit_check(
    Ns=pl["Ns"]/1e3, L=L, n_stud=n_stud, s_stud=s_stud, P_Rd=P_Rd, limit_factor=0.60
)
print("\n=== STUD SHEAR LIMIT (0.6·P_Rd per stud, plastic distribution) ===")
print(f"q_pl (constant longitudinal shear) = {stud_chk['q_pl']:.2f} kN/m")
print(f"Per-stud force S                   = {stud_chk['S']:.2f} kN")
print(f"Limit 0.6·P_Rd per stud            = {stud_chk['limit']:.2f} kN")
ok = stud_chk['util'] <= 1.0
print(f"Utilization (S / limit)         = {stud_chk['util']:.3f}  →  {'OK' if ok else 'NOT OK'}")
if not ok:
    print(f"Suggested max spacing to satisfy 0.6·P_Rd (with {n_stud} studs/group): "
          f"s ≤ {stud_chk['s_required']*1e3:.0f} mm")

# === LOAD–SLIP CURVES — elastic + plastic slip offset (NEW MODEL) ===
# Model assumptions:
# 1. Stiffness (slope) is set by 'well-welded' or 'poorly-welded'.
# 2. Fatigue does NOT change the stiffness (slope).
# 3. Fatigue adds a horizontal offset 'delta_pl_N_mm' (Initial slip).

# --- Assumed variables
# k_stud_good_N_per_mm: Base stiffness for a well-welded stud [N/mm]
# alpha_poor: Stiffness reduction factor (e.g., 0.70)
# delta_pl_N_mm: The plastic slip you calculated [mm]
# P_Rd: Design resistance [N] (for optional plateau)
# -----------------------------------------------------------

# Check if delta_pl_N_mm exists and is a valid number
if 'delta_pl_N_mm' not in locals() or not np.isfinite(delta_pl_N_mm):
    print("ERROR: 'delta_pl_N_mm' is not defined or is infinite/NaN.")
    print("Please ensure your plastic slip calculation is correct.")
  

# Set plot range
delta_max_mm = 1
# Ensure plot range is at least 1mm past the plastic slip
delta_max_mm = max(delta_max_mm, delta_pl_N_mm + 1.0)
     
δ_mm = np.linspace(0.0, delta_max_mm, 400)

# --- 1. Define Stiffness (Slope) for each case ---
# (Based on K1=K3 and K2=K4 from your diagram)
k_good = k_stud_good_N_per_mm
k_poor = alpha_poor * k_stud_good_N_per_mm

k_eff_map = {
    "Well-welded (baseline)": k_good,
    "Poorly-welded (no fatigue)": k_poor,
    "Well-welded + fatigue (mid-life)": k_good,  # K3 = K1
    "Poorly-welded + fatigue (mid-life)": k_poor   # K4 = K2
}

# --- 2. Define Offset (Initial Slip) for each case ---
# (Based on your diagram's "Initial slip due to Fatigue")
delta0_mm_map = {
    "Well-welded (baseline)": 0.0,
    "Poorly-welded (no fatigue)": 0.0,
    "Well-welded + fatigue (mid-life)": delta_pl_N_mm,
    "Poorly-welded + fatigue (mid-life)": delta_pl_N_mm
}

# Plotting in visual order:
plot_order = [
    ("Well-welded (baseline)",               "green"),
    ("Poorly-welded (no fatigue)",           "tab:blue"),
    ("Well-welded + fatigue (mid-life)",     "orange"),
    ("Poorly-welded + fatigue (mid-life)",   "red"),
]

plt.figure(figsize=(10, 10))
for label, color in plot_order:
    k_eff = k_eff_map[label]       # Get the slope (K1, K2, K3, or K4)
    δ0    = delta0_mm_map[label]   # Get the offset (0 or delta_pl_N_mm)
    
    # zero load up to δ0, then linear elastic with slope k_eff:
    P_case_N = k_eff * np.maximum(0.0, δ_mm - δ0)
    
    # Optional: If you want to show the plastic plateau
    # P_case_N = np.minimum(P_case_N, P_Rd)
    
    plt.plot(δ_mm, P_case_N/1e3, color=color, linewidth=2.5,
             label=f"{label}  (k={k_eff/1e3:.1f} kN/mm, δ₀={δ0:.3f} mm)")

# Optional: Add reference lines
# plt.axhline(P_Rd/1e3, linestyle='--', linewidth=1.2, color='k', label=f'P_Rd ({P_Rd/1e3:.1f} kN)')
# Add these lines just before plt.title()

# --- Add P_Rd (Design Limit) ---
if 'P_Rd' in locals():
    plt.axhline(P_Rd, linestyle='--', color='k', linewidth=1.5,
                label=f'Design Resistance P_Rd ({P_Rd:.1f} kN)')

# --- Add P_u0 (Static Capacity) ---
if 'P_u0' in locals():
    plt.axhline(P_u0/1e3, linestyle=':', color='dimgrey', linewidth=1.5,
                label=f'Static Capacity P_u0 ({P_u0/1e3:.1f} kN)')
plt.title("Load–Slip Behaviour (Elastic + Plastic Slip Offset)")
plt.xlabel("Slip δ [mm]")
plt.ylabel("Shear load per stud P [kN]")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# === DEFLECTION SHAPES FOR ALL CASES (overlaid) ==============================
x = np.linspace(0.0, L, 400)
def deflection_field(P, L, x, w, EI):
    """
    Simply supported beam:
      - point load P at midspan
      - uniform load w over the full span
    Returns deflection w(x) in [m].
    """
    x = np.asarray(x)

    # Point load at midspan:
    #  0 <= x <= L/2:   w_P = P x (3L^2 - 4x^2) / (48 E I)
    #  L/2 <= x <= L:   w_P = P (L-x) [3L^2 - 4(L-x)^2] / (48 E I)
    w_point = np.where(
        x <= L / 2.0,
        P * x * (3 * L**2 - 4 * x**2) / (48.0 * EI),
        P * (L - x) * (3 * L**2 - 4 * (L - x)**2) / (48.0 * EI),
    )

    # Uniform load over span:
    #  w_w(x) = w x (L^3 - 2Lx^2 + x^3) / (24 E I)
    w_uniform = w * x * (L**3 - 2 * L * x**2 + x**3) / (24.0 * EI)

    return w_point + w_uniform

x_defl = np.linspace(0.0, L, 400)

# Normalised mode shape for simply supported beam with a midspan point load:
# φ(x) = 4 ξ (1 − ξ),   ξ = x / L
# → φ(0) = φ(L) = 0,  φ(L/2) = 1
xi = x_defl / L
phi = 4.0 * xi * (1.0 - xi)

# 1) Deflection due to slip only (same shape as point-load deflection, scaled
#    so that w_slip(L/2) = w_fatigue from the slip calculation)
w_slip_x = w_fatigue * phi               # [m]

# 2) Deflection due to self-weight + remaining load on the composite section
#    We use the equivalent rest load P_rest_equiv and composite stiffness EI_composite
w_rest_x = deflection_field(P_rest_equiv, L, x_defl, weight_s, EI_composite)  # [m]

# 3) Total deflection = slip + elastic rest
w_total_x = w_slip_x + w_rest_x          # [m]

plt.figure(figsize=(10, 6))
plt.plot(x_defl, w_slip_x * 1e3,
         label="Deflection from slip only", linewidth=2.0)
plt.plot(x_defl, w_rest_x * 1e3,
         label="Deflection from self-weight + rest load", linewidth=2.0)
plt.plot(x_defl, w_total_x * 1e3,
         label="Total deflection (slip + rest)", linewidth=2.0)

plt.xlabel("Span position x [m]")
plt.ylabel("Deflection w(x) [mm]")
plt.title("Deflection components: slip vs self-weight+load vs total")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


# =======================
# EXPORT CURVE PROFILES (for WITH vs NO safety overlay plots)
# =======================
import pandas as pd
import os

OUTDIR = "compare_oneL"
os.makedirs(OUTDIR, exist_ok=True)

# ---- 1) Bending moment curves ----
df_M = pd.DataFrame({
    "x_m": x_bmd,
    "M_ext_kNm": M_ext_x / 1e3,
    "M_rest_kNm": M_rest_x / 1e3,
    "M_slip_kNm": M_slip_x / 1e3,
})
mfile = os.path.join(OUTDIR, f"profile_M_{RUN_TAG}.csv")
df_M.to_csv(mfile, index=False)
print(f"Saved -> {mfile}")

# ---- 2) Deflection component curves ----
df_w = pd.DataFrame({
    "x_m": x_defl,
    "w_slip_mm": w_slip_x * 1e3,
    "w_rest_mm": w_rest_x * 1e3,
    "w_total_mm": w_total_x * 1e3,
})
wfile = os.path.join(OUTDIR, f"profile_w_{RUN_TAG}.csv")
df_w.to_csv(wfile, index=False)
print(f"Saved -> {wfile}")

# ---- 3) Load–slip curves (optional but useful) ----
# We export one column per case label so you can overlay WITH vs NO safety later.
# δ_mm exists in your load-slip section already.
load_slip_data = {"delta_mm": δ_mm}

for label, color in plot_order:
    k_eff = k_eff_map[label]
    δ0    = delta0_mm_map[label]
    P_case_N = k_eff * np.maximum(0.0, δ_mm - δ0)
    load_slip_data[f"P_{label}_kN"] = P_case_N / 1e3

df_ls = pd.DataFrame(load_slip_data)
lsfile = os.path.join(OUTDIR, f"profile_loadslip_{RUN_TAG}.csv")
df_ls.to_csv(lsfile, index=False)
print(f"Saved -> {lsfile}")




RUN_TAG = "NO_SAFETY"
# =======================
# EXPORT SINGLE-RUN SNAPSHOT (for with/without safety comparison)
# =======================
import csv
import os
from datetime import datetime
import numpy as np

RUN_TAG = "NO_SAFETY"   # <-- change to "NO_SAFETY" in the other file
OUTDIR = "compare_oneL"
os.makedirs(OUTDIR, exist_ok=True)

# ---- helper to avoid NameError if a variable isn't defined in one script ----
def _get(name, default=np.nan):
    return globals().get(name, locals().get(name, default))

# ---- build one snapshot row (edit/add fields freely) ----
row = {
    "run_tag": RUN_TAG,
    "timestamp": datetime.now().isoformat(timespec="seconds"),

    # INPUTS
    "L_m": _get("L"),
    "b_eff_m": _get("b_eff"),
    "t_c_m": _get("t_c"),
    "alpha_poor": _get("alpha_poor"),

    # LOADS / RESISTANCE
    "P_kN": _get("P")/1e3 if np.isfinite(_get("P")) else np.nan,
    "P_Rd_kN_per_stud": _get("P_Rd"),  # in your code P_Rd is already kN per stud
    "P_u0_kN_per_stud": _get("Pu0_kN"),

    # STIFFNESS / COMPOSITE
    "k_stud_good_N_per_mm": _get("k_stud_good_N_per_mm"),
    "k_s_good_GN_per_m2": _get("k_s_good")/1e9 if np.isfinite(_get("k_s_good")) else np.nan,
    "eta_good": _get("eta_good"),

    # FATIGUE OFFSET
    "delta_pl_mm": _get("delta_pl_N_mm"),
    "Delta_u_m": _get("Delta_u"),

    # DEFLECTIONS
    "w_fatigue_mm": _get("w_fatigue")*1e3 if np.isfinite(_get("w_fatigue")) else np.nan,
    "w_rest_elastic_mm": _get("w_rest_elastic")*1e3 if np.isfinite(_get("w_rest_elastic")) else np.nan,
    "w_total_fatigue_case_mm": _get("w_total_fatigue_case")*1e3 if np.isfinite(_get("w_total_fatigue_case")) else np.nan,

    # MOMENTS
    "M_ext_mid_kNm": _get("M_ext_mid")/1e3 if np.isfinite(_get("M_ext_mid")) else np.nan,
    "M_fatigue_kNm": _get("M_fatigue")/1e3 if np.isfinite(_get("M_fatigue")) else np.nan,
    "M_rest_composite_kNm": _get("M_rest_composite")/1e3 if np.isfinite(_get("M_rest_composite")) else np.nan,

    # STEEL STRESS / UTILISATION
    "sigma_s_slip_MPa": _get("sigma_s_slip_MPa"),
    "sigma_s_rest_MPa": _get("sigma_s_rest_MPa"),
    "sigma_s_total_MPa": _get("sigma_s_total_MPa"),
    "util_steel_slip": _get("util_steel_slip"),
    "util_steel_rest": _get("util_steel_rest"),
    "util_steel_total": _get("util_steel_total"),

    # PLASTIC CHECK
    "Mpl_Rd_kNm": _get("pl")["Mpl_Rd"]/1e3 if isinstance(_get("pl"), dict) and "Mpl_Rd" in _get("pl") else np.nan,
    "M_Ed_kNm": _get("pl")["M_Ed"]/1e3 if isinstance(_get("pl"), dict) and "M_Ed" in _get("pl") else np.nan,
    "util_M": _get("pl")["util"] if isinstance(_get("pl"), dict) and "util" in _get("pl") else np.nan,
}

outfile = os.path.join(OUTDIR, f"snapshot_{RUN_TAG}.csv")

# write/overwrite snapshot (single run only)
with open(outfile, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(row.keys()))
    w.writeheader()
    w.writerow(row)

print(f"\nSaved -> {outfile}\n")






# === BATCH STUDY OVER FOUR LENGTHS ==========================
# runs the existing calculations for four user-provided spans
# and exports a single CSV so we can compare length effects.

# === BATCH STUDY OVER FOUR LENGTHS (same loading P) ==========================
lengths_str = input(
    "Enter four span lengths for batch run [m], comma-separated (e.g. 10,12.5,15,18) NOTE: Typical spanwidths are 21,23,25,27,29: "
).strip()

def _parse_lengths(s):
    vals = []
    for tok in s.split(","):
        tok = tok.strip()
        if tok:
            vals.append(float(tok))
    return vals

batch_lengths = _parse_lengths(lengths_str)

if len(batch_lengths) != 4:
    print(">> Batch run skipped (need exactly four values).")
else:
    print(">> Running batch study for spans:", batch_lengths)

    # CSV header
    out_rows = []
    header = [
        "L [m]", "Case",
        "alpha_phi_factor [-]",
        "k_stud_eff [N/mm]", "k_s_eff [N/m^2]",
        "eta [-]", "EI_eq [N·m^2]",
        "delta_total [mm]", "s_max [mm]",
        "sigma_steel [MPa]", "sigma_concrete [MPa]",
        # plastic section check
        "plastic_regime", "xp [m]", "h_star [m]", "y_press [m]",
        "Ns [N]", "Nc [N]", "Npress [N]", "Mpl_Rd [N·m]", "M_Ed [N·m]", "utilization_M [-]",
        # stud shear limit check
        "q_pl [N/m]", "S_per_stud [N]", "limit_0.6P_Rd [N]",
        "utilization_stud [-]", "s_required [m]"
    ]

    # ➜ add columns for M_Rd(η) from the PDF model
    #    (make sure eta_values_pdf is defined earlier as [0.0, 0.25, 0.50, 0.75, 1.0])
    for eta in eta_values_pdf:
        header.append(f"M_Rd_eta_{eta:.2f} [kNm]")

    for L_run in batch_lengths:
        # --- update L-dependent geometry ---
        L = L_run
        b_eff = (L / 8.0)
        A_c = b_eff * t_c
        I_c = b_eff * t_c**3 / 12.0

        # rebuild k_s for cases (k_s_good does not depend on L, but η/EI_eq do)
        k_s_cases = []
        for (name, k0_N_per_mm, phi_ret) in cases:
            factor = (k0_N_per_mm / k_stud_good_N_per_mm) * phi_ret
            k_s_cases.append((name, factor * k_s_good))

        # per-case elastic responses
        case_results = [(name, ks, case_response(ks)) for (name, ks) in k_s_cases]

        # plastic section check and stud limit with current L
        pl = plastic_check()
        stud_chk = (lambda Ns_val: {
            "q_pl": 2.0 * Ns_val / L,
            "S": (2.0 * Ns_val / L) * s_stud / n_stud,
            "limit": 0.60 * P_Rd,
            "util": ((2.0 * Ns_val / L) * s_stud / n_stud) / (0.60 * P_Rd),
            "s_required": (n_stud * 0.60 * P_Rd * L) / (2.0 * Ns_val)
        })(pl["Ns"])

        # --- partial-composite model for this span (PDF model) ---
       
        N_a_total    = A_s * f_yd
        N_c_slab_max = b_eff * t_c * f_cd
        N_c_f        = min(N_a_total, N_c_slab_max)
        M_pl_a       = W_pl_s * f_yd

        # M_Rd for all η for THIS span
        M_Rd_vals = [calc_M_Rd_PDF(eta) for eta in eta_values_pdf]  # [N·m]
        M_Rd_kNm  = [m / 1e3 for m in M_Rd_vals]                    # [kNm]

        # rows per stiffness case (well / poor / fatigue ...)
        for (name_case, k0_N_per_mm, phi_ret), (name_res, ks_eff, R) in zip(cases, case_results):
            factor = (k0_N_per_mm / k_stud_good_N_per_mm) * phi_ret
            kstud_eff = k0_N_per_mm * phi_ret  # N/mm per stud

            row = [
                L_run, name_case,
                factor,
                kstud_eff, ks_eff,
                R["eta"], R["EI_eq"],
                R["delta_tot"]*1e3,           # mm
                R["s_max"]*1e3,               # mm
                R["sigma_s_MPa"], R["sigma_c_MPa"],
                pl["regime"],
                (pl["xp"] if pl["xp"] is not None else np.nan),
                pl["h_star"], pl["y_press"],
                pl["Ns"], pl["Nc"], pl["Npress"],
                pl["Mpl_Rd"], pl["M_Ed"], pl["util"],
                stud_chk["q_pl"], stud_chk["S"], stud_chk["limit"],
                stud_chk["util"], stud_chk["s_required"]
            ]

            # ➜ append partial-composite moments M_Rd(η) at the end of each row
            row.extend(M_Rd_kNm)

            out_rows.append(row)

    # === write CSV once, at the end ===
    import csv
    with open("length_sweep_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out_rows)

    print("Saved: length_sweep_summary.csv")

# =======================
# FULL TEXT REFERENCES:
# =======================
# EC4 Annex B (slip modulus, push-out): EN 1994-1-1:2004, Annex B (Eurocode 4).
# EC4 stud resistance: EN 1994-1-1 Eq. (6.18)-(6.19); see also:
#   Johnson, R.P. "Designers’ Guide to EN 1994-1-1/-2" (stud resistance PRd = min{0.8 f_uk A, 0.29 α d^2 sqrt(f_ck E_cm)}/γV).
# EC2 modulus: EN 1992-1-1 §3.1.3, E_cm = 22*(f_cm/10)^0.3 GPa with f_cm = f_ck + 8 MPa.
# Fatigue stiffness degradation (linear vs life): Oehlers, D.J. & Coughlan, C.G. (1986) J. Constr. Steel Res.; also summarized in reviews.
# Life calibration for φ=22 mm studs in C35: Xu, J. et al. (2021) "Experiment-Based Fatigue Behaviors..." Applied Sciences 11:8297.
# Poor weld / initial damage effect on stiffness/capacity: Qi, J. et al. (2017) "Shear capacity of stud shear connectors with initial damage..."
# Trilinear research models (background, not used here): Meng, H. et al. (2023) Materials 16:1173.
# ============================================================

# ============================================================
# MONTE CARLO SIMULATION (Version 2)
# Random variables:
#   1) L  : sampled from the 4 batch lengths (discrete)
#   2) α  : damage factor controlling stiffness loss (continuous)
#           k_s_case = α * k_s_good
#   3) r  : fatigue life ratio r = N/Nf (continuous)
#           fatigue slip offset δ0 = δ_pl,N(r) from Hanswille (mm)
#
# IMPORTANT 
#   - load is not randomized directly.
#   - Load P is recomputed deterministically from L using combined shear+bending block.
#   - Fatigue does NOT change stiffness; it only adds an offset Δu = δ0.
#   - Interface slip is s_max (from case_response).
#
# Outputs:
#   - Histograms: δ_el, w_total, s_max, s_total, η, P_design, moments
#   - Scatters: α vs δ_el, r vs δ0, L vs w_total, δ0 vs s_total
#   - MC “bands” for load–slip curves:
#        (a) Well-welded + fatigue offsets (α=1.0, varying r)
#        (b) Poorly-welded + fatigue offsets (α ~ sampled, varying r)
#        (c) Stiffness family (α sweep, no fatigue offset)
# ============================================================

def hanswille_delta_pl_mm(r, Pu0_kN, Pmax_kN, DeltaP_kN):
    """
    Hanswille & Porsch (2009) plastic slip (offset) in mm as a function of r = N/Nf:
      δ_pl,N = D1 * ( r/(1-r) )^(1/D2)
    """
    r = float(r)
    r = max(r, 1e-6)
    r = min(r, 1.0 - 1e-6)  # avoid infinity at r=1

    D1 = 0.049 * np.exp(5.04 * (Pmax_kN / Pu0_kN))
    xi = (Pmax_kN - 0.5 * DeltaP_kN) / Pu0_kN
    D2 = 24.865 * xi**2 - 11.522 * xi + 3.054
    return float(D1 * (r / (1.0 - r))**(1.0 / D2))


def _compute_design_load_P_N(L_local, b_eff_local):
    """
    Deterministic load recomputed for each span L (your combined method):
      - P_shear from stud criterion
      - P_MRd from plastic resistance + self weight
      - P = 0.95 * min(P_shear, P_MRd)
    Returns P in Newton.
    """
    # --- Shear-controlled (stud criterion) ---
    P_shear_kN = (2.0 * y_c_centroid * K_s * P_Rd * n_stud) / s_stud  # [kN]

    # --- Bending-controlled (plastic resistance) ---
    f_yd_local = fy / gamma_M0
    f_cd_local = (f_ck * 1e6) / gamma_c  # 0.85 applied explicitly below

    Ns_local = A_s * f_yd_local

    xp_trial = Ns_local / (0.85 * f_cd_local * b_eff_local)
    ys_from_top = t_c + h_s / 2.0

    if xp_trial <= t_c + 1e-12:
        # PNA in slab
        Nc_local = 0.85 * f_cd_local * b_eff_local * xp_trial
        xc_from_top = xp_trial / 2.0
        z_pl = ys_from_top - xc_from_top
        M_Rd_local = Ns_local * z_pl
    else:
        # PNA in steel
        Nc_local = 0.85 * f_cd_local * b_eff_local * t_c
        Npress = Ns_local - Nc_local
        y_top_steel = t_c

        cap_flange = 2.0 * f_yd_local * b_f * t_f
        if Npress <= cap_flange + 1e-12:
            h_star = Npress / (2.0 * f_yd_local * b_f)
            y_press = y_top_steel + h_star / 2.0
        else:
            N_in_web = Npress - cap_flange
            h_web_comp = N_in_web / (2.0 * f_yd_local * t_w)

            y_flange_c = y_top_steel + t_f / 2.0
            y_web_top = y_top_steel + t_f
            y_web_c = y_web_top + h_web_comp / 2.0

            Aeq_flange = b_f * t_f
            Aeq_web = t_w * h_web_comp
            y_press = (Aeq_flange * y_flange_c + Aeq_web * y_web_c) / (Aeq_flange + Aeq_web)

        xc_from_top = t_c / 2.0
        M_Rd_local = (Ns_local * ys_from_top) + (Nc_local * xc_from_top) - (Npress * y_press)

    # Self-weight moment (ULS)
    M_G_local = gamma_G * weight_s * L_local**2 / 8.0

    # Bending-controlled point load:
    P_MRd_N = (4.0 * (M_Rd_local - M_G_local)) / (gamma_Q * L_local)
    P_MRd_kN = max(0.0, P_MRd_N / 1e3)

    # Combined and 0.95 factor:
    P_max_kN = min(P_shear_kN, P_MRd_kN)
    P_design_kN = 0.95 * P_max_kN
    return P_design_kN * 1e3  # [N]


def _hist(data, xlabel, title, bins=25):
    plt.figure(figsize=(9, 5))
    plt.hist(data, bins=bins, edgecolor="black")
    plt.xlabel(xlabel)
    plt.ylabel("Frequency")
    plt.title(title)
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.show()


def _scatter(x, y, xlabel, ylabel, title, annotate=False, labels=None, max_labels=25):
    fig = plt.figure(figsize=(9, 5))
    ax = plt.gca()
    ax.scatter(x, y)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if annotate and labels is not None:
        import numpy as np
        n = len(x)
        idx = np.arange(n)
        if n > max_labels:
            idx = idx[:max_labels]
        for i in idx:
            ax.annotate(labels[i], (x[i], y[i]),
                        textcoords="offset points", xytext=(5, 5),
                        fontsize=8, alpha=0.9)
    plt.tight_layout()
    plt.show()


def plot_load_slip_band_well(k_good_N_per_mm, du_mm_samples, delta_max_mm=1.5):
    """
    Well-welded band:
      baseline: δ0=0
      fatigue : δ0 sampled (different r)
      same stiffness (k_good)
    """
    δ_mm = np.linspace(0.0, delta_max_mm, 400)

    plt.figure(figsize=(10, 7))
    # baseline
    plt.plot(δ_mm, (k_good_N_per_mm * δ_mm)/1e3, linewidth=2.5,
             label=f"Well-welded baseline (k={k_good_N_per_mm/1e3:.1f} kN/mm, δ0=0)")

    # fatigue samples
    for du in du_mm_samples:
        P_fat = k_good_N_per_mm * np.maximum(0.0, δ_mm - du)
        plt.plot(δ_mm, P_fat/1e3, linewidth=1.2, alpha=0.5,
                 label=f"Well + fatigue (δ0={du:.3f} mm)" if False else None)

    if 'P_Rd' in globals():
        plt.axhline(P_Rd, linestyle='--', color='k', linewidth=1.2, label=f"P_Rd ({P_Rd:.1f} kN)")
    if 'P_u0' in globals():
        plt.axhline(P_u0/1e3, linestyle=':', color='dimgrey', linewidth=1.2, label=f"P_u0 ({P_u0/1e3:.1f} kN)")

    plt.title("Load–Slip band: Well-welded baseline vs fatigue offsets (same stiffness)")
    plt.xlabel("Slip δ [mm]")
    plt.ylabel("Shear load per stud P [kN]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_load_slip_band_poor(k_poor_N_per_mm, du_mm_samples, alpha_value, delta_max_mm=1.5):
    """
    Poorly-welded band:
      baseline: δ0=0
      fatigue : δ0 sampled
      same reduced stiffness (k_poor)
    """
    δ_mm = np.linspace(0.0, delta_max_mm, 400)

    plt.figure(figsize=(10, 7))
    plt.plot(δ_mm, (k_poor_N_per_mm * δ_mm)/1e3, linewidth=2.5,
             label=f"Poorly-welded baseline (α={alpha_value:.2f}, k={k_poor_N_per_mm/1e3:.1f} kN/mm, δ0=0)")

    for du in du_mm_samples:
        P_fat = k_poor_N_per_mm * np.maximum(0.0, δ_mm - du)
        plt.plot(δ_mm, P_fat/1e3, linewidth=1.2, alpha=0.5,
                 label=f"Poor + fatigue (δ0={du:.3f} mm)" if False else None)

    if 'P_Rd' in globals():
        plt.axhline(P_Rd, linestyle='--', color='k', linewidth=1.2, label=f"P_Rd ({P_Rd:.1f} kN)")
    if 'P_u0' in globals():
        plt.axhline(P_u0/1e3, linestyle=':', color='dimgrey', linewidth=1.2, label=f"P_u0 ({P_u0/1e3:.1f} kN)")

    plt.title("Load–Slip band: Poorly-welded baseline vs fatigue offsets (same reduced stiffness)")
    plt.xlabel("Slip δ [mm]")
    plt.ylabel("Shear load per stud P [kN]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_damage_family(k_good_N_per_mm, alpha_min=0.70, alpha_max=1.00, n_alphas=7, delta_max_mm=1.5):
    """
    Stiffness-only family (damage factor α):
      P = (α k_good) δ
      no fatigue offset
    """
    δ_mm = np.linspace(0.0, delta_max_mm, 400)
    alphas = np.linspace(alpha_min, alpha_max, n_alphas)

    plt.figure(figsize=(10, 7))
    for a in alphas:
        k_eff = a * k_good_N_per_mm
        plt.plot(δ_mm, (k_eff * δ_mm)/1e3, linewidth=2.0,
                 label=f"α={a:.3f} → k={k_eff/1e3:.1f} kN/mm")

    if 'P_Rd' in globals():
        plt.axhline(P_Rd, linestyle='--', color='k', linewidth=1.2, label=f"P_Rd ({P_Rd:.1f} kN)")
    if 'P_u0' in globals():
        plt.axhline(P_u0/1e3, linestyle=':', color='dimgrey', linewidth=1.2, label=f"P_u0 ({P_u0/1e3:.1f} kN)")

    plt.title("Load–Slip stiffness family (damage factor α only, no fatigue offset)")
    plt.xlabel("Slip δ [mm]")
    plt.ylabel("Shear load per stud P [kN]")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


def run_monte_carlo():
    ans = input("\nDo you want to perform Monte Carlo simulations? (y/n): ").strip().lower()
    if ans not in ("y", "yes"):
        print(">> Monte Carlo skipped.")
        return

    # N_MC
    while True:
        try:
            N_MC = int(input("Enter total number of Monte Carlo simulations N_MC: ").strip())
            if N_MC <= 0:
                raise ValueError
            break
        except ValueError:
            print("  Please enter a positive integer.")

    # Preconditions
    if "batch_lengths" not in globals() or not isinstance(batch_lengths, (list, tuple)) or len(batch_lengths) != 4:
        raise ValueError("batch_lengths must exist and contain exactly 4 lengths. (Run your batch-length input first.)")
    for key in ["Pu0_kN", "Pmax_kN", "DeltaP_kN"]:
        if key not in globals():
            raise ValueError(f"Missing {key}. Make sure Pu0_kN, Pmax_kN, DeltaP_kN are computed before MC.")

    # Alpha range (damage factor)
    alpha_min_str = input("Enter alpha_min for stiffness loss (default 0.70): ").strip()
    alpha_max_str = input("Enter alpha_max for stiffness loss (default 1.00): ").strip()
    alpha_min = float(alpha_min_str) if alpha_min_str else 0.70
    alpha_max = float(alpha_max_str) if alpha_max_str else 1.00
    if not (0.0 < alpha_min <= alpha_max):
        raise ValueError("alpha_min/alpha_max invalid.")

    # Life ratio range r = N/Nf
    # NOTE: r=1 makes Hanswille blow up → we cap at (1-1e-6) inside the formula.
    r_min_str = input("Enter r_min = N/Nf (default 1/30): ").strip()
    r_max_str = input("Enter r_max = N/Nf (default 30/30): ").strip()
    r_min = float(r_min_str) if r_min_str else (1.0 / 30.0)
    r_max = float(r_max_str) if r_max_str else (30.0 / 30.0)
    if not (0.0 < r_min <= r_max <= 1.0):
        raise ValueError("r_min/r_max invalid. Must be within (0,1].")

    rng = np.random.default_rng(42)
    lengths = [float(v) for v in batch_lengths]

    # Storage
    L_arr     = np.zeros(N_MC)
    alpha_arr = np.zeros(N_MC)
    r_arr     = np.zeros(N_MC)

    du_mm_arr = np.zeros(N_MC)   # δ0 offset (plastic slip) [mm]
    P_kN_arr  = np.zeros(N_MC)

    eta_arr     = np.zeros(N_MC)
    EIeq_arr    = np.zeros(N_MC)
    Mtot_kNm    = np.zeros(N_MC)
    delta_el_mm = np.zeros(N_MC)

    s_max_mm    = np.zeros(N_MC) # interface slip
    s_tot_mm    = np.zeros(N_MC) # s_max + Δu

    w_fat_mm    = np.zeros(N_MC)
    w_rest_mm   = np.zeros(N_MC)
    w_tot_mm    = np.zeros(N_MC)

    M_fat_kNm   = np.zeros(N_MC)
    M_ext_kNm   = np.zeros(N_MC)
    M_rest_kNm  = np.zeros(N_MC)

    # Use globals your code uses below
    global L, b_eff, A_c, I_c, P, h_c

    # ---- MC LOOP ----
    for i in range(N_MC):
        # Random inputs
        L_sim = float(rng.choice(lengths))               # discrete
        alpha_sim = float(rng.uniform(alpha_min, alpha_max))  # continuous
        r_sim = float(rng.uniform(r_min, r_max))         # continuous

        # Fatigue offset from Hanswille (mm -> m)
        du_mm = hanswille_delta_pl_mm(r_sim, Pu0_kN, Pmax_kN, DeltaP_kN)
        Delta_u = du_mm / 1000.0  # [m]

        # Update geometry for this L
        L = L_sim
        b_eff = (L / 8.0)
        A_c = b_eff * t_c
        I_c = b_eff * t_c**3 / 12.0
        h_c = (h_s / 2.0) + (t_c / 2.0)

        # Deterministic load from L (not randomized)
        P = _compute_design_load_P_N(L_local=L, b_eff_local=b_eff)

        # Stiffness loss through α
        k_s_case = alpha_sim * k_s_good

        # Elastic response (your function)
        R = case_response(k_s_case)

        # Fatigue kinematics (your method)
        if Delta_u > 0.0:
            delta_psi = 2.0 * Delta_u / h_c
        else:
            delta_psi = 0.0

        w_fatigue = 0.5 * L * np.tan(delta_psi)     # [m]
        M_fatigue = E_s * I_s * delta_psi           # [N·m]

        M_ext_mid = (P * L / 4.0) + (weight_s * L**2 / 8.0)  # [N·m]
        M_rest = max(0.0, M_ext_mid - M_fatigue)

        # Rest stiffness depends on k_s_case (alpha changes)
        eta_case = 1.0 / (1.0 + (np.pi**2 * E_s * I_s) / (k_s_case * L**2))
        EI_comp_case = E_s * I_s + E_c * I_c + eta_case * E_s * A_s * h_c**2

        P_rest_equiv = (4.0 * M_rest / L) if L > 0 else 0.0
        w_rest_el = (P_rest_equiv * L**3) / (48.0 * EI_comp_case) if EI_comp_case > 0 else 0.0
        w_total = w_fatigue + w_rest_el

        # store
        L_arr[i]     = L_sim
        alpha_arr[i] = alpha_sim
        r_arr[i]     = r_sim
        du_mm_arr[i] = du_mm

        P_kN_arr[i]  = P / 1e3

        eta_arr[i]      = R["eta"]
        EIeq_arr[i]     = R["EI_eq"]
        Mtot_kNm[i]     = R["M_tot"] / 1e3
        delta_el_mm[i]  = R["delta_tot"] * 1e3

        s_max_mm[i] = R["s_max"] * 1e3
        s_tot_mm[i] = (R["s_max"] + Delta_u) * 1e3

        w_fat_mm[i]  = w_fatigue * 1e3
        w_rest_mm[i] = w_rest_el * 1e3
        w_tot_mm[i]  = w_total * 1e3

        M_fat_kNm[i]  = M_fatigue / 1e3
        M_ext_kNm[i]  = M_ext_mid / 1e3
        M_rest_kNm[i] = M_rest / 1e3

    # Labels (optional for sanity checking)
    labels = [f"L={L_arr[i]:.1f} | α={alpha_arr[i]:.3f} | r={r_arr[i]:.3f} | δ0={du_mm_arr[i]:.3f}mm"
              for i in range(N_MC)]

    # ---- HISTOGRAMS ----
    _hist(du_mm_arr,   "Fatigue slip offset δ0 [mm]",            f"MC (N={N_MC}) Histogram: δ0 (Hanswille)")
    _hist(alpha_arr,   "Damage factor α [-]",                    f"MC (N={N_MC}) Histogram: α")
    _hist(r_arr,       "Life ratio r = N/Nf [-]",                f"MC (N={N_MC}) Histogram: r")
    _hist(P_kN_arr,    "Applied design point load P [kN]",       f"MC (N={N_MC}) Histogram: P_design(L)")
    _hist(delta_el_mm, "Elastic midspan deflection δ_el [mm]",   f"MC (N={N_MC}) Histogram: δ_el")
    _hist(w_tot_mm,    "Total midspan deflection w_total [mm]",  f"MC (N={N_MC}) Histogram: w_total (incl. δ0)")
    _hist(s_max_mm,    "Interface slip s_max [mm]",              f"MC (N={N_MC}) Histogram: s_max")
    _hist(s_tot_mm,    "Total slip s_total [mm]",                f"MC (N={N_MC}) Histogram: s_total = s_max + δ0")
    _hist(eta_arr,     "Degree of interaction η [-]",            f"MC (N={N_MC}) Histogram: η")
    _hist(M_ext_kNm,   "External midspan moment M_ext [kN·m]",   f"MC (N={N_MC}) Histogram: M_ext")
    _hist(M_fat_kNm,   "Slip-induced moment M_fat [kN·m]",       f"MC (N={N_MC}) Histogram: M_fat")
    _hist(M_rest_kNm,  "Remaining moment M_rest [kN·m]",         f"MC (N={N_MC}) Histogram: M_rest")

    # ---- SCATTERS ----
    _scatter(alpha_arr, delta_el_mm,
             "Damage factor α [-]", "Elastic deflection δ_el [mm]",
             "MC Scatter: δ_el vs stiffness loss (α)",
             annotate=True, labels=labels, max_labels=25)

    _scatter(r_arr, du_mm_arr,
             "Life ratio r = N/Nf [-]", "Fatigue offset δ0 [mm]",
             "MC Scatter: δ0 (Hanswille) vs fatigue life ratio r",
             annotate=True, labels=labels, max_labels=25)

    _scatter(L_arr, w_tot_mm,
             "Span length L [m]", "Total deflection w_total [mm]",
             "MC Scatter: w_total vs span length L",
             annotate=True, labels=labels, max_labels=25)

    _scatter(du_mm_arr, s_tot_mm,
             "Fatigue offset δ0 [mm]", "Total slip s_total [mm]",
             "MC Scatter: s_total vs fatigue offset δ0",
             annotate=True, labels=labels, max_labels=25)

    # ---- load–slip MC bands ----
    band = input("\nDo you want MC load–slip band plots (well pair, poor pair, α-family)? (y/n): ").strip().lower()
    if band in ("y", "yes"):
        # pick up to 20 random samples to keep plots readable
        n_show = min(20, N_MC)
        idx = np.arange(N_MC)
        rng.shuffle(idx)
        idx = idx[:n_show]

        # axis extent: ensure we show up to max offset + 1 mm
        delta_max_mm = max(1.5, float(np.max(du_mm_arr[idx]) + 1.0))

        # (1) Well-welded band: α=1, varying δ0
        k_good = k_stud_good_N_per_mm
        plot_load_slip_band_well(k_good_N_per_mm=k_good,
                                 du_mm_samples=du_mm_arr[idx],
                                 delta_max_mm=delta_max_mm)

        # (2) Poorly-welded band: use representative α (mean of shown)
        alpha_rep = float(np.mean(alpha_arr[idx]))
        k_poor = alpha_rep * k_good
        plot_load_slip_band_poor(k_poor_N_per_mm=k_poor,
                                 du_mm_samples=du_mm_arr[idx],
                                 alpha_value=alpha_rep,
                                 delta_max_mm=delta_max_mm)

        # (3) α-family (no fatigue offset)
        plot_damage_family(k_good_N_per_mm=k_good,
                           alpha_min=alpha_min, alpha_max=alpha_max,
                           n_alphas=7,
                           delta_max_mm=delta_max_mm)
        # ============================================================
    # EXPORT SAMPLE-WISE Mpl_Rd FOR LATER re-rt COMPARISON
    # Paste inside run_monte_carlo()
    # ============================================================
    import pandas as pd
    import os

    os.makedirs(OUTDIR, exist_ok=True)

    def _mpl_rd_for_sample(L_local, b_eff_local):
        fy_local = fy
        gamma_M0_local = gamma_M0
        gamma_c_local = gamma_c
        alpha_cc_local = alpha_cc

        f_yd_local = fy_local / gamma_M0_local
        f_cd_local = alpha_cc_local * (f_ck * 1e6) / gamma_c_local   # [Pa]

        Ns_local = A_s * f_yd_local
        xp = Ns_local / (0.85 * f_cd_local * b_eff_local)
        ys_from_top = t_c + h_s / 2.0

        if xp <= t_c + 1e-12:
            Nc_local = 0.85 * f_cd_local * b_eff_local * xp
            xc_from_top = xp / 2.0
            z_pl = ys_from_top - xc_from_top
            Mpl_Rd_local = Ns_local * z_pl
        else:
            Nc_local = 0.85 * f_cd_local * b_eff_local * t_c
            Npress = Ns_local - Nc_local
            y_top_steel = t_c

            cap_flange = 2.0 * f_yd_local * b_f * t_f

            if Npress <= cap_flange + 1e-12:
                h_star = Npress / (2.0 * f_yd_local * b_f)
                y_press = y_top_steel + h_star / 2.0
            else:
                N_in_web = Npress - cap_flange
                h_web_comp = N_in_web / (2.0 * f_yd_local * t_w)

                y_flange_c = y_top_steel + t_f / 2.0
                y_web_top = y_top_steel + t_f
                y_web_c = y_web_top + h_web_comp / 2.0

                Aeq_flange = b_f * t_f
                Aeq_web = t_w * h_web_comp
                y_press = (Aeq_flange * y_flange_c + Aeq_web * y_web_c) / (Aeq_flange + Aeq_web)

            xc_from_top = t_c / 2.0
            Mpl_Rd_local = (Ns_local * ys_from_top) + (Nc_local * xc_from_top) - (Npress * y_press)

        return Mpl_Rd_local / 1e3   # [kNm]

    Mpl_Rd_kNm_arr = np.zeros(N_MC)
    for i in range(N_MC):
        L_local = L_arr[i]
        b_eff_local = L_local / 8.0
        Mpl_Rd_kNm_arr[i] = _mpl_rd_for_sample(L_local, b_eff_local)

    df_mplrd_export = pd.DataFrame({
        "sample_id": np.arange(N_MC, dtype=int),
        "run_tag": RUN_TAG,
        "L_m": L_arr,
        "alpha": alpha_arr,
        "fatigue_ratio_r": r_arr,
        "P_kN": P_kN_arr,
        "Mpl_Rd_kNm": Mpl_Rd_kNm_arr
    })

    outfile_mplrd = os.path.join(OUTDIR, f"mplrd_samples_{RUN_TAG}.csv")
    df_mplrd_export.to_csv(outfile_mplrd, index=False)
    print(f"Saved -> {outfile_mplrd}")
    # ============================================================
    # ---- Summary ----
    print("\n=== MONTE CARLO SUMMARY ===")
    print(f"N_MC = {N_MC}")
    print(f"Lengths (discrete) = {lengths}")
    print(f"α range = [{alpha_min:.3f}, {alpha_max:.3f}]")
    print(f"r range = [{r_min:.4f}, {r_max:.4f}]  (Hanswille clipped near 1.0 internally)")
    print(f"δ0 [mm] : mean={du_mm_arr.mean():.3f}, std={du_mm_arr.std():.3f}, max={du_mm_arr.max():.3f}")
    print(f"δ_el [mm]: mean={delta_el_mm.mean():.2f}, std={delta_el_mm.std():.2f}, max={delta_el_mm.max():.2f}")
    print(f"w_tot [mm]: mean={w_tot_mm.mean():.2f}, std={w_tot_mm.std():.2f}, max={w_tot_mm.max():.2f}")
    print(f"s_max [mm]: mean={s_max_mm.mean():.3f}, std={s_max_mm.std():.3f}, max={s_max_mm.max():.3f}")
    print(f"s_tot [mm]: mean={s_tot_mm.mean():.3f}, std={s_tot_mm.std():.3f}, max={s_tot_mm.max():.3f}")
    print("=== END SUMMARY ===\n")


try:
    run_monte_carlo()
except Exception as e:
    print("\n[Warning] Monte Carlo failed:")
    print(" ", e)
    print("\nChecklist before running MC:")
    print("  1) batch_lengths exists and has exactly 4 values (your batch input ran).")
    print("  2) case_response(k_s_case) exists (your function).")
    print("  3) k_s_good, k_stud_good_N_per_mm, Pu0_kN, Pmax_kN, DeltaP_kN exist.")
    print("  4) b_f, t_f, t_w, gamma_M0, gamma_c, gamma_G, gamma_Q exist.")
    print(f"x range = [{x_min:.2f}, {x_max:.2f}]")
    print(f"r range = [{r_min:.4f}, {r_max:.4f}] (internally clipped near 1.0 to avoid blow-up)")
    print(f"Δu [mm]: mean={du_mm_arr.mean():.3f}, std={du_mm_arr.std():.3f}, max={du_mm_arr.max():.3f}")
    print(f"δ_el [mm]: mean={delta_el_mm.mean():.2f}, std={delta_el_mm.std():.2f}")
    print(f"w_tot [mm]: mean={w_tot_mm.mean():.2f}, std={w_tot_mm.std():.2f}")
    print(f"s_max [mm]: mean={s_max_mm.mean():.3f}, std={s_max_mm.std():.3f}")
    print(f"s_tot [mm]: mean={s_tot_mm.mean():.3f}, std={s_tot_mm.std():.3f}")
    print("=== END SUMMARY ===\n")
