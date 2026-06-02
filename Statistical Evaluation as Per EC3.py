# -*- coding: utf-8 -*-
"""
Created on Mon Mar 30 13:34:21 2026

@author: Rana Muhammad Junaid
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# EN 1990 ANNEX D — STATISTICAL EVALUATION OF γ_M USING r = Mpl,Rd
#
# WHAT THIS SCRIPT DOES:
#   1. Reads:
#        - mplrd_samples_NO_SAFETY.csv
#        - mplrd_samples_WITH_SAFETY.csv
#   2. Builds the true re–rt diagram:
#        r_e = Mpl,Rd from NO_SAFETY
#        r_t = Mpl,Rd from WITH_SAFETY
#   3. Extracts stiffness variance V_k from the fan plot range α ∈ [0.70, 1.00]
#   4. Runs Annex D / Tankova procedure twice:
#        - Simulation A: without V_k
#        - Simulation B: with V_k
#   5. Produces Claude-style plots:
#        - re–rt diagram
#        - δ histogram
#        - γ_M comparison bar chart
#        - variance contribution chart
# =============================================================================

OUTDIR = "compare_oneL"
RESULTDIR = os.path.join(OUTDIR, "annexD_results")
os.makedirs(RESULTDIR, exist_ok=True)

FILE_RE = os.path.join(OUTDIR, "mplrd_samples_NO_SAFETY.csv")
FILE_RT = os.path.join(OUTDIR, "mplrd_samples_WITH_SAFETY.csv")

if not os.path.exists(FILE_RE):
    raise FileNotFoundError(f"Missing file: {FILE_RE}")
if not os.path.exists(FILE_RT):
    raise FileNotFoundError(f"Missing file: {FILE_RT}")

print("\n" + "=" * 65)
print("  EN 1990 ANNEX D — STATISTICAL EVALUATION OF γ_M")
print("  Resistance variable: r = Mpl,Rd")
print("=" * 65)

# -----------------------------------------------------------------------------
# STEP 1 — Read and merge sample-wise results
# -----------------------------------------------------------------------------
df_re = pd.read_csv(FILE_RE)   # NO_SAFETY → reference
df_rt = pd.read_csv(FILE_RT)   # WITH_SAFETY → design model

df = df_re.merge(
    df_rt,
    on="sample_id",
    suffixes=("_re", "_rt")
)

# Define re and rt
r_e_arr = df["Mpl_Rd_kNm_re"].to_numpy(dtype=float)
r_t_arr = df["Mpl_Rd_kNm_rt"].to_numpy(dtype=float)

# Clean
mask = np.isfinite(r_e_arr) & np.isfinite(r_t_arr) & (r_t_arr > 0.0)
r_e_arr = r_e_arr[mask]
r_t_arr = r_t_arr[mask]

if len(r_e_arr) < 10:
    raise ValueError("Too few valid paired samples after cleaning.")

n = len(r_e_arr)

print(f"\n--- Paired sample data loaded ---")
print(f"  Number of valid paired samples   = {n}")
print(f"  Mean r_e = mean(Mpl,Rd no safety)= {np.mean(r_e_arr):.4f} kNm")
print(f"  Mean r_t = mean(Mpl,Rd with sf)  = {np.mean(r_t_arr):.4f} kNm")

# -----------------------------------------------------------------------------
# STEP 2 — Extract V_k from the stiffness fan
#
# α in your fan goes from 0.70 to 1.00.
# Assuming α ~ Uniform[0.70, 1.00]:
#   μ_α  = (α_min + α_max)/2
#   σ_α  = (α_max - α_min)/(2√3)
#   V_k  = σ_α / μ_α
# -----------------------------------------------------------------------------
alpha_min_fan = 0.70
alpha_max_fan = 1.00

mu_alpha  = (alpha_min_fan + alpha_max_fan) / 2.0
sig_alpha = (alpha_max_fan - alpha_min_fan) / (2.0 * np.sqrt(3.0))
V_k       = sig_alpha / mu_alpha

# rt_mean= np.mean(r_t_arr)
# rt_std=np.std(r_t_arr)
# V_k       = rt_std / rt_mean

print(f"\n--- Stiffness variance extracted from fan plot ---")
print(f"  α range             : [{alpha_min_fan:.2f}, {alpha_max_fan:.2f}]")
print(f"\n--- Stiffness variance extracted from array ---")
print(f"  sig_alpha                 = {sig_alpha:.4f}")
print(f"  mu_alpha                = {mu_alpha:.4f}")
print(f"  V_k (stiffness CoV) = {V_k:.4f}  ({V_k*100:.1f}%)")

# -----------------------------------------------------------------------------
# STEP 3 — Eurocode / Annex-D basic-variable CoVs:
#   V_fy = 0.058
#   V_A  = 0.040
#   V_I  = 0.040
#
# Simulation A — without V_k
# Simulation B — with V_k
# -----------------------------------------------------------------------------
V_fy = 0.058
V_A  = 0.040
V_I  = 0.040
V_E  = 0.050
Vrt_A = np.sqrt(V_fy**2 + V_A**2 + V_I**2 + V_E**2)
Vrt_B = np.sqrt(V_fy**2 + V_A**2 + V_I**2 + V_E**2 + V_k**2)

print(f"\n--- Coefficient of variation of basic variables ---")
print(f"  V_fy (yield strength)             = {V_fy:.4f}  ({V_fy*100:.1f}%)")
print(f"  V_E (YOUNG'S MODULUS)             = {V_E:.4f}  ({V_E*100:.1f}%)")
print(f"  V_A  (section area)               = {V_A:.4f}  ({V_A*100:.1f}%)")
print(f"  V_I  (moment of inertia)          = {V_I:.4f}  ({V_I*100:.1f}%)")
print(f"  V_k  (stiffness from fan)         = {V_k:.4f}  ({V_k*100:.1f}%)")
print(f"  Vrt WITHOUT V_k  (Sim. A)         = {Vrt_A:.4f}  ({Vrt_A*100:.1f}%)")
print(f"  Vrt WITH V_k     (Sim. B)         = {Vrt_B:.4f}  ({Vrt_B*100:.1f}%)")

# -----------------------------------------------------------------------------
# STEP 4 — EN 1990 Annex D / Tankova procedure
# -----------------------------------------------------------------------------
def en1990_tankova(r_e, r_t, Vrt, label):
        """
        EN 1990 Annex D procedure based on Tankova et al. (2014), large-sample form.
        Here:
          r_e = reference resistance
          r_t = design/theoretical resistance
        """

        n_local = len(r_e)

        # Step 3: correction factor b
        b = np.sum(r_e * r_t) / np.sum(r_t ** 2)

        # Step 4: error term
        delta_i = r_e / (b * r_t)
        Delta_i = np.log(delta_i)
        Delta_bar = np.mean(Delta_i)
        s2_Delta = np.var(Delta_i, ddof=1)
        V_delta = np.sqrt(np.exp(s2_Delta) - 1.0)

        # Combined CoV (Tankova Eq. 29)
        Vr = np.sqrt(V_delta**2 + Vrt**2)

        # Step 7: lognormal parameters (Tankova Eqs. 30–32)
        Q_delta = np.sqrt(np.log(V_delta**2 + 1.0))
        Q_rt    = np.sqrt(np.log(Vrt**2 + 1.0))
        Q       = np.sqrt(np.log(Vr**2 + 1.0))

        # Practical approximation for your current script:
        # characteristic resistance r_k ≈ mean(r_t)
        # mean model resistance g_rt(X_m) ≈ mean(r_t)
        r_k = np.mean(r_t)
        g_rt_Xm = np.mean(r_t)

        # Large-sample design fractile factor
        k_d_inf = 0.8 * 3.8   # = 3.04

        # Design resistance
        r_d = b * g_rt_Xm * np.exp(-k_d_inf * Q - 0.5 * Q**2)

        # Partial safety factor
        gamma_M = r_k / r_d

        print(f"\n{'─'*65}")
        print(f"  Simulation: {label}")
        print(f"{'─'*65}")
        print(f"  n samples                          = {n_local}")
        print(f"  Step 3  b  (mean correction)       = {b:.5f}")
        print(f"  Step 4  s²_Δ (log-variance)        = {s2_Delta:.6f}")
        print(f"          V_δ  (model scatter CoV)   = {V_delta:.5f}  ({V_delta*100:.2f}%)")
        print(f"  Step 6  Vrt  (basic variables)     = {Vrt:.5f}  ({Vrt*100:.2f}%)")
        print(f"          Vr   (combined CoV)        = {Vr:.5f}  ({Vr*100:.2f}%)")
        print(f"  Step 7  Q_δ                        = {Q_delta:.5f}")
        print(f"          Q_rt                       = {Q_rt:.5f}")
        print(f"          Q                          = {Q:.5f}")
        print(f"          r_k                        = {r_k:.4f} kNm")
        print(f"          r_d                        = {r_d:.4f} kNm")
        print(f"          g_rt(X_m)                  = {g_rt_Xm:.4f} kNm")
        print(f"  {'─'*55}")
        print(f"  γ_M  (required)                   = {gamma_M:.4f}")
        ec3_limit = 1.10
        ok = "✓ within EC3 limit (≤ 1.10)" if gamma_M <= ec3_limit else "✗ exceeds EC3 limit (> 1.10)"
        print(f"  EC3 check                         → {ok}")
        print(f"{'─'*65}")

        return {
            "b": b,
            "delta_i": delta_i,
            "Delta_i": Delta_i,
            "Delta_bar": Delta_bar,
            "s2_Delta": s2_Delta,
            "V_delta": V_delta,
            "Vr": Vr,
            "Q_delta": Q_delta,
            "Q_rt": Q_rt,
            "Q": Q,
            "r_k": r_k,
            "r_d": r_d,
            "g_rt_Xm": g_rt_Xm,
            "gamma_M": gamma_M,
            "Vrt": Vrt
        }

res_A = en1990_tankova(
    r_e=r_e_arr,
    r_t=r_t_arr,
    Vrt=Vrt_A,
    label="A — without V_k  (Eurocode variables only)"
)

res_B = en1990_tankova(
    r_e=r_e_arr,
    r_t=r_t_arr,
    Vrt=Vrt_B,
    label="B — with V_k from fan plot"
)

delta_gamma = res_B["gamma_M"] - res_A["gamma_M"]

print(f"\n  Effect of including V_k on γ_M:  Δγ_M = {delta_gamma:+.4f}")
print("  (positive = stiffness variance increases the required safety factor)")

# -----------------------------------------------------------------------------
# STEP 5 — SAVE MERGED DATA
# -----------------------------------------------------------------------------
df_out = pd.DataFrame({
    "sample_id": np.arange(len(r_e_arr)),
    "r_e_kNm": r_e_arr,
    "r_t_kNm": r_t_arr,
    "delta_i": res_A["delta_i"],
    "Delta_i": res_A["Delta_i"]
})
df_out.to_csv(os.path.join(RESULTDIR, "paired_re_rt_data.csv"), index=False)

# -----------------------------------------------------------------------------
# STEP 6 — PLOTS
# -----------------------------------------------------------------------------

# --- Plot 1: re–rt diagram ---
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(r_t_arr, r_e_arr, s=10, alpha=0.35, color="steelblue",
           label="MC samples  (each point = one realisation)")

lo = min(r_t_arr.min(), r_e_arr.min()) * 0.95
hi = max(r_t_arr.max(), r_e_arr.max()) * 1.05
ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Bisector  r_e = r_t")
b_val = float(res_A["b"])
ax.plot([lo, hi], [b_val * lo, b_val * hi], "r-", linewidth=2.0,
        label=f"Mean line  r_e = b·r_t   (b = {b_val:.3f})")

ax.set_xlabel("Design resistance  r_t  [kNm]  (WITH_SAFETY)", fontsize=11)
ax.set_ylabel("Reference resistance  r_e  [kNm]  (NO_SAFETY)", fontsize=11)
ax.set_title("re–rt diagram  (EN 1990 Annex D / Tankova Fig. 2.4 equivalent)", fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTDIR, "re_rt_diagram.png"), dpi=300)
plt.show()

# --- Plot 2: δ_i distribution ---
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(res_A["delta_i"], bins=30, color="goldenrod", edgecolor="black", alpha=0.85)
ax.axvline(1.0, color="k", linestyle="--", linewidth=1.3, label="δ = 1")
ax.set_xlabel("Error term  δ_i = r_e,i / (b·r_t,i)  [−]", fontsize=10)
ax.set_ylabel("Frequency", fontsize=10)
ax.set_title("Distribution of error term δ_i  (Tankova Eq. 16)", fontsize=10)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTDIR, "delta_histogram.png"), dpi=300)
plt.show()

# --- Plot 3: γ_M comparison bar chart ---
labels_bar = ["γ_M  Sim.A\n(without V_k)", "γ_M  Sim.B\n(with V_k)"]
values_bar = [res_A["gamma_M"], res_B["gamma_M"]]
colors_bar = ["steelblue", "tomato"]

fig, ax = plt.subplots(figsize=(6, 5))
bars = ax.bar(labels_bar, values_bar, color=colors_bar, edgecolor="black", alpha=0.85, width=0.45)
ax.axhline(1.0, color="k", linestyle="--", linewidth=1.3, label="γ_M = 1.0")
ax.axhline(1.1, color="purple", linestyle="--", linewidth=1.3, label="γ_M = 1.1  (EC3 stability)")
for bar, val in zip(bars, values_bar):
    ax.text(bar.get_x() + bar.get_width()/2.0, val + 0.003,
            f"{val:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_ylabel("Required partial safety factor  γ_M  [−]", fontsize=11)
ax.set_title(f"Effect of stiffness variance V_k = {V_k*100:.1f}% on γ_M\n(Δγ_M = {delta_gamma:+.4f})", fontsize=11)
ax.set_ylim(0, max(values_bar) * 1.35)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(RESULTDIR, "gammaM_comparison.png"), dpi=300)
plt.show()

# --- Plot 4: variance breakdown ---
components_A = {"V_fy": V_fy**2, "V_A": V_A**2, "V_I": V_I**2, "V_E": V_E**2}
components_B = {"V_fy": V_fy**2, "V_A": V_A**2, "V_I": V_I**2,"V_E": V_E**2, "V_k": V_k**2}

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax_i, comp, ttl, color in zip(
        axes,
        [components_A, components_B],
        ["Sim. A — without V_k", "Sim. B — with V_k"],
        [["#4C72B0", "#55A868", "#C44E52", "#8172B3"], ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#DD8452"]]):
    vals = list(comp.values())
    keys = list(comp.keys())
    total = sum(vals)
    pcts = [100.0 * v / total for v in vals]
    ax_i.pie(
        pcts,
        labels=[f"{k}\n({p:.1f}%)" for k, p in zip(keys, pcts)],
        colors=color,
        startangle=90
    )
    ax_i.set_title(f"{ttl}\nVrt = {np.sqrt(total)*100:.1f}%", fontsize=10)

plt.suptitle("Variance breakdown of basic input variables  (Vrt²)", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(RESULTDIR, "variance_breakdown.png"), dpi=300)
plt.show()

# -----------------------------------------------------------------------------
# FINAL SUMMARY TABLE
# -----------------------------------------------------------------------------
print("\n" + "=" * 65)
print("  FINAL γ_M SUMMARY  (EN 1990 Annex D, Tankova Table 2.1)")
print("=" * 65)
print(f"  {'Quantity':<40} {'Sim. A':>10} {'Sim. B':>10}")
print(f"  {'─'*60}")
print(f"  {'V_rt  (basic variables CoV)':<40} {Vrt_A*100:>9.2f}% {Vrt_B*100:>9.2f}%")
print(f"  {'V_δ   (model scatter CoV)':<40} {res_A['V_delta']*100:>9.2f}% {res_B['V_delta']*100:>9.2f}%")
print(f"  {'Q     (combined log-normal spread)':<40} {res_A['Q']:>10.5f} {res_B['Q']:>10.5f}")
print(f"  {'r_d   (design resistance)':<40} {res_A['r_d']:>9.4f} {res_B['r_d']:>9.4f}")
print(f"  {'γ_M   (required safety factor)':<40} {res_A['gamma_M']:>10.4f} {res_B['gamma_M']:>10.4f}")
print(f"  {'Δγ_M  (effect of V_k)':<40} {delta_gamma:>+10.4f}")
print(f"  {'─'*60}")
print(f"  Note: V_k = {V_k*100:.1f}% extracted from α ∈ [{alpha_min_fan:.2f}, {alpha_max_fan:.2f}]")
print("=" * 65 + "\n")