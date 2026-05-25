"""
Engineering → True stress-strain conversion with Bridgman correction.

Theory
------
Pre-necking (volume conservation holds over full gauge):
    ε_true = ln(1 + ε_eng)
    σ_true = σ_eng · (1 + ε_eng)

Post-necking (triaxial stress state in the neck):
  The measured load gives an *average* axial true stress σ_avg = F / A_neck.
  The actual uniaxial flow stress is lower:

        σ_flow = σ_avg / B(a/R)

  Bridgman (1952) correction factor:
        B(a/R) = (1 + 2R/a) · ln(1 + a/(2R))   ≥ 1

  where  a = current minimum neck radius  [mm]
         R = neck profile curvature radius [mm]

  B = 1 (no correction) when a/R = 0 (no necking),
  B > 1 when a/R > 0 (correction reduces apparent stress to true flow stress).

a/R sources (priority order)
  1. Measured geometry  – supply columns 2 & 3 in the CSV (most accurate).
  2. Constant value     – use --const-a-over-R (common engineering estimate).
  3. Empirical model    – LeRoy et al. (1981) linear fit:
          a/R = max(0, C0 + C1 · ε_local)
     where ε_local = local true strain at minimum neck cross-section,
     computed from diameter measurements as ε_local = 2·ln(d0 / d_min).
     Coefficients C0=-0.12, C1=0.21 calibrated for structural steels.
     NOTE: ε_local is a *local* quantity, typically 3–10× larger than the
     global engineering strain increment after necking.  Without geometric
     measurements, this formula is a rough guide only; --const-a-over-R
     is preferred in that case.

Usage
-----
  python eng_to_true_bridgman.py data.csv -E 210000 [options]

CSV format (header rows starting with '#' are ignored):
  col 0 : engineering strain       (dimensionless)
  col 1 : engineering stress       (MPa)
  col 2 : minimum neck radius a    (mm)  ← optional, enables Bridgman mode 1
  col 3 : neck curvature radius R  (mm)  ← optional, enables Bridgman mode 1

Options
-------
  -E / --youngs-modulus MPa   : add plastic strain column for Abaqus
  --const-a-over-R FLOAT      : constant a/R for entire post-necking region
  --bridgman-points N         : apply correction to only first N post-UTS rows
  --C0, --C1                  : LeRoy empirical coefficients
  --no-plot                   : skip interactive plot window
  -o / --output PATH          : output CSV path

Abaqus output
-------------
  <stem>_true.csv              – full results table
  <stem>_abaqus_plastic.inp    – *Plastic keyword data (σ_flow, ε_plastic)
  <stem>_plot.png              – three-panel figure
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Core conversion functions
# ---------------------------------------------------------------------------

def eng_to_true(eps_eng: np.ndarray, sig_eng: np.ndarray):
    """Volume-conservation conversion (valid before necking)."""
    return np.log(1.0 + eps_eng), sig_eng * (1.0 + eps_eng)


def bridgman_factor(a_over_R: np.ndarray) -> np.ndarray:
    """
    B = (1 + 2R/a) · ln(1 + a/(2R)).
    Analytically B→1 as a/R→0; the limit is enforced explicitly.
    σ_flow = σ_avg / B  (B ≥ 1 → correction reduces apparent stress).
    """
    x = np.atleast_1d(np.asarray(a_over_R, dtype=float))
    B = np.ones_like(x)
    m = x > 1e-12
    B[m] = (1.0 + 2.0 / x[m]) * np.log(1.0 + x[m] / 2.0)
    return B


def empirical_a_over_R(eps_local: np.ndarray,
                        C0: float = -0.12,
                        C1: float = 0.21) -> np.ndarray:
    """
    LeRoy et al. (1981) fit: a/R = max(0, C0 + C1·ε_local).
    eps_local must be the local neck true strain (from diameter measurements),
    not the global engineering strain increment.
    """
    return np.maximum(0.0, C0 + C1 * eps_local)


def find_necking_index(sig_eng: np.ndarray) -> int:
    """Row index of the UTS (first peak in engineering stress)."""
    return int(np.argmax(sig_eng))


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def convert(eps_eng: np.ndarray,
            sig_eng: np.ndarray,
            a_arr: np.ndarray | None = None,
            R_arr: np.ndarray | None = None,
            const_a_over_R: float | None = None,
            C0: float = -0.12,
            C1: float = 0.21,
            E: float | None = None,
            neck_bridgman_points: int = 0) -> pd.DataFrame:
    """
    Parameters
    ----------
    eps_eng, sig_eng        : engineering arrays (same length, sorted by strain)
    a_arr, R_arr            : measured neck geometry per row (mode 1)
    const_a_over_R          : constant a/R for all post-necking rows (mode 2)
    C0, C1                  : LeRoy empirical coefficients (mode 3)
    E                       : Young's modulus [MPa]; enables plastic-strain col
    neck_bridgman_points    : 0 = correct all post-UTS rows; N = only first N

    Returns
    -------
    DataFrame columns:
        eps_eng, sig_eng,
        eps_true, sig_true_avg,  — full-curve standard conversion
        a_over_R, bridgman_B,    — geometry / correction factor
        sig_flow,                — Bridgman-corrected flow stress
        region,                  — 'plastic' | 'UTS' | 'necking'
        [eps_plastic]            — only if E supplied
    """
    n = len(eps_eng)
    i_uts = find_necking_index(sig_eng)

    eps_true, sig_true_avg = eng_to_true(eps_eng, sig_eng)

    region = np.full(n, 'plastic', dtype=object)
    region[i_uts:]  = 'necking'
    region[i_uts]   = 'UTS'

    # --- determine Bridgman window ---
    bridgman_end = n if neck_bridgman_points == 0 \
                   else min(i_uts + 1 + neck_bridgman_points, n)
    neck_sl = slice(i_uts, bridgman_end)

    # --- build a/R array ---
    a_over_R_arr = np.zeros(n)
    bridgman_mode = 'none'

    if a_arr is not None and R_arr is not None:
        # Mode 1: measured geometry
        with np.errstate(divide='ignore', invalid='ignore'):
            meas = np.where(R_arr > 0, a_arr / R_arr, 0.0)
        a_over_R_arr[neck_sl] = meas[neck_sl]
        bridgman_mode = 'measured'
    elif const_a_over_R is not None:
        # Mode 2: constant
        a_over_R_arr[neck_sl] = const_a_over_R
        bridgman_mode = 'constant'
    else:
        # Mode 3: LeRoy empirical on local true strain
        # ε_local = local neck true strain = 2·ln(d0/d_min)
        # Approximated here as the global true strain (underestimate; see docs)
        eps_local = eps_true[neck_sl] - eps_true[i_uts]
        a_over_R_arr[neck_sl] = empirical_a_over_R(eps_local, C0=C0, C1=C1)
        bridgman_mode = 'LeRoy-empirical'

    # --- Bridgman factor and corrected flow stress ---
    B_arr = np.ones(n)
    B_arr[neck_sl] = bridgman_factor(a_over_R_arr[neck_sl])

    sig_flow = sig_true_avg.copy()
    sig_flow[neck_sl] = sig_true_avg[neck_sl] / B_arr[neck_sl]

    df = pd.DataFrame({
        'eps_eng':      eps_eng,
        'sig_eng':      sig_eng,
        'eps_true':     eps_true,
        'sig_true_avg': sig_true_avg,
        'a_over_R':     a_over_R_arr,
        'bridgman_B':   B_arr,
        'sig_flow':     sig_flow,
        'region':       region,
    })
    df.attrs['bridgman_mode'] = bridgman_mode

    if E is not None and E > 0:
        df['eps_plastic'] = np.maximum(0.0, df['eps_true'] - df['sig_flow'] / E)

    return df


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_csv(path: str):
    raw = pd.read_csv(path, header=None, comment='#')
    cols = raw.shape[1]
    eps_eng = raw.iloc[:, 0].to_numpy(float)
    sig_eng = raw.iloc[:, 1].to_numpy(float)
    a_arr   = raw.iloc[:, 2].to_numpy(float) if cols >= 3 else None
    R_arr   = raw.iloc[:, 3].to_numpy(float) if cols >= 4 else None
    return eps_eng, sig_eng, a_arr, R_arr


def save_results(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, float_format='%.6g')
    print(f"Full results  → {path}")


def save_abaqus_inp(df: pd.DataFrame, path: str):
    """Abaqus *Plastic keyword input block (true stress, plastic strain)."""
    if 'eps_plastic' not in df.columns:
        print("Abaqus table skipped (no -E supplied).")
        return
    tbl = (df[df['eps_plastic'] >= 0]
           .drop_duplicates(subset='eps_plastic', keep='first')
           .sort_values('eps_plastic'))
    with open(path, 'w') as f:
        f.write("** True Stress (MPa), Plastic Strain\n")
        f.write("** Source: eng_to_true_bridgman.py  (Bridgman corrected)\n")
        f.write("*Plastic\n")
        for _, r in tbl.iterrows():
            f.write(f"{r['sig_flow']:.4f}, {r['eps_plastic']:.6f}\n")
    print(f"Abaqus *Plastic → {path}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(df: pd.DataFrame,
                 show: bool = True,
                 save_path: str | None = None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    i_uts = df.index[df['region'] == 'UTS'][0]
    eps_uts = df.loc[i_uts, 'eps_true']

    # --- panel 1: engineering ---
    ax = axes[0]
    ax.plot(df['eps_eng'], df['sig_eng'], 'k-o', ms=4)
    ax.axvline(df.loc[i_uts, 'eps_eng'], color='r', ls=':', lw=1.2,
               label='UTS / necking onset')
    ax.set_xlabel('Engineering Strain')
    ax.set_ylabel('Engineering Stress  (MPa)')
    ax.set_title('Engineering Curve')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- panel 2: true stress ---
    ax = axes[1]
    pre  = df[df['region'] == 'plastic']
    uts  = df[df['region'] == 'UTS']
    neck = df[df['region'] == 'necking']

    ax.plot(pre['eps_true'],  pre['sig_flow'],     'b-o', ms=4, label='Pre-neck (standard)')
    ax.plot(uts['eps_true'],  uts['sig_true_avg'], 'rs',  ms=7, label='UTS')
    ax.plot(neck['eps_true'], neck['sig_true_avg'],'b--o',ms=4, label='Post-neck avg (no correction)')
    ax.plot(neck['eps_true'], neck['sig_flow'],    'r-o', ms=4, label='Post-neck flow (Bridgman)')
    ax.axvline(eps_uts, color='gray', ls=':', lw=1)
    ax.set_xlabel('True Strain')
    ax.set_ylabel('Stress  (MPa)')
    ax.set_title('True Stress–Strain\n(Bridgman correction after UTS)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- panel 3: Bridgman factor ---
    ax = axes[2]
    ax.plot(df['eps_true'], df['bridgman_B'], 'g-o', ms=4, label='B factor')
    ax.axhline(1.0, color='gray', ls='--', lw=1)
    ax.axvline(eps_uts, color='gray', ls=':', lw=1, label='UTS')
    ax.set_xlabel('True Strain')
    ax.set_ylabel('Bridgman B  =  σ_avg / σ_flow')
    ax.set_title(f'Correction Factor\n[mode: {df.attrs.get("bridgman_mode", "?")}]')
    ax.set_ylim(bottom=0.95)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot          → {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    p = argparse.ArgumentParser(
        description='Engineering → True stress-strain with Bridgman correction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument('csv',
                   help='Input CSV (eps_eng, sig_eng [, a_mm, R_mm])')
    p.add_argument('-E', '--youngs-modulus', type=float, default=None,
                   metavar='MPa',
                   help="Young's modulus → add plastic strain for Abaqus")
    p.add_argument('--const-a-over-R', type=float, default=None,
                   metavar='FLOAT',
                   help='Constant a/R value for post-necking region (mode 2)')
    p.add_argument('--C0', type=float, default=-0.12,
                   help='LeRoy a/R intercept (default -0.12)')
    p.add_argument('--C1', type=float, default=0.21,
                   help='LeRoy a/R slope    (default  0.21)')
    p.add_argument('--bridgman-points', type=int, default=0, metavar='N',
                   help='Apply Bridgman to first N post-UTS rows (0=all)')
    p.add_argument('--no-plot', action='store_true',
                   help='Skip interactive plot window')
    p.add_argument('-o', '--output', default=None,
                   help='Output CSV path (default: <input>_true.csv)')
    return p


def main():
    args = build_parser().parse_args()

    eps_eng, sig_eng, a_arr, R_arr = load_csv(args.csv)
    print(f"Loaded {len(eps_eng)} points from '{args.csv}'")

    i_uts = find_necking_index(sig_eng)
    print(f"UTS at index {i_uts}: "
          f"ε_eng={eps_eng[i_uts]:.4f}, σ_eng={sig_eng[i_uts]:.2f} MPa")

    if a_arr is not None and R_arr is not None:
        print("Bridgman mode: measured a, R columns")
    elif args.const_a_over_R is not None:
        print(f"Bridgman mode: constant a/R = {args.const_a_over_R:.4f}")
    else:
        print(f"Bridgman mode: LeRoy empirical  C0={args.C0}  C1={args.C1}")
        if args.C0 < 0:
            threshold = -args.C0 / args.C1
            print(f"  NOTE: local neck strain must exceed {threshold:.2f} for"
                  " non-zero a/R.\n"
                  "  Without diameter measurements, consider --const-a-over-R.")

    df = convert(
        eps_eng, sig_eng,
        a_arr=a_arr, R_arr=R_arr,
        const_a_over_R=args.const_a_over_R,
        C0=args.C0, C1=args.C1,
        E=args.youngs_modulus,
        neck_bridgman_points=args.bridgman_points,
    )

    # summary table
    neck = df[df['region'].isin(['UTS', 'necking'])]
    if not neck.empty:
        print("\nPost-necking Bridgman summary:")
        print(f"  {'ε_true':>8}  {'σ_avg':>9}  {'a/R':>7}  {'B':>7}  {'σ_flow':>9}")
        for _, r in neck.iterrows():
            print(f"  {r['eps_true']:8.5f}  {r['sig_true_avg']:9.2f}  "
                  f"{r['a_over_R']:7.4f}  {r['bridgman_B']:7.5f}  "
                  f"{r['sig_flow']:9.2f}")

    stem = args.output.rsplit('.', 1)[0] if args.output \
           else args.csv.rsplit('.', 1)[0]
    save_results(df, args.output or f"{stem}_true.csv")
    save_abaqus_inp(df, f"{stem}_abaqus_plastic.inp")
    plot_results(df, show=not args.no_plot, save_path=f"{stem}_plot.png")


if __name__ == '__main__':
    main()
