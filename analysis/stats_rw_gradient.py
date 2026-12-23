#!/usr/bin/env python3
"""RQ2 — how LLM-Estimate's advantage depends on the reputation weight w.

Linear mixed model on the per-seed paired differences Δ = N(LLM-Estimate) − N(opponent)
of the reputation-weight sweep (gpt-oss-20b, 1 vs 1, decline rule on):

    Δ_{s,c} = β0 + β1·w_c + β2·[opponent = Regression] + u_s + ε_{s,c}

with a random intercept u_s per seed (the same 40 seeds recur in every condition).
w is on the 0–1 scale, and β1 is the mean change of the advantage with w. The decline
steepens with w, so the crossing point — the w at which the expected advantage is
zero — is taken from the same model with a curvature term,

    Δ_{s,c} = γ0 + γ1·w_c + γ3·w_c² + γ2·[opponent = Regression] + u_s + ε_{s,c},

as the smallest root in [0, 1] of γ0 + γ1·w + γ3·w² (plus γ2 against Regression),
with 95% percentile intervals from a bootstrap that resamples seeds (all conditions
of a seed move together, preserving the pairing). The crossing of the linear model,
−β0/β1, is printed for comparison.

    python -m analysis.stats_rw_gradient [--boot 2000]
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis.data import final_net, ok_runs

XD = "X_decomposed"
# (w, opponent, cell, opponent group)
CELLS = [
    (0.00, "Adaptive",   "B_gptoss20b_rw0_xd_vs_h",          "B_none"),
    (0.20, "Adaptive",   "A_gptoss20b_xd_vs_h",              "B_none"),
    (0.35, "Adaptive",   "B_gptoss20b_rw35_xd_vs_h",         "B_none"),
    (0.50, "Adaptive",   "B_gptoss20b_rw50_xd_vs_h",         "B_none"),
    (0.65, "Adaptive",   "B_gptoss20b_rw65_xd_vs_h",         "B_none"),
    (0.80, "Adaptive",   "B_gptoss20b_rw80_xd_vs_h",         "B_none"),
    (0.00, "Regression", "B_gptoss20b_rw0_xd_vs_rguarded",   "B_r_guarded"),
    (0.20, "Regression", "A_gptoss20b_xd_vs_rguarded",       "B_r_guarded"),
    (0.35, "Regression", "B_gptoss20b_rw35_xd_vs_rguarded",  "B_r_guarded"),
    (0.50, "Regression", "B_gptoss20b_rw50_xd_vs_rguarded",  "B_r_guarded"),
    (0.65, "Regression", "B_gptoss20b_rw65_xd_vs_rguarded",  "B_r_guarded"),
    # The decline-rule condition at w = 0.8, configured exactly as the sweep.
    (0.80, "Regression", "C_o2c_on_rw80",                    "B_r_guarded"),
]


def frame() -> pd.DataFrame:
    rows = []
    for w, opp, cell, group in CELLS:
        seeds = [int(r["seed"]) for r in ok_runs(cell)]
        diffs = [a - b for a, b in zip(final_net(cell, XD), final_net(cell, group))]
        rows += [{"w": w, "regression": int(opp == "Regression"), "seed": s, "diff": d}
                 for s, d in zip(seeds, diffs)]
    return pd.DataFrame(rows)


def fit(df: pd.DataFrame, curved: bool = False):
    formula = "diff ~ w + I(w ** 2) + regression" if curved else "diff ~ w + regression"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.mixedlm(formula, df, groups=df["seed"]).fit(reml=True)


def linear_crossings(params) -> tuple:
    b0, b1, b2 = params["Intercept"], params["w"], params["regression"]
    return -b0 / b1, -(b0 + b2) / b1


def _root(c0: float, c1: float, c2: float) -> float:
    """Smallest root in [0, 1] of c0 + c1·w + c2·w², or NaN if there is none."""
    roots = [r.real for r in np.roots([c2, c1, c0]) if abs(r.imag) < 1e-9 and 0 <= r.real <= 1]
    return min(roots) if roots else float("nan")


def crossings(params) -> tuple:
    """w* against Adaptive and against Regression, from the curved model."""
    g0, g1, g3, g2 = (params["Intercept"], params["w"], params["I(w ** 2)"],
                      params["regression"])
    return _root(g0, g1, g3), _root(g0 + g2, g1, g3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261019)
    args = ap.parse_args()

    df = frame()
    res = fit(df)
    ci = res.conf_int()
    print(f"{len(df)} paired differences, {df['seed'].nunique()} seeds, {len(CELLS)} conditions\n")
    for name, label in (("Intercept", "β0 (w = 0, vs Adaptive)"), ("w", "β1 per unit w"),
                        ("regression", "β2 (opponent = Regression)")):
        print(f"  {label:<28} {res.params[name]:+.4f} [{ci.loc[name, 0]:+.4f}, {ci.loc[name, 1]:+.4f}]"
              f"  p = {res.pvalues[name]:.2g}")
    print(f"  {'β1 per 0.01 of w':<28} {res.params['w'] / 100:+.5f}")
    print(f"  variance: seed {float(res.cov_re.iloc[0, 0]):.4f}, residual {res.scale:.4f}")
    la, lr = linear_crossings(res.params)
    print(f"  linear crossing w*: vs Adaptive {la:.3f}, vs Regression {lr:.3f}")

    cur = fit(df, curved=True)
    cci = cur.conf_int()
    print("\nwith curvature term:")
    for name, label in (("Intercept", "γ0"), ("w", "γ1"), ("I(w ** 2)", "γ3 (curvature)"),
                        ("regression", "γ2 (opponent = Regression)")):
        print(f"  {label:<28} {cur.params[name]:+.4f} [{cci.loc[name, 0]:+.4f}, {cci.loc[name, 1]:+.4f}]"
              f"  p = {cur.pvalues[name]:.2g}")

    wa, wr = crossings(cur.params)
    rng = np.random.default_rng(args.seed)
    seeds = df["seed"].unique()
    by_seed = {s: g for s, g in df.groupby("seed")}
    boot = []
    for _ in range(args.boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        # Relabel resampled seeds so duplicates are separate groups.
        bdf = pd.concat([by_seed[s].assign(seed=i) for i, s in enumerate(pick)], ignore_index=True)
        boot.append(crossings(fit(bdf, curved=True).params))
    boot = np.array(boot)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    print(f"\n  crossing w* vs Adaptive    {wa:.3f} [{lo[0]:.3f}, {hi[0]:.3f}]")
    print(f"  crossing w* vs Regression  {wr:.3f} [{lo[1]:.3f}, {hi[1]:.3f}]")
    print(f"  ({args.boot} seed-bootstrap replicates)")


if __name__ == "__main__":
    main()
