#!/usr/bin/env python3
"""RQ2 — where the reputation gap between LLM-Estimate and Adaptive comes from (table).

A provider's reputation is the mean rating of the jobs it won. Each
rating r of request q splits into

    r = r̄_q + (r − r̄_q),

where r̄_q is the mean rating of request q over its three recordings in the
dataset. Averaged over the jobs a provider won, the first term depends only on
which requests it won (job mix) and the second on which recording was replayed
(execution). Execution is replayed identically for all strategies, so the second
term can differ between providers only through the recordings drawn.

Per seed, for LLM-Estimate and Adaptive (gpt-oss-20b, 1 vs 1, decline rule on):
reputation ρ = mean rating of jobs won / 100, its two components, and the gap
LLM-Estimate − Adaptive. Seeds in which a provider won no job (reputation still
the default) are excluded and counted. Also printed: the paired difference in
final net balance.

Checks: every replayed rating equals the dataset rating of its recording, and the
reconstructed ρ equals the reputation read from the registry at the end of the run.

    python -m analysis.table_rq2_reputation_decomposition
"""
import statistics as st

from analysis.data import mean_ci, ok_runs, paired_difference, provider_groups, run_metrics
from analysis.dataset import by_requirement
from analysis.stats_rw_gradient import CELLS, XD


def request_means() -> dict:
    return {q: st.mean(r["evaluator_rating"] for r in g) for q, g in by_requirement().items()}


def recording_ratings() -> dict:
    return {(r["requirement_id"], r["repeat_idx"]): r["evaluator_rating"]
            for g in by_requirement().values() for r in g}


def decompose(cell: str, group: str, opponent: str):
    """Per seed: (ρ, job mix, execution) of LLM-Estimate and of the opponent."""
    means, recs = request_means(), recording_ratings()
    out, skipped = [], 0
    for row in ok_runs(cell):
        groups = provider_groups(row)
        m = run_metrics(row)
        reps = (m.get("reputation_evolution") or [{}])[-1].get("reputations", {})
        per_arm = []
        for name in (group, opponent):
            ids = set(groups[name])
            won = [a for a in m["auctions"] if a.get("winner_id") in ids
                   and a.get("quality_rating") is not None]
            if not won:
                per_arm = None
                break
            for a in won:
                key = (a["sampled_requirement_id"], a["sampled_repeat_idx"])
                if abs(float(a["quality_rating"]) - recs[key]) > 1e-6:
                    raise ValueError(f"{row['run_dir']}: replayed rating differs from recording {key}")
            mix = st.mean(means[a["sampled_requirement_id"]] for a in won) / 100
            exe = st.mean(float(a["quality_rating"]) - means[a["sampled_requirement_id"]]
                          for a in won) / 100
            rho = mix + exe
            onchain = st.mean(float(reps[str(i)]["score"]) for i in ids) / 100
            if abs(onchain - rho) > 5e-4:
                raise ValueError(f"{row['run_dir']}: ρ {rho:.4f} ≠ registry {onchain:.4f}")
            per_arm.append((rho, mix, exe))
        if per_arm is None:
            skipped += 1
            continue
        out.append(per_arm)
    return out, skipped


def main():
    rows = []
    for w, opp, cell, group in CELLS:
        if opp != "Adaptive":
            continue
        seeds, skipped = decompose(cell, XD, group)
        gap = mean_ci([x[0] - b[0] for x, b in seeds])
        mix = mean_ci([x[1] - b[1] for x, b in seeds])
        exe = mean_ci([x[2] - b[2] for x, b in seeds])
        net = paired_difference(cell, XD, group)
        rows.append((w, st.mean(x[0] for x, _ in seeds), st.mean(b[0] for _, b in seeds),
                     gap, mix, exe, net, len(seeds), skipped))

    print("LLM-Estimate vs Adaptive: reputation ρ (0–1), gap and its components, mean [95% CI]")
    for w, rx, rb, gap, mix, exe, net, n, sk in rows:
        print(f"  w = {w:.2f}  ρ {rx:.3f} vs {rb:.3f}  gap {gap.mean:+.4f} [{gap.lo:+.4f}, {gap.hi:+.4f}]"
              f"  job mix {mix.mean:+.4f} [{mix.lo:+.4f}, {mix.hi:+.4f}]"
              f"  execution {exe.mean:+.4f} [{exe.lo:+.4f}, {exe.hi:+.4f}]"
              f"  share mix {mix.mean / gap.mean:.0%}  Δnet {net.mean:+.3f}  n={n} (skipped {sk})")

    print("\nLaTeX:\n")
    print("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule")
    print(" & \\multicolumn{2}{c}{Reputation $\\rho$} & & \\multicolumn{2}{c}{Gap due to} & \\\\")
    print("\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}")
    print("$w$ & LLM-Est. & Adaptive & Gap & job mix & execution & $\\Delta$ \\\\\n\\midrule")
    signed = lambda x: "0.000" if round(x, 3) == 0 else f"{x:+.3f}"
    for w, rx, rb, gap, mix, exe, net, n, sk in rows:
        print(f"{w:g} & {rx:.3f} & {rb:.3f} & ${signed(gap.mean)}$ & ${signed(mix.mean)}$ & "
              f"${signed(exe.mean)}$ & ${signed(net.mean)}$ \\\\")
    print("\\bottomrule\n\\end{tabular}")


if __name__ == "__main__":
    main()
