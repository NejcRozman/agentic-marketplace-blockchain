#!/usr/bin/env python3
"""Growth of the transaction costs: gas for creating an auction and for one bid by
number of eligible providers (a), and gas for revealing a bid by number of ratings
of the provider (b). Reads analysis/gas_scaling/*.json, measured by
experiments/measure_gas_scaling.py.

    python -m analysis.fig_gas_scaling
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import style

DATA = Path(__file__).resolve().parent / "gas_scaling"
INK, VIOLET = style.INK_2, "#4a3aa7"


def load(name):
    return {int(k): v for k, v in json.loads((DATA / f"{name}.json").read_text()).items()}


def line(ax, xs, ys, color, marker, label, xy):
    ax.plot(xs, [y / 1e6 for y in ys], c=color, lw=style.LINE_LW, marker=marker, ms=style.MS)
    ax.text(*xy, label, color=color, fontsize=style.HINT_FS + .5, ha="right", va="center")


def main():
    style.apply(column=True)
    prov, one, many = load("providers"), load("one"), load("many")
    fig, (a, b) = plt.subplots(1, 2, figsize=(style.COL_WIDTH, 1.55), gridspec_kw={"wspace": 0.32})

    n = sorted(prov)
    create = [prov[k]["create"] for k in n]
    bid = [prov[k]["commit"][0] + prov[k]["reveal"][0] for k in n]
    line(a, n, create, VIOLET, "o", "create auction", (37, 2.75))
    line(a, n, bid, INK, "s", "commit + reveal, per bid", (64, 0.16))
    a.set_xlabel("Eligible providers")
    a.set_ylabel("Gas (millions)")

    r = sorted(one)
    line(b, r, [many[k] for k in r], VIOLET, "o", "each from a\ndifferent client", (560, 7.6))
    line(b, r, [one[k] for k in r], INK, "s", "all from\none client", (1000, 1.7))
    b.set_xlabel("Ratings of the provider")

    for ax, letter in ((a, "a)"), (b, "b)")):
        ax.set_ylim(0)
        ax.set_xlim(0)
        ax.set_title(letter, loc="left", fontsize=style.LETTER_FS, color=style.INK)

    print("eligible providers: create auction, commit + reveal of one bid (gas)")
    for k, c, g in zip(n, create, bid):
        print(f"  {k:>4}  {c:>9,}  {g:>9,}")
    print("ratings: reveal, all from one client / each from a different client (gas)")
    for k in r:
        print(f"  {k:>4}  {one[k]:>9,}  {many[k]:>9,}")
    style.save(fig, "gas_scaling")


if __name__ == "__main__":
    main()
