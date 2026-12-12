"""Make the two figures for the offline omission study."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


INK = "#132F45"
SLATE = "#536C7C"
TEAL = "#00756F"
RUST = "#B13B19"
PALE = "#DBEDEB"
GRID = "#DCE5E9"


def configure(language):
    families = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ("Noto Sans CJK KR", "Malgun Gothic", "Apple SD Gothic Neo",
             "Noto Sans CJK JP", "NanumGothic")
    family = next((font for font in fonts if font in families), None)
    if language == "en":
        family = "DejaVu Sans"
    if family is None:
        raise RuntimeError("The Korean report figures need a Korean font. See reproduction notes.")
    plt.rcParams.update({"font.family": family, "font.size": 12, "text.color": INK,
                         "axes.labelcolor": SLATE, "xtick.color": SLATE, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0})


def risk_order(run, report, tr):
    data = pd.read_csv(run / "primary.csv").query('split == "dev"').sort_values("rank")
    gate = json.loads((report / "decision.json").read_text())["splits"]["dev"]
    n = gate["fallbacks"]
    cap = gate["max_fallbacks"]
    assert data["rank"].tolist() == list(range(1, len(data) + 1))
    assert (data.fallback == (data["rank"] <= n)).all()
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    fig.subplots_adjust(left=.084, right=.983, bottom=.21, top=.87)
    ax.axvspan(.5, n + .5, color=PALE)
    ax.axvspan(n + .5, cap + .5, color="#F0F3F6")
    ax.grid(axis="y", color=GRID, lw=.75)
    ax.axhline(0, color=SLATE, lw=.9)
    ax.axhline(1, color=RUST, lw=1, ls=(0, (4, 3)))
    ax.axvline(cap + .5, color=SLATE, lw=.9, ls=(0, (3, 3)))
    ax.text(.6, 4.32, tr(f"{n} fallbacks", f"실제 전환 {n}건"), color=TEAL, fontsize=11, weight="bold")
    ax.text(n + 1, 4.32, tr(f"Limit of {cap}", f"예산 상한 {cap}건"), color=SLATE, fontsize=11, weight="bold")
    ax.text(len(data), 1.19, tr("Severe increase  +1 m", "큰 악화 기준  +1 m"), color=RUST, ha="right", fontsize=10)
    normal = data.loc[~data.severe_degradation]
    ax.scatter(normal["rank"], normal.delta_fde, color=SLATE, s=26, edgecolor="white", lw=.6)
    for r in data.loc[data.severe_degradation].itertuples():
        color = TEAL if r.fallback else RUST
        ax.scatter(r.rank, r.delta_fde, marker="o" if r.fallback else "D",
                   color=color, s=90, edgecolor="white", zorder=4)
        ax.annotate(tr(f"#{r.rank}   +{r.delta_fde:.3f} m", f"{r.rank}위   +{r.delta_fde:.3f} m"), (r.rank, r.delta_fde),
                    xytext=(7, 11 if r.rank == 4 else 0), textcoords="offset points",
                    weight="bold", color=color, fontsize=11, va="center")
    ax.set(xlim=(.5, len(data) + .5), ylim=(-4.2, 4.05), yticks=[-4, -2, 0, 1, 2, 4],
           xticks=[1, n, cap, 30, 40, 50, 60], ylabel=tr("30-view ΔFDE (m)", "30뷰의 ΔFDE (m)"),
           xlabel=tr("Order of fallback to 47 views, highest risk first", "참조 시험이 매긴 위험 순위  ·  왼쪽일수록 47뷰 전환을 우선함"))
    ax.xaxis.labelpad = 10
    ax.yaxis.labelpad = 8
    return fig


def transfer(report, tr):
    rankings = pd.read_csv(report / "rankings.csv")
    endpoint = rankings.query('event == "large_endpoint_disagreement"')
    table = endpoint.pivot(index=["order_id", "k"], columns=["split", "signal"], values="auroc")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    fig.subplots_adjust(left=.142, right=.982, top=.815, bottom=.105, wspace=.13)
    y = np.arange(len(table))
    for index, (ax, split, title) in enumerate(zip(axes, ["dev", "holdout"],
                                                  [tr("Six development scenes", "개발 6장면"), tr("Four earlier holdout scenes", "기존 진단 4장면")])):
        probe = table[split].risk
        best = table[split].drop(columns="risk").max(axis=1)
        ax.axhspan(-.5, .5, color=PALE, zorder=-1)
        ax.axvline(.5, color=SLATE, lw=.8, ls="--")
        ax.grid(axis="x", color=GRID, lw=.7)
        ax.hlines(y, probe, best, color="#ADBEC6", lw=2)
        ax.scatter(best, y, s=44, marker="s", facecolor="white", edgecolor=SLATE,
                   lw=1.4, zorder=3, label=tr("Best comparator", "가장 높은 비교군"))
        ax.scatter(probe, y, s=52, color=TEAL, edgecolor="white", lw=.6, zorder=4,
                   label=tr("Reference", "참조 시험"))
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=11)
        ax.set(xlim=(.43, 1.02), ylim=(len(table) - .4, -.6),
               xticks=np.arange(.5, 1.01, .1), yticks=y)
        if index == 0:
            ax.set_yticklabels([tr(f"{order}   {k} views", f"{order}   {k}뷰") for order, k in table.index], fontsize=10.5)
        ax.tick_params(pad=6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper right", frameon=False, ncol=2,
               bbox_to_anchor=(.992, 1.01), fontsize=11)
    fig.text(.018, .947, tr("Endpoint disagreement above 1 m  ·  AUROC", "끝점 1 m 초과 불일치 판별력  ·  AUROC"), weight="bold", fontsize=13)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--language", choices=("en", "ko"), default="en")
    args = parser.parse_args()
    configure(args.language)

    def tr(en, ko):
        return ko if args.language == "ko" else en

    suffix = ".ko" if args.language == "ko" else ""
    for name, figure in [("risk-order", risk_order(args.run, args.report, tr)),
                         ("transfer", transfer(args.report, tr))]:
        figure.savefig(args.report / f"{name}{suffix}.png", bbox_inches="tight", dpi=165, metadata={"Software": "Matplotlib"})
        plt.close(figure)
