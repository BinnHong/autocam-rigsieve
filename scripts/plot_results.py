"""Plot aggregate measurements. No model, checkpoint or scene data required."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#182e42"
SLATE = "#576d80"
TEAL = "#087a70"
RUST = "#a94620"
GRID = "#dfe5e9"
BUDGET = 36
FULL_VIEWS = 47


def configure_type(language):
    installed = {font.name for font in font_manager.fontManager.ttflist}
    families = ("Noto Sans CJK KR", "Malgun Gothic", "Apple SD Gothic Neo",
                "Noto Sans CJK JP", "NanumGothic")
    family = next((name for name in families if name in installed), None)
    if language == "ko" and not family:
        raise SystemExit("Korean plots require a Hangul font, e.g. Noto Sans CJK KR.")
    plt.rcParams.update({
        "font.family": family if language == "ko" else "DejaVu Sans",
        "font.size": 12,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": INK,
        "text.color": INK,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
    })


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    indexed = {row["id"]: row for row in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate id in the aggregate results")
    return indexed


def number(row):
    return float(row["value"])


def signed(row):
    value = row["value"]
    return value.replace("-", "−") if value.startswith("-") else "+" + value


def panel(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=35)
    ax.text(0, 1.051, subtitle, transform=ax.transAxes, fontsize=10.8,
            color=SLATE, va="bottom")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.xaxis.labelpad = 10


def mark(ax, row, y, color, marker="o", offset=8):
    x = number(row)
    ax.scatter(x, y, s=97, marker=marker, facecolor=color, edgecolor="white",
               linewidth=1.1, zorder=4)
    ax.annotate(signed(row), (x, y), xytext=(offset, 0), textcoords="offset points",
                ha="left" if offset > 0 else "right", va="center",
                color=color, weight="bold", fontsize=12.5, zorder=5)


def pipeline(_, tr):
    """Direct CPU inference and the cached branch used only for diagnosis."""
    fig, ax = plt.subplots(figsize=(14, 3.85))
    ax.set(xlim=(0, 12), ylim=(0, 3.7))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def block(x, y, title, detail, *, cached=False, highlight=False):
        fill = "#f5f7fa" if cached else "#e4f5f0" if highlight else "#eef3f7"
        edge = SLATE if cached else TEAL if highlight else "#c7d6e0"
        ax.add_patch(FancyBboxPatch((x-.834, y-.44), 1.668, .88,
                                     boxstyle="round,pad=0.016,rounding_size=.085",
                                     linewidth=1.15, linestyle="--" if cached else "-",
                                     facecolor=fill, edgecolor=edge))
        ax.text(x, y+.145, title, ha="center", va="center", size=13.5,
                weight="bold", color=TEAL if highlight else INK)
        ax.text(x, y-.155, detail, ha="center", va="center", size=10.7, color=SLATE)

    def arrow(start, end, cached=False):
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "-|>", "color": SLATE if cached else TEAL, "shrinkA": 0,
            "shrinkB": 0, "lw": 1.5, "linestyle": "--" if cached else "-",
        })

    ax.text(.15, 3.36, tr("CPU 실측 구간", "Timed CPU inference"), weight="bold", size=16)
    ax.text(11.85, 3.36, tr("두 조건 모두 같은 카메라 4대 사용", "Same four camera inputs in both runs"),
            ha="right", size=12, color=SLATE)
    stages = [
        (tr("카메라 4대", "4 cameras"), tr("읽기 및 디코딩", "Read and decode")),
        (tr("47뷰 또는 36뷰", "47 or 36 views"), tr("선택 및 투영", "Select and render")),
        ("LoRD-S", tr("뷰당 256 × 384", "256 × 384 per view")),
        (tr("최대 풀링", "Max pooling"), tr("뷰 간 원소별 최댓값", "Across views")),
        ("DrivoR", tr("후보 64개 채점", "Score 64 paths")),
        (tr("선택 경로", "Selected path"), tr("4초간 8개 지점", "8 points over 4 s")),
    ]
    for i, (title, detail) in enumerate(stages):
        x = 1 + 2*i
        block(x, 2.5, title, detail, highlight=i == 1)
        if i:
            arrow((x-1.12, 2.5), (x-.875, 2.5))
    block(5, .7, tr("토큰 캐시", "Token cache"), tr("47뷰 전체 저장", "Store all 47 views"), cached=True)
    block(7, .7, tr("부분집합", "Subset"), tr("제거 또는 복원", "Drop or restore"), cached=True)
    arrow((5, 1.99), (5, 1.2), True)
    arrow((5.89, .7), (6.12, .7), True)
    arrow((7, 1.2), (7, 1.99), True)
    ax.text(.15, .84, tr("캐시 재실행", "Offline replay"), size=15, weight="bold")
    ax.text(.15, .44, tr("시간 측정에서 제외", "Excluded from the timer"), color=SLATE)
    ax.text(8.14, .84, tr("직접 추론과 대조", "Check against direct inference"), size=13.5, weight="bold")
    ax.text(8.14, .44, tr("풀링 결과 · 선택된 후보 · 경로", "Pooled tokens, selected index and path"),
            size=11.3, color=SLATE)
    return fig


def compression(views, tr):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 3.85),
                                      gridspec_kw={"width_ratios": (1, 1.1)})
    fig.subplots_adjust(left=.082, right=.97, bottom=.24, top=.73, wspace=.64)
    paired = views["timing"]["paired"]
    sensitivity = views["delta_fde"]
    n = paired["frames"]
    if n != sensitivity["frames"]:
        raise ValueError("Use the same evaluation frames for both panels")
    reduction = paired["reduction_pct"]
    panel(left, tr("CPU 지연시간", "CPU latency"),
          tr(f"동일 {n}프레임 재측정 · 중앙값 {reduction:.1f}% 감소",
             f"Remeasured on {n} frames · {reduction:.1f}% lower median"))
    longest = max(method["median_s"] for method in paired["methods"].values())
    for y, key, color in ((1, "Full", SLATE), (0, "Token-L2 Compiler", TEAL)):
        seconds = paired["methods"][key]["median_s"]
        left.barh(y, seconds, height=.36, color=color, zorder=3)
        left.annotate(f"{seconds:.3f}", (seconds, y), xytext=(6, 0),
                      textcoords="offset points", va="center", weight="bold", color=color)
    left.set(yticks=(1, 0), yticklabels=(tr("47뷰", "47 views"), tr("36뷰", "36 views")),
             xlim=(0, 1.24*longest), ylim=(-.65, 1.65),
             xlabel=tr("직접 추론 시간 (초)", "Direct inference time (s)"))
    left.xaxis.set_major_locator(MaxNLocator(nbins=6))
    panel(right, tr("프레임 구성에 따른 평균 오차 변화", "How one frame affects mean error"),
          tr("4초 끝점 오차 · 고정 36뷰에서 47뷰를 뺀 값", "4 s endpoint error · fixed 36 views minus all 47"))
    right.axvline(0, color=SLATE, linewidth=1.2)
    labels = [tr(f"전체 {n}개", f"All {n} frames"),
              tr("최대 개선 제외", "Omit largest gain"),
              tr("최대 악화 제외", "Omit largest loss")]
    keys = ["mean_m", "without_largest_gain_m", "without_largest_loss_m"]
    for y, key in zip((2, 1, 0), keys):
        change = sensitivity[key]
        color = TEAL if change < 0 else RUST
        right.plot([0, change], [y, y], color=color, lw=2, alpha=.7)
        mark(right, {"value": f"{change:.3f}"}, y, color, offset=-8 if change < 0 else 8)
    right.set(yticks=(2, 1, 0), yticklabels=labels, xlim=(-.32, .16),
              ylim=(-.65, 2.65), xlabel=tr("평균 ΔFDE (m) · 양수면 악화", "Mean ΔFDE (m) · positive = worse"))
    right.set_xticks([-.3, -.2, -.1, 0, .1])
    return fig


def restoration(data, tr):
    fig, ax = plt.subplots(figsize=(11, 4.1))
    fig.subplots_adjust(left=.316, right=.965, top=.74, bottom=.195)
    panel(ax, tr("최대 악화 프레임의 경로 회복", "Restoration on the worst holdout frame"),
          tr("각 개입군의 사후 최선과 동일 교환군의 최악", "Best additions and both swap extremes, chosen in hindsight"))
    keys = ("restore_one", "restore_pair", "swap_best", "swap_worst")
    labels = (tr("단일 추가 · 최선", "Add one · best"),
              tr("쌍 추가 · 최선", "Add two · best"),
              tr("36뷰 교환 · 최선", "36-view swap · best"),
              tr("36뷰 교환 · 최악", "36-view swap · worst"))
    ax.axvline(0, color=SLATE, linewidth=1.2)
    for y, key in zip((3, 2, 1, 0), keys):
        row = data[key]
        color = TEAL if number(row) > 0 else RUST
        ax.plot([0, number(row)], [y, y], lw=2.6, color=color, alpha=.7)
        mark(ax, row, y, color, marker="v" if key == "swap_worst" else "o",
             offset=-9 if key == "swap_worst" else 9)
    ax.set_yticks((3, 2, 1, 0),
                  [f"{name}  (n={data[key]['n']})" for key, name in zip(keys, labels)])
    ax.set(xlim=(-5.2, 6.25), ylim=(-.60, 3.60),
           xlabel=tr("36뷰 대비 FDE 회복량 (m) · 양수면 개선", "FDE recovery from fixed 36 views (m) · positive = better"))
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    return fig


def exit_budget(data, tr):
    fig, ax = plt.subplots(figsize=(11.0, 4.7))
    fig.subplots_adjust(left=.255, right=.955, top=.74, bottom=.17)
    panel(ax, tr("개발 장면의 처리 뷰 수와 큰 오차 발생 빈도", "Exit budgets on the development scenes"),
          tr("고정 목록 우선 · 점 옆 숫자는 평균 뷰 수와 ΔFDE > 1 m인 프레임 수",
             "Fixed list first · mean views and frames with ΔFDE > 1 m"))
    ax.axvline(BUDGET, color=SLATE, ls=(0, (4, 3)), lw=1.25)
    ax.text(BUDGET + .6, 4.55, tr("목표 36뷰", "36-view target"),
            color=SLATE, fontsize=10.3, va="center")
    keys = ("oracle", "probe", "endpoint", "joint", "consecutive")
    labels = (tr("사후 최적 종료", "Hindsight oracle"),
              tr("다른 장면 참조", "Cross-scene reference"),
              tr("끝점 안정", "Stable endpoint"),
              tr("끝점과 토큰 안정", "Endpoint and tokens"),
              tr("두 번 연속 안정", "Two stable steps"))
    for y, key in zip((4, 3, 2, 1, 0), keys):
        view, severe = data["views_" + key], data["severe_" + key]
        if view["n"] != severe["n"]:
            raise ValueError(f"Different sample sizes for {key}")
        oracle = key == "oracle"
        color = RUST if number(severe) > 0 else TEAL if not oracle else SLATE
        ax.scatter(number(view), y, s=102, marker="D" if oracle else "o",
                   edgecolor=color, facecolor="white" if oracle else color,
                   linewidth=1.8, clip_on=False, zorder=4)
        label = f"{view['value']}  ·  {severe['value']}/{severe['n']}"
        ax.annotate(label, (number(view), y), xytext=(-11, 0), textcoords="offset points",
                    ha="right", va="center", color=color, weight="bold", fontsize=12.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set(yticks=(4, 3, 2, 1, 0), yticklabels=labels, xlim=(0, FULL_VIEWS),
           ylim=(-.51, 4.86), xlabel=tr("평균 처리 뷰 수 (개)", "Mean number of processed views"))
    ax.set_xticks([0, 12, 24, BUDGET, FULL_VIEWS])
    return fig


def render(data, views, output, language):
    configure_type(language)

    def tr(korean, english):
        return korean if language == "ko" else english

    suffix = ".ko" if language == "ko" else ""
    for name, draw, inputs in (("pipeline", pipeline, None), ("latency", compression, views),
                               ("restoration", restoration, data), ("early-exit", exit_budget, data)):
        fig = draw(inputs, tr)
        target = output / f"{name}{suffix}.png"
        fig.savefig(target, dpi=160, bbox_inches="tight", pad_inches=.18,
                    metadata={"Software": "Matplotlib"})
        plt.close(fig)
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE.parent / "results/metrics.csv")
    parser.add_argument("--views", type=Path, default=HERE.parent / "results/view_selection.json")
    parser.add_argument("--output", type=Path, default=HERE.parent / "runs/figures")
    parser.add_argument("--language", choices=("en", "ko", "both"), default="en")
    args = parser.parse_args()
    data = read_rows(args.input)
    views = json.loads(args.views.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    for language in (("en", "ko") if args.language == "both" else (args.language,)):
        render(data, views, args.output, language)


if __name__ == "__main__":
    main()
