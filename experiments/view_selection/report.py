"""Summarize an existing local view-selection run in English and Korean."""

import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text())


def report(root, language="en"):
    def tr(en, ko):
        return ko if language == "ko" else en

    baseline = read_json(root / "baseline_manifest.json")
    checks = read_csv(root / "pooling_equivalence.csv")
    pooled = max(float(r["pooled_max_abs"]) for r in checks if r["mode"] != "one")
    single = max(float(r["pooled_max_abs"]) for r in checks if r["mode"] == "one")
    path = max(float(r["path_max_abs"]) for r in checks)
    threads = baseline["torch_threads"]
    shape = " × ".join(map(str, baseline["per_view_shape"]))
    lines = [
        tr("# Fixed view selection", "# 고정 뷰 선택"), "",
        tr(f"Frozen LoRD-S + DrivoR on CPU FP32 with {threads} threads.",
           f"LoRD-S + DrivoR를 CPU FP32 {threads}스레드에서 가중치를 고정해 실행했습니다."),
        tr(f"Before pooling, the token shape was {shape}.", f"풀링 전 토큰 크기는 {shape}입니다."), "",
        tr("| Cache check | Maximum absolute difference |", "| 캐시 검증 | 최대 절대 차이 |"),
        "| --- | ---: |",
        f"| {tr('Several views', '여러 뷰')} | {pooled:.3g} |",
        f"| {tr('Single view', '한 뷰')} | {single:.3g} |",
        f"| {tr('Trajectory component', '궤적 성분')} | {path:.3g} |",
    ]
    if (root / "oracle_decision.md").is_file():
        lines += ["", tr("[Per-frame budgets](oracle_decision.md)", "[프레임별 예산](oracle_decision.md)")]
    if (root / "gate_b.json").is_file():
        evaluation = read_json(root / "gate_b.json")
        primary = evaluation["primary"]
        low, high = primary["delta_fde_ci_lo_m"], primary["delta_fde_ci_hi_m"]
        lines += [
            "", tr("## Held-out scenes", "## 평가용 장면"), "",
            tr("The 95% scene bootstrap interval for the fixed Token-L2 list's mean ΔFDE was",
               "고정 Token-L2 목록의 평균 ΔFDE에 대한 장면 단위 95% 재표집 구간은")
            + f" [{low:+.3f}, {high:+.3f}] m" + tr(".", "입니다."), "",
            tr("| Method | Views | Relative L2 | Coverage | ADE (m) | FDE (m) | ΔFDE (m) |",
               "| 방법 | 뷰 수 | 상대 L2 | 보존율 | ADE (m) | FDE (m) | ΔFDE (m) |"),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in read_csv(root / "holdout_summary.csv"):
            if row["rig_id"] != "all":
                continue
            if row["method"] != "Full" and float(row["budget_ratio"]) != evaluation["primary_budget"]:
                continue
            lines.append(f"| {row['method']} | {row['views_used']}/{row['views_total']} | "
                         f"{float(row['relative_l2']):.4f} | {float(row['coverage']):.1%} | "
                         f"{float(row['ade_m']):.3f} | {float(row['fde_m']):.3f} | "
                         f"{float(row['delta_fde_m']):+.3f} |")
        worst = root / "worst_cases" / f"budget_{round(evaluation['primary_budget'] * 100)}.json"
        if worst.is_file():
            value = read_json(worst)[0]["delta_fde_m"]
            lines += ["", tr(f"The largest FDE increase was {value:+.3f} m.",
                            f"가장 큰 FDE 증가량은 {value:+.3f} m입니다.")]
    if (root / "gate_c.json").is_file():
        timing = read_json(root / "gate_c.json")
        full, fixed = (timing["timings"][m] for m in ("Full", "Token-L2 Compiler"))
        delta = timing["same_frame_benchmark_accuracy"]["delta_fde_m"]
        lines += [
            "", tr("## Direct CPU benchmark", "## CPU 직접 추론"), "",
            tr("Median latency on the same timed frames", "같은 측정 프레임의 지연시간 중앙값")
            + f"  {full['total_ms']/1000:.3f} s → {fixed['total_ms']/1000:.3f} s", "",
            tr(f"Mean ΔFDE on those frames was {delta:+.3f} m.",
               f"시간을 측정한 프레임의 평균 ΔFDE는 {delta:+.3f} m입니다."),
        ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    directory = parser.parse_args().output
    for lang, filename in (("en", "report.md"), ("ko", "report.ko.md")):
        (directory / filename).write_text(report(directory, lang), encoding="utf-8")
