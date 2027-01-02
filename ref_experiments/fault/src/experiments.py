"""Reproducible evaluation of inference, robustness, and optimization."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import time
from pathlib import Path

from .diagnosis import (FAULTS, LIKELIHOODS, PRIORS, RULES, SENSORS, STATES, Rule,
                        bayes_predict, ds_masses, ds_predict, forward_chain,
                        hybrid_predict, rule_predict)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NOISE_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def sample_case(rng: random.Random) -> tuple[str, dict[str, str]]:
    fault = rng.choices(FAULTS, weights=[PRIORS[c] for c in FAULTS], k=1)[0]
    observation = {sensor: rng.choices(STATES, weights=LIKELIHOODS[fault][sensor], k=1)[0]
                   for sensor in SENSORS}
    return fault, observation


def corrupt(observation: dict[str, str], probability: float, rng: random.Random) -> dict[str, str]:
    return {sensor: (rng.choice([state for state in STATES if state != state0])
                     if rng.random() < probability else state0)
            for sensor, state0 in observation.items()}


def make_dataset(seed: int, samples: int) -> list[tuple[str, dict[str, str]]]:
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = random.Random(seed)
    return [sample_case(rng) for _ in range(samples)]


def evaluate(rows, predictor, noise: float, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    confusion = {actual: {predicted: 0 for predicted in FAULTS} for actual in FAULTS}
    rejected = {actual: 0 for actual in FAULTS}
    covered = 0
    correct = 0
    for actual, observation in rows:
        predicted = predictor(corrupt(observation, noise, rng))
        if predicted == "unknown":
            rejected[actual] += 1
            continue
        covered += 1
        confusion[actual][predicted] += 1
        correct += predicted == actual
    accuracy = correct / len(rows)
    selective_accuracy = correct / covered if covered else 0.0
    per_class = []
    for fault in FAULTS:
        tp = confusion[fault][fault]
        fp = sum(confusion[other][fault] for other in FAULTS if other != fault)
        fn = sum(confusion[fault].values()) - tp + rejected[fault]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        per_class.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return {"accuracy": accuracy, "coverage": covered / len(rows),
            "selective_accuracy": selective_accuracy, "macro_f1": statistics.mean(per_class)}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty result: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def svg_lines(path: Path, title: str, series: dict[str, list[tuple[float, float]]], y_max: float) -> None:
    width, height, left, top, plot_w, plot_h = 800, 450, 82, 62, 650, 310
    colors = ("#197278", "#e07a3f", "#5367a5", "#718355", "#a24d64")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="400" y="32" text-anchor="middle" font-family="sans-serif" font-size="20">{title}</text>']
    x_values = sorted({x for points in series.values() for x, _ in points})
    xmin, xmax = min(x_values), max(x_values)
    for tick in range(6):
        value = y_max * tick / 5
        y = top + plot_h * (1 - value / y_max)
        parts += [f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#ddd"/>',
                  f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="sans-serif" font-size="12">{value:.0%}</text>']
    for i, x in enumerate(x_values):
        px = left + plot_w * i / max(1, len(x_values)-1)
        parts.append(f'<text x="{px:.1f}" y="{top+plot_h+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{x:.0%}</text>')
    for idx, (name, points) in enumerate(series.items()):
        coords = [(left + plot_w * (x - xmin) / (xmax - xmin or 1), top + plot_h * (1 - y / y_max)) for x, y in points]
        color = colors[idx % len(colors)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y in coords)}"/>')
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        lx = left + (idx % 3) * 205
        ly = height - 44 + (idx // 3) * 18
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+20}" y2="{ly}" stroke="{color}" stroke-width="3"/><text x="{lx+26}" y="{ly+4}" font-family="sans-serif" font-size="12">{name}</text>')
    parts += [f'<text x="{left+plot_w/2}" y="{height-4}" text-anchor="middle" font-family="sans-serif" font-size="13">Sensor corruption probability</text>',
              f'<text x="18" y="{top+plot_h/2}" transform="rotate(-90 18 {top+plot_h/2})" text-anchor="middle" font-family="sans-serif" font-size="13">Accuracy / coverage</text>', '</svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def svg_bars(path: Path, title: str, rows: list[dict[str, object]], value_key: str, label: str) -> None:
    width, height = 760, max(300, 70 + 58 * len(rows))
    maximum = max(float(row[value_key]) for row in rows) or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="380" y="30" text-anchor="middle" font-family="sans-serif" font-size="19">{title}</text>']
    for idx, row in enumerate(rows):
        y = 58 + idx * 58
        value = float(row[value_key])
        bar = 475 * value / maximum
        name = row.get("engine", row.get("method", row.get("combination", row.get("reliability", ""))))
        parts += [f'<text x="185" y="{y+21}" text-anchor="end" font-family="sans-serif" font-size="13">{name}</text>',
                  f'<rect x="200" y="{y}" width="{bar:.2f}" height="30" fill="#197278"/>',
                  f'<text x="{210+bar:.1f}" y="{y+21}" font-family="sans-serif" font-size="12">{value:.4g}</text>']
    parts += [f'<text x="440" y="{height-12}" text-anchor="middle" font-family="sans-serif" font-size="13">{label}</text>', '</svg>']
    path.write_text("\n".join(parts), encoding="utf-8")


def run(seed: int = 2026, samples: int = 1200, repeats: int = 5) -> None:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    evaluation_rows: list[dict[str, object]] = []
    chart: dict[str, list[tuple[float, float]]] = {}
    selected_weights: dict[int, float] = {}
    methods = {"Rule (selective)": rule_predict, "Naive Bayes": bayes_predict,
               "D-S / Dempster": ds_predict,
               "D-S / Yager": lambda obs: ds_predict(obs, combination="yager"),
               "Hybrid (fixed)": lambda obs: hybrid_predict(obs, rule_weight=1.25)[0]}
    for rep in range(repeats):
        validation = make_dataset(seed + 2_000_000 + rep, samples)
        lambda_scores = []
        for weight in (-2.0, 0.0, 0.5, 1.25, 2.0, 3.0):
            score = evaluate(validation, lambda obs, w=weight: hybrid_predict(obs, w)[0],
                             0.2, seed + 3_000_000 + rep)
            lambda_scores.append((score["accuracy"], -abs(weight), weight))
        selected_weights[rep] = max(lambda_scores)[2]
    for noise in NOISE_LEVELS:
        per_method = {name: [] for name in (*methods, "Hybrid (validation tuned)")}
        for rep in range(repeats):
            rows = make_dataset(seed + rep, samples)
            predictors = dict(methods)
            selected_weight = selected_weights[rep]
            predictors["Hybrid (validation tuned)"] = lambda obs, w=selected_weight: hybrid_predict(obs, w)[0]
            for name, predictor in predictors.items():
                per_method[name].append(evaluate(rows, predictor, noise,
                    seed + 100_000 + rep * 1_000 + int(noise * 100)))
        for name, scores in per_method.items():
            row: dict[str, object] = {"method": name, "noise_probability": noise, "repeats": repeats, "samples_per_repeat": samples}
            for metric in ("accuracy", "macro_f1", "coverage", "selective_accuracy"):
                values = [score[metric] for score in scores]
                row[f"{metric}_mean"] = round(statistics.mean(values), 6)
                row[f"{metric}_sd"] = round(statistics.stdev(values), 6) if len(values) > 1 else 0.0
            evaluation_rows.append(row)
            chart.setdefault(name, []).append((noise, float(row["accuracy_mean"])))
    write_csv(OUT / "inference_comparison.csv", evaluation_rows)
    write_csv(OUT / "noise_accuracy.csv", [
        {"method": row["method"], "noise_probability": row["noise_probability"],
         "accuracy_mean": row["accuracy_mean"], "accuracy_sd": row["accuracy_sd"]}
        for row in evaluation_rows])
    weight_counts = {weight: list(selected_weights.values()).count(weight)
                     for weight in sorted(set(selected_weights.values()))}
    write_csv(OUT / "hybrid_weight_selection.csv", [
        {"validation_noise": 0.2, "candidate_weight": weight, "selected_repeats": count,
         "selection_frequency": count / repeats} for weight, count in weight_counts.items()])
    svg_lines(OUT / "noise_accuracy.svg", "Inference accuracy under sensor noise", chart, 1.0)

    # D-S reliability sensitivity and conflict-handling comparison use identical samples.
    ds_rows = []
    sensitivity_rows = []
    for rep in range(repeats):
        rows = make_dataset(seed + rep, samples)
        for combination in ("dempster", "yager"):
            scores = evaluate(rows, lambda obs, c=combination: ds_predict(obs, combination=c), 0.2, seed + 500_000 + rep)
            ds_rows.append({"combination": combination, **scores})
        for reliability in (0.50, 0.60, 0.68, 0.75, 0.85, 0.95):
            scores = evaluate(rows, lambda obs, q=reliability: ds_predict(obs, reliability=q), 0.2, seed + 600_000 + rep)
            sensitivity_rows.append({"reliability": reliability, **scores})
    ds_agg = []
    for name in ("dempster", "yager"):
        subset = [r for r in ds_rows if r["combination"] == name]
        ds_agg.append({"combination": name, "accuracy_mean": statistics.mean(r["accuracy"] for r in subset),
                       "accuracy_sd": statistics.stdev(r["accuracy"] for r in subset) if repeats > 1 else 0.0})
    write_csv(OUT / "ds_conflict_optimization_runs.csv", ds_rows)
    write_csv(OUT / "ds_parameter_sensitivity_runs.csv", sensitivity_rows)
    write_csv(OUT / "ds_conflict_optimization.csv", ds_agg)
    svg_bars(OUT / "ds_conflict_optimization.svg", "D-S conflict rule at 20% noise", ds_agg, "accuracy_mean", "Accuracy")
    sens_agg = []
    for q in (0.50, 0.60, 0.68, 0.75, 0.85, 0.95):
        subset = [r for r in sensitivity_rows if r["reliability"] == q]
        sens_agg.append({"reliability": q, "accuracy_mean": statistics.mean(r["accuracy"] for r in subset),
                         "accuracy_sd": statistics.stdev(r["accuracy"] for r in subset) if repeats > 1 else 0.0,
                         "macro_f1_mean": statistics.mean(r["macro_f1"] for r in subset),
                         "macro_f1_sd": statistics.stdev(r["macro_f1"] for r in subset) if repeats > 1 else 0.0})
    write_csv(OUT / "ds_parameter_sensitivity.csv", sens_agg)
    svg_bars(OUT / "ds_sensitivity.svg", "D-S reliability sensitivity at 20% noise", sens_agg, "accuracy_mean", "Accuracy")

    # Compare baseline and indexed rule inference at several knowledge-base sizes.
    rule_rows = []
    cases = [make_dataset(seed + 900_000 + i, 1)[0][1] for i in range(max(samples, 600))]
    for distractors in (0, 100, 500, 1000):
        rules = RULES + tuple(Rule(frozenset({f"irrelevant_{i}"}), f"unused_{i}", f"irrelevant {i}") for i in range(distractors))
        for indexed in (False, True):
            runs = []
            checks_sum = 0
            conclusions = 0
            for _ in range(repeats):
                start = time.perf_counter()
                for observation in cases:
                    facts, _, checks = forward_chain(observation, indexed=indexed, rules=rules)
                    checks_sum += checks
                    conclusions += len(facts)
                runs.append(time.perf_counter() - start)
            rule_rows.append({"distractor_rules": distractors, "engine": "indexed" if indexed else "full_scan",
                              "samples": len(cases) * repeats, "elapsed_mean_seconds": statistics.mean(runs),
                              "elapsed_sd_seconds": statistics.stdev(runs) if repeats > 1 else 0.0,
                              "checks_per_sample": checks_sum / (len(cases) * repeats),
                              "mean_fact_count": conclusions / (len(cases) * repeats)})
    write_csv(OUT / "rule_engine_scaling.csv", rule_rows)
    with (OUT / "rule_engine.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rule_rows[0]))
        writer.writeheader()
        writer.writerows(rule_rows)
    check_plot_rows = [row for row in rule_rows if row["distractor_rules"] == 500]
    svg_bars(OUT / "rule_checks.svg", "Rule checks with 500 irrelevant rules", check_plot_rows, "checks_per_sample", "Checks per sample")

    # Disclose deterministic-layer coverage and action safety separately from diagnosis accuracy.
    base = make_dataset(seed + 777_777, samples * repeats)
    covered = sum(rule_predict(obs) != "unknown" for _, obs in base) / len(base)
    shutdown_rate = sum("shutdown" in forward_chain(obs)[0] for _, obs in base) / len(base)
    comparison = {(row["method"], row["noise_probability"]): row for row in evaluation_rows}
    ds_lookup = {row["combination"]: row for row in ds_agg}
    report = [
        "# 实验结果解读", "",
        f"随机种子 {seed}，每个主实验条件重复 {repeats} 次，每次 {samples} 个合成样本。数据由先验和条件概率表生成，不是实测设备数据。", "",
        "## 分类与噪声", "",
        "| 方法 | 0% 噪声准确率 | 20% 噪声准确率 | 50% 噪声准确率 | 20% 噪声 macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in (*methods, "Hybrid (validation tuned)"):
        values = [comparison[(method, p)] for p in (0.0, 0.2, 0.5)]
        report.append(f"| {method} | {values[0]['accuracy_mean']:.3f} ± {values[0]['accuracy_sd']:.3f} | {values[1]['accuracy_mean']:.3f} ± {values[1]['accuracy_sd']:.3f} | {values[2]['accuracy_mean']:.3f} ± {values[2]['accuracy_sd']:.3f} | {values[1]['macro_f1_mean']:.3f} ± {values[1]['macro_f1_sd']:.3f} |")
    report += ["", f"规则系统诊断覆盖率为 {covered:.1%}；未覆盖样本按错误计入总体准确率，并另报覆盖样本准确率。贝叶斯参数与生成器一致，因此是已知参数的模拟基准。",
               f"独立验证集选择出的混合规则权重频次为 `{weight_counts}`。权重为 0 表示当前规则特征没有在验证样本上改善分类，混合模型退化为贝叶斯基线；本实验不宣称融合提升了精度。", "",
               "## 优化与敏感性", "",
               "| 无关规则数 | 全扫描秒/批 | 索引秒/批 | 全扫描检查/样本 | 索引检查/样本 |", "|---:|---:|---:|---:|---:|"]
    for distractors in (0, 100, 500, 1000):
        full = next(row for row in rule_rows if row["distractor_rules"] == distractors and row["engine"] == "full_scan")
        indexed = next(row for row in rule_rows if row["distractor_rules"] == distractors and row["engine"] == "indexed")
        report.append(f"| {distractors} | {full['elapsed_mean_seconds']:.4f} | {indexed['elapsed_mean_seconds']:.4f} | {full['checks_per_sample']:.2f} | {indexed['checks_per_sample']:.2f} |")
    report += ["", "索引法在小规则库会受索引维护成本影响；无关规则增多后才体现收益。检查次数是搜索工作代理，计数语义在两种实现间不同，需结合墙钟时间解读。",
               f"20% 噪声下 Dempster 准确率 {ds_lookup['dempster']['accuracy_mean']:.3f} ± {ds_lookup['dempster']['accuracy_sd']:.3f}，Yager {ds_lookup['yager']['accuracy_mean']:.3f} ± {ds_lookup['yager']['accuracy_sd']:.3f}。在当前模拟参数下 Yager 没有提升准确率；冲突转移的价值是保留无知质量，不能仅按准确率判优。",
               "可靠度扫描中多数 q 值得到相同分类，因为该区间改变质量值但没有改变单点类别排序；这说明 argmax 决策对该参数区间不敏感，不代表质量分布或校准不受影响。", "",
               "## 限制", "", "合成数据、互斥单故障、离散传感器和人工 D-S 参数限制了外部有效性。需在真实独立数据上估参、校准并验证；规则优化结论只适用于当前推理器和规则规模。"]
    (OUT / "result_interpretation.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT / "run_summary.txt").write_text(
        f"seed={seed}\nrepeats={repeats}\nsamples_per_repeat={samples}\ntotal_synthetic_cases={samples*repeats}\n"
        f"rule_diagnosis_coverage={covered:.6f}\nsafety_interlock_rate={shutdown_rate:.6f}\n"
        f"tuned_hybrid_weights={weight_counts}\n"
        f"outputs=inference_comparison.csv, noise_accuracy.csv, hybrid_weight_selection.csv, ds_conflict_optimization.csv, ds_parameter_sensitivity.csv, rule_engine_scaling.csv, result_interpretation.md, noise_accuracy.svg, ds_conflict_optimization.svg, ds_sensitivity.svg, rule_checks.svg\n",
        encoding="utf-8")
    print(f"Wrote experiments to {OUT} (seed={seed}, repeats={repeats}, samples/repeat={samples})")
    print(f"Rule coverage={covered:.3f}; safety interlock trigger rate={shutdown_rate:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run(args.seed, args.samples, args.repeats)


if __name__ == "__main__":
    main()
