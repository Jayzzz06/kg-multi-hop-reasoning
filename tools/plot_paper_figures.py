# -*- coding: utf-8 -*-
"""生成论文用的两张示意图（SVG）：混合推理流程、故障诊断噪声曲线。

数据来自 results/ref/ 下复制的课堂实验原始结果表。
运行：python tools/plot_paper_figures.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import svg_util

OUT = ROOT / "results"
FONT = "Microsoft YaHei, SimHei, sans-serif"


def pipeline():
    w, h = 760, 250
    boxes = [
        ("① 候选生成", ["产生式规则前向链", "54 条三元组邻接展开"], "规则 7 条 · 实体 48 个"),
        ("② 路径搜索", ["全枚举 / BFS", "Dijkstra / A*"], "24 个查询 · 4 种算法"),
        ("③ 校验与校准", ["小样本均值-方差校准", "朴素贝叶斯 / D-S 融合"], "带钢 5-shot · 故障 6000 样本"),
        ("④ 输出", ["解释路径与代价", "候选疾病、覆盖率、拒判"], "代价一致率 · 准确率 · macro-F1"),
    ]
    parts = [f'<rect width="{w}" height="{h}" fill="#ffffff"/>']
    bx, bw, gap, by, bh = 18, 154, 30, 30, 96
    for i, (title, lines, foot) in enumerate(boxes):
        x = bx + i * (bw + gap)
        parts.append(f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="#f7f9fb" stroke="#b9c6d3"/>')
        parts.append(f'<text x="{x + 12}" y="{by + 24}" font-size="13.5" font-weight="600" fill="#1f4e79">{title}</text>')
        for j, line in enumerate(lines):
            parts.append(f'<text x="{x + 12}" y="{by + 46 + j * 18}" font-size="10.5" fill="#36404a">{line}</text>')
        parts.append(f'<text x="{x + 12}" y="{by + bh + 20}" font-size="10" fill="#6b7580">{foot}</text>')
        if i < 3:
            ax = x + bw
            parts.append(f'<line x1="{ax + 4}" y1="{by + bh / 2}" x2="{ax + gap - 6}" y2="{by + bh / 2}" '
                         f'stroke="#6b7580" stroke-width="1.4"/>')
            parts.append(f'<polygon points="{ax + gap - 6},{by + bh / 2} {ax + gap - 13},{by + bh / 2 - 4} '
                         f'{ax + gap - 13},{by + bh / 2 + 4}" fill="#6b7580"/>')
    parts.append(f'<rect x="{bx}" y="176" width="{w - 2 * bx}" height="42" rx="4" fill="#eef3f8" stroke="#c9d6e3"/>')
    parts.append(f'<text x="{w / 2}" y="202" text-anchor="middle" font-size="11.5" fill="#36404a">'
                 f'统一验证：扩展节点数 · 最优代价一致率 · 准确率 / macro-F1 · 覆盖率 · 耗时</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
           f'font-family="{FONT}">' + "\n".join(parts) + "</svg>")
    (OUT / "fig_pipeline.svg").write_text(svg, encoding="utf-8")


def fault_noise():
    rows = list(csv.DictReader(open(OUT / "ref" / "fault_noise_accuracy.csv", encoding="utf-8-sig")))
    # 混合模型在验证集上选到权重 0，结果和朴素贝叶斯逐位相同，不重复画
    names = {
        "Rule (selective)": "规则（选择性）",
        "Naive Bayes": "朴素贝叶斯（混合模型退化后相同）",
        "D-S / Dempster": "D-S（Dempster）",
    }
    xs = sorted({r["noise_probability"] for r in rows})
    series = []
    for key, label in names.items():
        vals = {r["noise_probability"]: float(r["accuracy_mean"]) * 100 for r in rows if r["method"] == key}
        series.append((label, [vals[x] for x in xs]))
    svg_util.line_chart(
        OUT / "fig_fault_noise.svg",
        xs=xs,
        series=series,
        xlabel="传感器噪声概率",
        ylabel="准确率（%）",
        title="故障诊断在传感器噪声下的准确率（5 次重复均值）",
        show_values=False,
    )


if __name__ == "__main__":
    pipeline()
    fault_noise()
    print("done")
