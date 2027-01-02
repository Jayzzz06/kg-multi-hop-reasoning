# 论文证据对照表

写论文和准备答辩时，每个数字从哪来、在哪个文件里。

| 论文章节 | 用到的数据 | 文件 |
|---|---|---|
| 三 3.1 图谱规模 | 48 实体、54 三元组；关系 13/28/7/3/3；类型 8/24/7/3/6 | `python src/kg_graph.py` 打印；`data/graph.json` |
| 三 3.2 边权与启发式 | 五类关系代价；抽象图跳数 × 最小边权 | `src/kg_graph.py` 的 `REL_COST`、`make_heuristic` |
| 四 4.3 四种搜索对比 | 最优率、平均扩展节点、候选数、耗时 | `results/search_summary.csv`、`results/search_tasks.csv` |
| 四 4.3 跳数上限放宽 | L=2..6 时枚举访问节点 8.75→101.08；A* 恒 4.83；候选 0.92→1.83 | `results/enum_growth.csv`、`results/fig_enum_growth.svg` |
| 四 4.3 无关节点扩展 | k=400 时枚举 759.33、BFS 25.79、Dijkstra 52.96、A* 21.83 | `results/scale.csv`、`results/fig_scale.svg` |
| 四 4.3 案例 | t01 扩展 3/55；t24 扩展 31/221，BFS 5 跳代价 6.6 非最优 | `results/case_paths.csv`、`results/search_tasks.csv` |
| 四 4.4 带钢小样本 | NEU 5-shot：ResNet12 0.6258、Cal-only 0.5876、Cal-weighted 0.5866、MAML 0.3134（clean）；dark 0.4257；contrast_025 0.3432 | `results/ref/steel_summary.csv`、`steel_paired.csv` |
| 四 4.5 故障诊断 | 0/20/50% 噪声：规则 0.295/0.217/0.117；Bayes 0.645/0.527/0.355；D-S 0.544/0.478/0.340；混合退化到 Bayes | `results/ref/fault_noise_accuracy.csv`、`fault_inference_comparison.csv` |
| 四 4.5 D-S 对照 | 主表 20% 噪声 Dempster 0.478、Yager 0.458；单独冲突对照 0.471 / 0.448 | `results/ref/fault_inference_comparison.csv`、`results/ref/fault_ds_conflict.csv` |
| 四 4.5 规则引擎扩展 | 无关规则 0→1000，全扫描检查 6.24→1567.08，索引恒 3.46 | `results/ref/fault_rule_engine_scaling.csv` |
| 四 4.4 多种子 | 种子 2026 为主；三个种子平均：clean ResNet12 52.7%、Cal-weighted 51.5%；dark 37.4%/39.4%；ResNet12 clean 三种子 62.6/41.1/54.5 | `results/ref/training_seeds.csv` |
| 五 5.3 多种子 | 主种子 2026 加两个附加种子 2027、2028 的准确率均值与样本标准差 | `results/ref/training_seeds.csv` |
| 五 局限 | 干扰节点 400 时 A* 21.83 接近 BFS 25.79；混合权重选到 0；规则覆盖 50% | 同上 |

带钢与故障诊断的源码放在 `ref_experiments/steel`、`ref_experiments/fault`，数据、权重和 ONNX 文件没有提交；论文引用的结果表在 `results/ref/`。
