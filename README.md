# 呼吸疾病知识图谱多跳推理演示

《人工智能》选修课期末论文的配套代码。实验部分在一个小规模呼吸系统疾病知识图谱上比较四种路径搜索（全枚举、BFS、Dijkstra、A*）；系统部分是一个本地网页，可以选起点、终点和算法，查看路径、扩展节点数和代价，也可以用产生式规则按症状先筛一遍候选疾病。

只用 Python 标准库，不需要安装第三方包。

## 运行

需要 Python 3.10 及以上。在仓库根目录执行：

```bash
python src/kg_search.py          # 跑对比实验，输出 results/ 下的 CSV 和 SVG
python src/web/server.py         # 启动演示，浏览器打开 http://127.0.0.1:8765
python tools/plot_paper_figures.py   # 可选：画论文里的流程图和故障诊断曲线
```

`src/web/server.py` 默认端口 8765，也可以加一个参数换端口，比如 `python src/web/server.py 9000`。

演示页默认停在“流涕 → 急性支气管炎，A*”，也可以直接带参数打开：

```
http://127.0.0.1:8765/?start=咳嗽&goal=咯血&algo=astar
```

算法取 `enum`、`bfs`、`dijkstra`、`astar` 之一。

## 实验设置

- 图谱：48 个实体、54 条三元组。实体分五类（疾病 8、症状 24、药物 7、科室 3、概念 6），关系到类型共五种：`is_a` 13 条、`has_symptom` 28 条、`treat_with` 7 条、`has_complication` 3 条、`visit` 3 条。三元组和 7 条产生式规则取自课堂演示 `medical_kr_demo.py`。
- 边权：按“这条边作为诊断证据的推理跨度”人工设定，`is_a` 1.6、`has_symptom` 1.0、`treat_with` 1.2、`has_complication` 1.4、`visit` 0.8。没有用真实病历校准。
- 查询集：24 个起止对（`src/kg_search.py` 的 `TASKS`），包括症状到疾病、症状到药物、症状到科室、症状到症状、症状到概念。其中 22 个是 2 跳，`t08` 是 3 跳，`t24` 是 6 跳。
- 启发式：把 5 个实体类型当成抽象图，`h(n) = 最小边权 × 两类型在抽象图上的最少跳数`。抽象图是原图的松弛，所以 `h` 不高估，且满足一致性。
- 枚举：DFS 枚举长度不超过 6 的所有简单路径，返回代价最小的一条。`expanded` 记访问节点的次数，`candidates` 记完整路径条数。

## 主要结果

24 个查询上的平均结果（`results/search_summary.csv`，时间与机器有关，仅供参考）：

| 算法 | 最优率 | 平均扩展节点 | 平均候选数 | 平均耗时(ms) |
|---|---:|---:|---:|---:|
| Enum(L=6) | 1.000 | 101.08 | 1.83 | 0.026 |
| BFS | 0.958 | 8.79 | — | 0.003 |
| Dijkstra | 1.000 | 7.42 | — | 0.006 |
| A* | 1.000 | 4.83 | — | 0.006 |

BFS 按跳数最少，但 24 个查询里有 1 个跳数短的路径代价更高（`t24` 咳嗽→咯血），所以最优率是 0.958。

跳数上限从 2 放宽到 6 时，枚举平均访问节点数从 8.75 涨到 101.08，候选路径从 0.92 条涨到 1.83 条，A* 的扩展节点数一直是 4.83（`results/enum_growth.csv`）。

往图上挂 400 个无关的症状叶子节点后，枚举访问节点数 101.08 → 759.33，Dijkstra 7.42 → 52.96，A* 4.83 → 21.83，BFS 8.79 → 25.79（`results/scale.csv`）。这些叶子只连一个疾病节点，不改变任何查询的最优路径，只增加要排除的节点。

## 目录

```
src/kg_graph.py        三元组、规则、边权、节点类型、抽象启发式
src/kg_search.py       四种搜索与对比实验
src/svg_util.py        简单 SVG 柱状图/折线图
src/web/server.py      演示后端（http.server + /api）
web/                   演示前端（原生 HTML/CSS/JS）
data/graph.json        图谱导出，方便查看
results/               实验结果 CSV/SVG
results/ref/           两类课堂实验的结果表（带钢、故障诊断），论文里引用
ref_experiments/       这两次课堂实验的源码（steel、fault），数据与权重未提交
tools/                 论文插图脚本
docs/demo_script.md    1 分钟录屏的分镜
```

## 结果文件

- `results/search_tasks.csv`：每个查询、每种算法的代价、跳数、扩展节点数、耗时。
- `results/search_summary.csv`：按算法汇总。
- `results/case_paths.csv`：24 个查询的 A* 最优路径。
- `results/enum_growth.csv`：跳数上限放宽时候选数与扩展节点数的变化。
- `results/scale.csv`：挂无关叶子节点后的扩展节点数与耗时。
- `results/fig_search_expand.svg`、`fig_enum_growth.svg`、`fig_scale.svg`：对应上面三组数据。
- `results/ref/`：带钢小样本（`steel_*.csv`、`training_seeds.csv`）和工业设备故障诊断（`fault_*.csv`）的原始结果表，由各自课堂实验项目生成，源码在 `ref_experiments/`。

## 数据来源

- 呼吸系统疾病三元组与产生式规则：课程演示 `medical_kr_demo.py`。
- 带钢缺陷：NEU-DET 与 mini-ImageNet，详见 `results/ref/` 对应实验的 README（不在本仓库）。
- 故障诊断：按给定概率表合成的 6000 个样本，种子 2026，不是实测设备数据。

## 限制

- 图只有 48 个节点，扩展节点数的绝对差异不大，结论主要在趋势上。
- 边权是人工设定的，换一组权重，最优路径可能变化。
- 启发式只利用了节点类型，遇到同类型的干扰节点区分不开，所以无关节点增多时 A* 的优势会缩小（400 个叶子时扩展到 21.83，接近 BFS 的 25.79）。
- 枚举限长 6，超过 6 跳的路径不会被枚举到；这批查询的最优路径都不超过 6 跳。
- 带钢表 5 是训练种子 2026 的结果；`results/ref/training_seeds.csv` 有三个种子的逐项数值，NEU 5-shot 平均后干净条件 ResNet12 52.7%、Cal-weighted 51.5%，暗光 37.4% 对 39.4%，方向与表 5 一致但差距缩小。
- 故障诊断的训练数据由概率表合成，规则只有 3 条，覆盖率在 50% 左右。
- 规则只有 7 条，覆盖的症状有限，演示里的规则初筛只是把规则得分算出来，没有做阈值判断。
