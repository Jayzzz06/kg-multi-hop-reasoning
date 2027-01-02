# -*- coding: utf-8 -*-
"""知识图谱多跳路径搜索：全枚举 / BFS / Dijkstra / A* 对比实验。

运行：python src/kg_search.py
输出：results/ 下的 CSV 和 SVG。
"""
import csv
import heapq
import random
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_graph
import svg_util

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# 24 个查询：7 个症状→疾病，6 个症状→药物，4 个症状→科室，6 个症状→症状，1 个症状→概念
TASKS = [
    # 症状 -> 疾病（均为 2 跳）
    ("t01", "流涕", "急性支气管炎"),
    ("t02", "全身酸痛", "细菌性肺炎"),
    ("t03", "鼻痒", "支气管哮喘"),
    ("t04", "头痛", "细菌性肺炎"),
    ("t05", "清水样鼻涕", "支气管哮喘"),
    ("t06", "咽痛", "急性支气管炎"),
    ("t07", "阵发性打喷嚏", "支气管哮喘"),
    # 症状 -> 症状（3 跳）
    ("t08", "乏力", "胸痛"),
    # 症状 -> 药物
    ("t09", "流涕", "对乙酰氨基酚"),
    ("t10", "咳黄脓痰", "阿莫西林"),
    ("t11", "喘息", "布地奈德"),
    ("t12", "盗汗", "异烟肼"),
    ("t13", "活动后气短", "噻托溴铵"),
    ("t14", "清水样鼻涕", "氯雷他定"),
    # 症状 -> 科室
    ("t15", "咯血", "感染科"),
    ("t16", "胸痛", "呼吸内科"),
    ("t17", "鼻痒", "耳鼻喉科"),
    ("t18", "咳黄脓痰", "呼吸内科"),
    # 症状 -> 症状（经共同疾病）
    ("t19", "高热", "胸痛"),
    ("t20", "胸痛", "咳嗽"),
    ("t21", "咳痰", "活动后气短"),
    ("t22", "气短", "喘息"),
    # 症状 -> 概念（is_a 归类）
    ("t23", "咯血", "呼吸道传染病"),
    # 症状 -> 症状：6 跳共症长链
    ("t24", "咳嗽", "咯血"),
]


def search_bfs(adj, start, goal):
    """无权最短跳数，代价只做记录，不保证最小。"""
    if start == goal:
        return {"found": True, "path": [start], "cost": 0.0, "hops": 0,
                "expanded": 0, "generated": 0}
    parent = {start: None}
    cost = {start: 0.0}
    q = deque([start])
    expanded = 0
    order = []
    while q:
        node = q.popleft()
        expanded += 1
        order.append(node)
        if node == goal:
            break
        for nb, w, _rel in adj[node]:
            if nb not in parent:
                parent[nb] = node
                cost[nb] = cost[node] + w
                q.append(nb)
    if goal not in parent:
        return {"found": False, "path": [], "cost": None, "hops": None,
                "expanded": expanded, "generated": len(parent) - 1, "order": order}
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return {"found": True, "path": path, "cost": round(cost[goal], 4),
            "hops": len(path) - 1, "expanded": expanded,
            "generated": len(parent) - 1, "order": order}


def search_best_first(adj, start, goal, h):
    """A*（h 恒为 0 时就是 Dijkstra）。"""
    counter = 0
    heap = [(h(start, goal), 0.0, counter, start)]
    dist = {start: 0.0}
    parent = {start: None}
    expanded = 0
    generated = 0
    done = set()
    order = []
    while heap:
        _f, g, _c, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        expanded += 1
        order.append(node)
        if node == goal:
            break
        for nb, w, _rel in adj[node]:
            ng = g + w
            if ng < dist.get(nb, float("inf")):
                dist[nb] = ng
                parent[nb] = node
                counter += 1
                generated += 1
                heapq.heappush(heap, (ng + h(nb, goal), ng, counter, nb))
    if goal not in dist:
        return {"found": False, "path": [], "cost": None, "hops": None,
                "expanded": expanded, "generated": generated, "order": order}
    path, cur = [], goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return {"found": True, "path": path, "cost": round(dist[goal], 4),
            "hops": len(path) - 1, "expanded": expanded,
            "generated": generated, "order": order}


def search_enum(adj, start, goal, max_len=6):
    """DFS 枚举长度 ≤ max_len 的所有简单路径，返回代价最小的一条。"""
    if start == goal:
        return {"found": True, "path": [start], "cost": 0.0, "hops": 0,
                "expanded": 0, "generated": 0, "candidates": 0, "order": [start]}
    best = {"cost": float("inf"), "path": None}
    counter = {"expanded": 0, "candidates": 0}
    first_seen = []

    def dfs(node, path, cost, seen):
        counter["expanded"] += 1
        if node not in first_seen:
            first_seen.append(node)
        if node == goal:
            counter["candidates"] += 1
            if cost < best["cost"]:
                best["cost"] = cost
                best["path"] = list(path)
            return
        if len(path) - 1 >= max_len:
            return
        for nb, w, _rel in adj[node]:
            if nb not in seen:
                seen.add(nb)
                path.append(nb)
                dfs(nb, path, cost + w, seen)
                path.pop()
                seen.remove(nb)

    dfs(start, [start], 0.0, {start})
    if best["path"] is None:
        return {"found": False, "path": [], "cost": None, "hops": None,
                "expanded": counter["expanded"], "generated": 0,
                "candidates": counter["candidates"], "order": first_seen}
    return {"found": True, "path": best["path"], "cost": round(best["cost"], 4),
            "hops": len(best["path"]) - 1, "expanded": counter["expanded"],
            "generated": counter["candidates"], "candidates": counter["candidates"],
            "order": first_seen}


def path_text(adj, path):
    """把节点序列还原成“节点 -[关系]-> 节点”。"""
    parts = [path[0]]
    for a, b in zip(path, path[1:]):
        rel = next((r for nb, _w, r in adj[a] if nb == b), "?")
        parts.append(f"-[{rel}]-> {b}")
    return " ".join(parts)


def extend_graph(adj, types, k, seed=2026):
    """给每个疾病挂 k/8 个“干扰症状”叶子，模拟真实图谱里与查询无关的实体。

    叶子只连一个疾病父节点，走进去就出不来，不会改变任何查询的最优路径，
    只会增加搜索时要排除的节点。种子固定。
    """
    rng = random.Random(seed)
    diseases = sorted(n for n, t in types.items() if t == "疾病")
    g = {u: list(v) for u, v in adj.items()}
    t2 = dict(types)
    for i in range(k):
        leaf = f"干扰症状{i + 1}"
        parent = rng.choice(diseases)
        g[parent].append((leaf, 1.0, "has_symptom"))
        g[leaf] = [(parent, 1.0, "has_symptom")]
        t2[leaf] = "症状"
    return g, t2


def run_all():
    RESULTS.mkdir(exist_ok=True)
    adj = kg_graph.build_graph()
    types = kg_graph.node_types()
    abs_adj = kg_graph.build_abstract_adj(types)
    h = kg_graph.make_heuristic(types, abs_adj)

    algos = {
        "Enum(L=6)": lambda a, b: search_enum(adj, a, b, max_len=6),
        "BFS": lambda a, b: search_bfs(adj, a, b),
        "Dijkstra": lambda a, b: search_best_first(adj, a, b, lambda n, g: 0.0),
        "A*": lambda a, b: search_best_first(adj, a, b, h),
    }

    repeats = 200
    rows = []
    per_algo = {k: {"expanded": [], "generated": [], "time": [], "opt": [],
                    "succ": [], "hops": [], "cost": []} for k in algos}
    for tid, s, g in TASKS:
        ref = algos["Enum(L=6)"](s, g)
        for name, fn in algos.items():
            t0 = time.perf_counter()
            for _ in range(repeats):
                res = fn(s, g)
            elapsed = (time.perf_counter() - t0) * 1000 / repeats
            ok = res["found"]
            opt = ok and ref["found"] and abs(res["cost"] - ref["cost"]) < 1e-9
            rec = {
                "task": tid, "start": s, "goal": g, "algo": name,
                "found": int(ok), "cost": res["cost"], "hops": res["hops"],
                "expanded": res["expanded"], "generated": res["generated"],
                "optimal": int(opt), "time_ms": round(elapsed, 4),
            }
            rows.append(rec)
            if ok:
                per_algo[name]["expanded"].append(res["expanded"])
                per_algo[name]["generated"].append(res["generated"])
                per_algo[name]["time"].append(elapsed)
                per_algo[name]["hops"].append(res["hops"])
                per_algo[name]["cost"].append(res["cost"])
            per_algo[name]["opt"].append(int(opt))
            per_algo[name]["succ"].append(int(ok))

    with open(RESULTS / "search_tasks.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = []
    for name in algos:
        d = per_algo[name]
        n = len(TASKS)
        row = {
            "algo": name,
            "success_rate": round(sum(d["succ"]) / n, 3),
            "optimal_rate": round(sum(d["opt"]) / n, 3),
            "avg_expanded": round(sum(d["expanded"]) / n, 2),
            "avg_generated": round(sum(d["generated"]) / n, 2),
            "avg_time_ms": round(sum(d["time"]) / n, 4),
            "avg_hops": round(sum(d["hops"]) / n, 2),
            "avg_cost": round(sum(d["cost"]) / n, 3),
        }
        # 枚举的 generated 是完整候选路径数，其他算法是入队次数，单列一栏方便看
        row["avg_candidates"] = row["avg_generated"] if name.startswith("Enum") else ""
        summary.append(row)
    with open(RESULTS / "search_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)

    # 枚举访问节点数随跳数上限的增长（同一批 24 个查询求平均）
    growth = []
    for L in (2, 3, 4, 5, 6):
        cand, exp_enum, exp_astar = [], [], []
        for _tid, s, g in TASKS:
            r = search_enum(adj, s, g, max_len=L)
            cand.append(r["candidates"])
            exp_enum.append(r["expanded"])
            ra = algos["A*"](s, g)
            exp_astar.append(ra["expanded"])
        growth.append({
            "max_len": L,
            "avg_candidates": round(sum(cand) / len(cand), 2),
            "avg_enum_expanded": round(sum(exp_enum) / len(exp_enum), 2),
            "avg_astar_expanded": round(sum(exp_astar) / len(exp_astar), 2),
        })
    with open(RESULTS / "enum_growth.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(growth[0].keys()))
        w.writeheader()
        w.writerows(growth)
    print(growth)

    # 每个任务按 A* 的最优路径，供论文写案例
    cases = []
    for tid, s, g in TASKS:
        r = algos["A*"](s, g)
        cases.append({"task": tid, "start": s, "goal": g, "hops": r["hops"],
                      "cost": r["cost"], "path": path_text(adj, r["path"])})
    with open(RESULTS / "case_paths.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cases[0].keys()))
        w.writeheader()
        w.writerows(cases)
    for c in cases[:6]:
        print(c["task"], c["path"], c["hops"], c["cost"])

    # 扩展性：挂上 k 个无关叶子后，各算法扩展节点数怎么变
    scale_rows = []
    for k in (0, 50, 100, 200, 400):
        g2, t2 = extend_graph(adj, types, k)
        h2 = kg_graph.make_heuristic(t2, abs_adj)
        rec = {"k": k}
        for name, fn in {
            "Enum(L=6)": lambda a, b: search_enum(g2, a, b, max_len=6),
            "BFS": lambda a, b: search_bfs(g2, a, b),
            "Dijkstra": lambda a, b: search_best_first(g2, a, b, lambda n, g: 0.0),
            "A*": lambda a, b: search_best_first(g2, a, b, h2),
        }.items():
            exp, tm = [], []
            for _tid, s0, g0 in TASKS:
                r0 = fn(s0, g0)
                exp.append(r0["expanded"])
                t0 = time.perf_counter()
                for _ in range(20):
                    fn(s0, g0)
                tm.append((time.perf_counter() - t0) * 1000 / 20)
            rec[f"{name}_expanded"] = round(sum(exp) / len(exp), 2)
            rec[f"{name}_ms"] = round(sum(tm) / len(tm), 4)
        scale_rows.append(rec)
    with open(RESULTS / "scale.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(scale_rows[0].keys()))
        w.writeheader()
        w.writerows(scale_rows)
    for r in scale_rows:
        print(r)
    svg_util.line_chart(
        RESULTS / "fig_scale.svg",
        xs=[r["k"] for r in scale_rows],
        series=[
            ("枚举访问节点数", [r["Enum(L=6)_expanded"] for r in scale_rows]),
            ("BFS 扩展节点数", [r["BFS_expanded"] for r in scale_rows]),
            ("Dijkstra 扩展节点数", [r["Dijkstra_expanded"] for r in scale_rows]),
            ("A* 扩展节点数", [r["A*_expanded"] for r in scale_rows]),
        ],
        xlabel="挂到图上的无关叶子节点数",
        ylabel="平均扩展节点数（/查询）",
        title="无关节点增多时四种搜索的扩展节点数",
    )

    # 图 1：平均扩展节点数
    svg_util.bar_chart(
        RESULTS / "fig_search_expand.svg",
        labels=[r["algo"] for r in summary],
        values=[r["avg_expanded"] for r in summary],
        ylabel="平均扩展节点数",
        title="四种搜索在同一组 24 个查询上的平均扩展节点数",
    )
    # 图 2：枚举访问节点数随跳数上限增长，对照 A*
    svg_util.line_chart(
        RESULTS / "fig_enum_growth.svg",
        xs=[g["max_len"] for g in growth],
        series=[
            ("枚举访问节点数", [g["avg_enum_expanded"] for g in growth]),
            ("A* 扩展节点数", [g["avg_astar_expanded"] for g in growth]),
        ],
        xlabel="长度上限（跳）",
        ylabel="平均数量（/查询）",
        title="跳数上限放宽后全枚举访问节点数与 A* 扩展节点数的变化",
    )


if __name__ == "__main__":
    run_all()
