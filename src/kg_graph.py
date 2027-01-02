# -*- coding: utf-8 -*-
"""呼吸系统疾病知识图谱：三元组、关系代价、节点类型与启发函数。

三元组与产生式规则直接取自课堂演示 medical_kr_demo.py，
这里只补了边权和节点类型，供路径搜索使用。
"""
from collections import defaultdict, deque

# (主体, 关系, 客体)
TRIPLES = [
    # is_a 概念层次
    ("普通感冒", "is_a", "上呼吸道感染"),
    ("流行性感冒", "is_a", "呼吸道传染病"),
    ("急性支气管炎", "is_a", "下呼吸道感染"),
    ("细菌性肺炎", "is_a", "下呼吸道感染"),
    ("过敏性鼻炎", "is_a", "上呼吸道过敏性疾病"),
    ("支气管哮喘", "is_a", "慢性气道炎症性疾病"),
    ("慢性阻塞性肺疾病", "is_a", "慢性气道炎症性疾病"),
    ("肺结核", "is_a", "呼吸道传染病"),
    ("上呼吸道感染", "is_a", "呼吸系统疾病"),
    ("下呼吸道感染", "is_a", "呼吸系统疾病"),
    ("呼吸道传染病", "is_a", "呼吸系统疾病"),
    ("上呼吸道过敏性疾病", "is_a", "呼吸系统疾病"),
    ("慢性气道炎症性疾病", "is_a", "呼吸系统疾病"),
    # has_symptom
    ("普通感冒", "has_symptom", "流涕"),
    ("普通感冒", "has_symptom", "鼻塞"),
    ("普通感冒", "has_symptom", "打喷嚏"),
    ("普通感冒", "has_symptom", "咽痛"),
    ("普通感冒", "has_symptom", "低热"),
    ("流行性感冒", "has_symptom", "高热"),
    ("流行性感冒", "has_symptom", "全身酸痛"),
    ("流行性感冒", "has_symptom", "乏力"),
    ("流行性感冒", "has_symptom", "头痛"),
    ("急性支气管炎", "has_symptom", "咳嗽"),
    ("急性支气管炎", "has_symptom", "咳痰"),
    ("细菌性肺炎", "has_symptom", "高热"),
    ("细菌性肺炎", "has_symptom", "咳嗽"),
    ("细菌性肺炎", "has_symptom", "咳黄脓痰"),
    ("细菌性肺炎", "has_symptom", "胸痛"),
    ("过敏性鼻炎", "has_symptom", "阵发性打喷嚏"),
    ("过敏性鼻炎", "has_symptom", "清水样鼻涕"),
    ("过敏性鼻炎", "has_symptom", "鼻痒"),
    ("支气管哮喘", "has_symptom", "喘息"),
    ("支气管哮喘", "has_symptom", "夜间咳嗽"),
    ("支气管哮喘", "has_symptom", "气短"),
    ("慢性阻塞性肺疾病", "has_symptom", "慢性咳嗽"),
    ("慢性阻塞性肺疾病", "has_symptom", "咳痰"),
    ("慢性阻塞性肺疾病", "has_symptom", "活动后气短"),
    ("肺结核", "has_symptom", "慢性咳嗽"),
    ("肺结核", "has_symptom", "咯血"),
    ("肺结核", "has_symptom", "盗汗"),
    ("肺结核", "has_symptom", "消瘦"),
    # treat_with
    ("普通感冒", "treat_with", "对乙酰氨基酚"),
    ("流行性感冒", "treat_with", "奥司他韦"),
    ("细菌性肺炎", "treat_with", "阿莫西林"),
    ("过敏性鼻炎", "treat_with", "氯雷他定"),
    ("支气管哮喘", "treat_with", "布地奈德"),
    ("肺结核", "treat_with", "异烟肼"),
    ("慢性阻塞性肺疾病", "treat_with", "噻托溴铵"),
    # has_complication
    ("流行性感冒", "has_complication", "细菌性肺炎"),
    ("普通感冒", "has_complication", "急性支气管炎"),
    ("过敏性鼻炎", "has_complication", "支气管哮喘"),
    # visit
    ("细菌性肺炎", "visit", "呼吸内科"),
    ("肺结核", "visit", "感染科"),
    ("过敏性鼻炎", "visit", "耳鼻喉科"),
]

# 产生式规则：IF 症状集 THEN 疾病，cf 为规则置信度
RULES = [
    {"if": {"流涕", "鼻塞", "打喷嚏", "咽痛"}, "then": "普通感冒", "cf": 0.90},
    {"if": {"高热", "全身酸痛", "乏力", "头痛"}, "then": "流行性感冒", "cf": 0.88},
    {"if": {"咳嗽", "咳黄脓痰", "高热", "胸痛"}, "then": "细菌性肺炎", "cf": 0.85},
    {"if": {"慢性咳嗽", "咯血", "盗汗", "消瘦"}, "then": "肺结核", "cf": 0.80},
    {"if": {"阵发性打喷嚏", "清水样鼻涕", "鼻痒"}, "then": "过敏性鼻炎", "cf": 0.90},
    {"if": {"喘息", "夜间咳嗽", "气短"}, "then": "支气管哮喘", "cf": 0.85},
    {"if": {"慢性咳嗽", "咳痰", "活动后气短"}, "then": "慢性阻塞性肺疾病", "cf": 0.82},
]

# 关系代价：按“这条边作为诊断证据的推理跨度”人工设定，不是学出来的。
# visit（疾病→科室）最直接，代价最低；is_a 只表示归类，借它横跳解释不通，代价最高。
REL_COST = {
    "is_a": 1.6,
    "has_symptom": 1.0,
    "treat_with": 1.2,
    "has_complication": 1.4,
    "visit": 0.8,
}
W_MIN = min(REL_COST.values())


def node_types(triples=TRIPLES):
    """按边角色给节点分五类：疾病、症状、药物、科室、概念。"""
    types = {}
    for s, p, o in triples:
        if p == "has_symptom":
            types[o] = "症状"
        elif p == "treat_with":
            types[o] = "药物"
        elif p == "visit":
            types[o] = "科室"
    diseases = {s for s, p, o in triples if p == "has_symptom"}
    for d in diseases:
        types[d] = "疾病"
    for s, p, o in triples:
        if p == "is_a":
            types.setdefault(o, "概念")
            types.setdefault(s, "概念")
    for s, p, o in triples:
        types.setdefault(s, "概念")
        types.setdefault(o, "概念")
    # 有 has_symptom 出边的节点是疾病，上面 setdefault 不会覆盖已标好的
    for d in diseases:
        types[d] = "疾病"
    return types


def build_graph(triples=TRIPLES):
    """无向带权邻接表：node -> [(邻居, 代价, 原关系)]。"""
    adj = defaultdict(list)
    for s, p, o in triples:
        w = REL_COST[p]
        adj[s].append((o, w, p))
        adj[o].append((s, w, p))
    return dict(adj)


def build_abstract_adj(types):
    """抽象图：节点是五个类型，两个类型间有边当且仅当原图存在跨类边。"""
    abs_adj = defaultdict(set)
    for s, p, o in TRIPLES:
        a, b = types[s], types[o]
        if a != b:
            abs_adj[a].add(b)
            abs_adj[b].add(a)
    return {k: sorted(v) for k, v in abs_adj.items()}


def abs_distances(types, abs_adj):
    """抽象图上各类到各类的最少跳数。"""
    dist = {}
    for start in abs_adj:
        d = {start: 0}
        q = deque([start])
        while q:
            cur = q.popleft()
            for nb in abs_adj[cur]:
                if nb not in d:
                    d[nb] = d[cur] + 1
                    q.append(nb)
        dist[start] = d
    return dist


def make_heuristic(types, abs_adj):
    """抽象启发：h(n) = W_MIN × 类型间最少跳数，可采纳且一致。"""
    dist = abs_distances(types, abs_adj)

    def h(node, goal):
        if node == goal:
            return 0.0
        # 扩展实验挂上来的干扰叶子也标成“症状”，所以同类型干扰分不出来；
        # 这里查不到类型时返回 0，只是兜底。
        t = types.get(node)
        if t is None:
            return 0.0
        d = dist.get(t, {}).get(types[goal])
        return W_MIN * d if d is not None else 0.0

    return h


def stats():
    nodes = set()
    rel_count = defaultdict(int)
    for s, p, o in TRIPLES:
        nodes.add(s)
        nodes.add(o)
        rel_count[p] += 1
    types = node_types()
    type_count = defaultdict(int)
    for n in nodes:
        type_count[types[n]] += 1
    return {
        "nodes": len(nodes),
        "edges": len(TRIPLES),
        "relations": dict(rel_count),
        "types": dict(type_count),
    }


if __name__ == "__main__":
    print(stats())
    g = build_graph()
    print("平均度数", round(sum(len(v) for v in g.values()) / len(g), 2))
