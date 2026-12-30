# -*- coding: utf-8 -*-
"""多跳推理演示后端：标准库 http.server，提供页面和 /api 接口。

启动：python src/web/server.py   （默认端口 8765）
然后浏览器打开 http://127.0.0.1:8765
"""
import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
WEB = ROOT / "web"
sys.path.insert(0, str(ROOT / "src"))

import kg_graph
import kg_search

ADJ = kg_graph.build_graph()
TYPES = kg_graph.node_types()
ABS = kg_graph.build_abstract_adj(TYPES)
H = kg_graph.make_heuristic(TYPES, ABS)
STATS = kg_graph.stats()

ALGOS = {
    "enum": lambda a, b: kg_search.search_enum(ADJ, a, b, max_len=6),
    "bfs": lambda a, b: kg_search.search_bfs(ADJ, a, b),
    "dijkstra": lambda a, b: kg_search.search_best_first(ADJ, a, b, lambda n, g: 0.0),
    "astar": lambda a, b: kg_search.search_best_first(ADJ, a, b, H),
}


def graph_payload():
    nodes = [{"id": n, "type": TYPES[n]} for n in sorted(TYPES)]
    edges = [{"source": s, "target": o, "rel": p, "cost": w}
             for s, p, o in kg_graph.TRIPLES
             for w in [kg_graph.REL_COST[p]]]
    # 规则里的症状原本是 set，转成 list 才能进 JSON
    rules = [{"if": sorted(r["if"]), "then": r["then"], "cf": r["cf"]} for r in kg_graph.RULES]
    return {"nodes": nodes, "edges": edges, "rules": rules, "stats": STATS}


def search_payload(start, goal, algo):
    fn = ALGOS.get(algo)
    if fn is None:
        return {"error": f"unknown algo: {algo}"}
    if start not in TYPES or goal not in TYPES:
        return {"error": "unknown node"}
    t0 = time.perf_counter()
    res = fn(start, goal)
    ms = (time.perf_counter() - t0) * 1000
    out = {
        "found": res["found"], "path": res["path"], "hops": res["hops"],
        "cost": res["cost"], "expanded": res["expanded"],
        "generated": res["generated"], "order": res.get("order", []),
        "candidates": res.get("candidates"),
        "time_ms": round(ms, 4), "algo": algo, "start": start, "goal": goal,
    }
    # 路径上的边，前端画高亮用
    edges = []
    if res["found"]:
        for a, b in zip(res["path"], res["path"][1:]):
            rel = next((r for nb, _w, r in ADJ[a] if nb == b), "?")
            cost = next((w for nb, w, _r in ADJ[a] if nb == b), 0)
            edges.append({"from": a, "to": b, "rel": rel, "cost": cost})
    out["path_edges"] = edges
    return out


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt, *args):
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/graph":
            return self._json(graph_payload())
        if url.path == "/api/search":
            q = parse_qs(url.query)
            start = q.get("start", [""])[0]
            goal = q.get("goal", [""])[0]
            algo = q.get("algo", ["astar"])[0]
            return self._json(search_payload(start, goal, algo))
        if url.path == "/api/stats":
            return self._json(STATS)
        return super().do_GET()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving on http://127.0.0.1:{port}")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
