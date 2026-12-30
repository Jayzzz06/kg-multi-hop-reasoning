# -*- coding: utf-8 -*-
"""不依赖第三方库的简单 SVG 图表：柱状图、折线图。"""
from xml.sax.saxutils import escape

FONT = "Microsoft YaHei, SimHei, sans-serif"
SERIES = ["#3b6ea5", "#c0703a", "#5b8c5a", "#8a6bb0"]
GRID = "#dfe3e8"
TEXT = "#333333"


def _nice_max(v):
    if v <= 0:
        return 1
    import math
    exp = math.floor(math.log10(v))
    base = 10 ** exp
    for m in (1, 2, 2.5, 5, 10):
        if v <= m * base:
            return m * base
    return 10 * base


def _axes(w, h, ymax, ylabel, xlabel, title, ml=78, mb=62, mt=54, mr=28):
    """返回 (svg片段, 绘图区 x0, y0, x1, y1)"""
    x0, y0, x1, y1 = ml, mt, w - mr, h - mb
    parts = [
        f'<text x="{w/2}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="600" fill="{TEXT}">{escape(title)}</text>',
        f'<text x="18" y="{(y0+y1)/2}" text-anchor="middle" font-size="13" fill="{TEXT}" '
        f'transform="rotate(-90 18 {(y0+y1)/2})">{escape(ylabel)}</text>',
        f'<text x="{(x0+x1)/2}" y="{h-18}" text-anchor="middle" font-size="13" fill="{TEXT}">'
        f'{escape(xlabel)}</text>',
        f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#888"/>',
        f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#888"/>',
    ]
    for i in range(6):
        val = ymax * i / 5
        y = y1 - (y1 - y0) * i / 5
        parts.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#555">{val:g}</text>')
    return "\n".join(parts), x0, y0, x1, y1


def bar_chart(path, labels, values, ylabel, title, xlabel="", fmt="{:.1f}"):
    w, h = 760, 420
    ymax = _nice_max(max(values) * 1.18)
    axes, x0, y0, x1, y1 = _axes(w, h, ymax, ylabel, xlabel, title)
    n = len(values)
    slot = (x1 - x0) / n
    bw = min(64, slot * 0.55)
    out = [axes]
    for i, (lab, v) in enumerate(zip(labels, values)):
        cx = x0 + slot * (i + 0.5)
        bh = (y1 - y0) * v / ymax
        y = y1 - bh
        color = SERIES[i % len(SERIES)]
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
        out.append(f'<text x="{cx:.1f}" y="{y-6:.1f}" text-anchor="middle" font-size="12" fill="{TEXT}">{fmt.format(v)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{y1+20}" text-anchor="middle" font-size="12" fill="{TEXT}">{escape(str(lab))}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="{FONT}">'
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>")
    open(path, "w", encoding="utf-8").write(svg)


def line_chart(path, xs, series, xlabel, ylabel, title, fmt="{:.1f}", show_values=True):
    w, h = 760, 440
    ymax = _nice_max(max(max(vals) for _n, vals in series) * 1.18)
    axes, x0, y0, x1, y1 = _axes(w, h, ymax, ylabel, xlabel, title)
    out = [axes]
    n = len(xs)
    step = (x1 - x0) / (n - 1) if n > 1 else 0

    def px(i):
        return x0 + step * i

    for i, x in enumerate(xs):
        out.append(f'<text x="{px(i):.1f}" y="{y1+20}" text-anchor="middle" font-size="12" fill="{TEXT}">{x}</text>')
    for si, (name, vals) in enumerate(series):
        color = SERIES[si % len(SERIES)]
        pts = " ".join(f"{px(i):.1f},{y1-(y1-y0)*v/ymax:.1f}" for i, v in enumerate(vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for i, v in enumerate(vals):
            cy = y1 - (y1 - y0) * v / ymax
            out.append(f'<circle cx="{px(i):.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>')
            if show_values:
                out.append(f'<text x="{px(i):.1f}" y="{cy-9:.1f}" text-anchor="middle" font-size="11" fill="{color}">{fmt.format(v)}</text>')
        # 图例（右上角）
        lx = x1 - 190
        ly = y0 + 14 + si * 20
        out.append(f'<line x1="{lx}" y1="{ly-4}" x2="{lx+18}" y2="{ly-4}" stroke="{color}" stroke-width="2.4"/>')
        out.append(f'<text x="{lx+24}" y="{ly}" font-size="12" fill="{TEXT}">{escape(name)}</text>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="{FONT}">'
           f'<rect width="{w}" height="{h}" fill="#ffffff"/>\n' + "\n".join(out) + "\n</svg>")
    open(path, "w", encoding="utf-8").write(svg)
