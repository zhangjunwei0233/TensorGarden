"""Generate open-canvas editorial SVG diagrams for Machine Learning Batch 2 notes (with true LaTeX math)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

DIAGRAMS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIAGRAMS_ROOT))

from lg_svg import Canvas, COLORS  # noqa: E402

OUT_DIR = DIAGRAMS_ROOT.parent / "content" / "zh" / "机器学习" / "assets"


def _path_from_points(points: list[tuple[float, float]], close: bool = False) -> str:
    parts = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
    for x, y in points[1:]:
        parts.append(f"L {x:.1f} {y:.1f}")
    if close:
        parts.append("Z")
    return " ".join(parts)


# =============================================================================
# 1. 决策树 — 树状问答 <-> 特征空间轴对齐切分
# =============================================================================
def make_decision_tree_split() -> Path:
    c = Canvas(760, 276)

    c.text(20, 26, "树结构：逐层提问过滤样本", size=13.5, color="ink", bold=True)
    c.text(20, 44, "每个内部节点按单个特征阈值将样本分成两支", size=11.5, color="muted")

    root_x, root_y = 186, 88
    c.math_chip(root_x - 48, root_y - 16, 96, 32, r"x_1 \le 0.5\ ?", style="accent", font_size=12.5, rx=6)

    l1_x, l1_y = 92, 174
    c.arrow(root_x - 20, root_y + 16, l1_x + 12, l1_y - 17, color="muted", width=1.2)
    c.text(122, 128, "是", size=11, color="body", anchor="end")
    c.chip(l1_x - 38, l1_y - 15, 76, 30, "类别 A", style="solid_accent", font_size=12, mono=False, rx=15)

    r1_x, r1_y = 278, 168
    c.arrow(root_x + 20, root_y + 16, r1_x - 10, r1_y - 17, color="muted", width=1.2)
    c.text(248, 128, "否", size=11, color="body", anchor="start")
    c.math_chip(r1_x - 48, r1_y - 16, 96, 32, r"x_2 \le 0.4\ ?", style="plain", font_size=12.5, rx=6)

    rl_x, rl_y = 204, 244
    rr_x, rr_y = 342, 244
    c.arrow(r1_x - 16, r1_y + 16, rl_x + 10, rl_y - 16, color="muted", width=1.2)
    c.text(226, 206, "是", size=11, color="body", anchor="end")
    c.chip(rl_x - 36, rl_y - 14, 72, 28, "类别 B", style="warm", font_size=12, mono=False, rx=14)

    c.arrow(r1_x + 16, r1_y + 16, rr_x - 10, rr_y - 16, color="muted", width=1.2)
    c.text(320, 206, "否", size=11, color="body", anchor="start")
    c.chip(rr_x - 36, rr_y - 14, 72, 28, "类别 C", style="sage", font_size=12, mono=False, rx=14)

    c.rule(404, 20, 404, 258, color="rule", width=0.8)

    # --- Right zone: 2D Axis-Aligned Partition ---
    c.text(432, 26, "几何等价：轴对齐的矩形切分", size=13.5, color="ink", bold=True)
    c.text(432, 44, "每次分裂等价于垂直于某坐标轴切一刀", size=11.5, color="muted")

    ox, oy = 456, 236
    pw, ph = 264, 166
    split_x = ox + pw * 0.50
    split_y = oy - ph * 0.40

    c.raw(f'<rect x="{ox}" y="{oy - ph}" width="{split_x - ox:.1f}" height="{ph}" fill="#e2edf2" fill-opacity="0.52"/>')
    c.raw(f'<rect x="{split_x:.1f}" y="{split_y:.1f}" width="{ox + pw - split_x:.1f}" height="{oy - split_y:.1f}" fill="#f8e8e2" fill-opacity="0.65"/>')
    c.raw(f'<rect x="{split_x:.1f}" y="{oy - ph}" width="{ox + pw - split_x:.1f}" height="{split_y - (oy - ph):.1f}" fill="#dff0eb" fill-opacity="0.62"/>')

    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.05)
    c.arrow(ox, oy, ox, oy - ph - 10, color="muted", width=1.05)
    c.math(ox + pw + 6, oy + 18, "x_1", size=12, color="muted", anchor="end")
    c.math(ox - 10, oy - ph - 4, "x_2", size=12, color="muted", anchor="end", baseline="central")

    c.raw(f'<line x1="{split_x:.1f}" y1="{oy - ph}" x2="{split_x:.1f}" y2="{oy}" stroke="{COLORS["accent"]}" stroke-width="2.0"/>')
    c.raw(f'<line x1="{split_x:.1f}" y1="{split_y:.1f}" x2="{ox + pw}" y2="{split_y:.1f}" stroke="{COLORS["ink"]}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    c.math(split_x, oy + 18, "0.5", size=11.5, color="accent", anchor="middle")
    c.math(ox + pw + 6, split_y, "0.4", size=11.5, color="body", anchor="start", baseline="central")

    for u, v in [(0.14, 0.24), (0.22, 0.72), (0.34, 0.48), (0.18, 0.50), (0.38, 0.82), (0.28, 0.18), (0.40, 0.30)]:
        c.raw(f'<rect x="{ox + u*pw - 4:.1f}" y="{oy - v*ph - 4:.1f}" width="8" height="8" rx="1.5" fill="{COLORS["accent"]}"/>')
    for u, v in [(0.62, 0.16), (0.76, 0.28), (0.86, 0.14), (0.68, 0.30), (0.88, 0.28)]:
        c.raw(f'<circle cx="{ox + u*pw:.1f}" cy="{oy - v*ph:.1f}" r="4.3" fill="{COLORS["warm"]}"/>')
    for u, v in [(0.60, 0.62), (0.74, 0.82), (0.86, 0.66), (0.66, 0.86), (0.82, 0.52), (0.90, 0.80)]:
        px, py = ox + u * pw, oy - v * ph
        c.raw(f'<polygon points="{px:.1f},{py-5:.1f} {px-4.8:.1f},{py+3.8:.1f} {px+4.8:.1f},{py+3.8:.1f}" fill="{COLORS["sage"]}"/>')

    c.math(ox + 22, oy - ph + 18, r"\mathrm{A}", size=12, color="accent")
    c.math(ox + pw - 16, oy - 12, r"\mathrm{B}", size=12, color="warm", anchor="end")
    c.math(ox + pw - 16, oy - ph + 18, r"\mathrm{C}", size=12, color="sage", anchor="end")

    return c.save(OUT_DIR / "ml-decision-tree-split.svg")


# =============================================================================
# 2. Bagging vs Boosting — 并行降方差 vs 串行降偏差
# =============================================================================
def make_bagging_vs_boosting() -> Path:
    c = Canvas(760, 320)

    c.text(20, 24, "Bagging：并行独立训练，投票抵消方差", size=13.5, color="ink", bold=True)
    c.text(20, 42, "各基模型彼此独立，靠 Bootstrap 采样制造差异，最后等权平均或投票", size=11.5, color="muted")

    # Source dataset D
    c.raw('<rect x="24" y="92" width="72" height="34" rx="6" fill="#efede8"/>')
    c.rich_line(60, 109, ["原始集", ("math", "D")], size=12, color="ink", anchor="middle", baseline="central")

    ys = [66, 109, 152]
    for idx, y in enumerate(ys, 1):
        c.arrow(98, 109, 156, y, color="muted", width=1.15)
        c.raw(f'<rect x="160" y="{y - 14}" width="106" height="28" rx="5" fill="#efede8"/>')
        c.rich_line(213, y, ["自助采样", ("math", f"D_{idx}")], size=11.5, color="ink", anchor="middle", baseline="central")
        c.arrow(268, y, 326, y, color="accent", width=1.15)
        c.raw(f'<rect x="330" y="{y - 14}" width="96" height="28" rx="5" fill="#e2edf2"/>')
        c.rich_line(378, y, ["基模型", ("math", f"h_{idx}")], size=12, color="accent", anchor="middle", bold=True, baseline="central")
        c.arrow(428, y, 492, 109, color="accent", width=1.15)

    c.chip(496, 90, 128, 38, "等权平均 / 投票", style="solid_accent", font_size=12, mono=False, rx=6)
    c.text(642, 102, "主攻：降方差", size=12, color="accent", bold=True, baseline="central")
    c.text(642, 119, "适合深树等高方差模型", size=10.5, color="muted", baseline="central")

    c.rule(20, 184, 740, 184, color="rule", width=0.9)

    c.text(20, 208, "Boosting：串行接力纠错，逐步压低偏差", size=13.5, color="ink", bold=True)
    c.text(20, 226, "每一轮放大前面分错样本的权重（或拟合残差），按表现加权汇总", size=11.5, color="muted")

    by = 270
    c.raw(f'<rect x="24" y="{by - 16}" width="86" height="32" rx="5" fill="#efede8"/>')
    c.rich_line(67, by, ["弱模型", ("math", "h_1")], size=12, color="ink", anchor="middle", baseline="central")
    c.arrow(112, by, 174, by, color="warm", width=1.4, label="聚焦错例", label_dy=-10)

    c.raw(f'<rect x="178" y="{by - 16}" width="86" height="32" rx="5" fill="#f8e8e2"/>')
    c.rich_line(221, by, ["弱模型", ("math", "h_2")], size=12, color="warm", anchor="middle", bold=True, baseline="central")
    c.arrow(266, by, 328, by, color="warm", width=1.4, label="继续纠错", label_dy=-10)

    c.raw(f'<rect x="332" y="{by - 16}" width="86" height="32" rx="5" fill="#f8e8e2"/>')
    c.rich_line(375, by, ["弱模型", ("math", "h_3")], size=12, color="warm", anchor="middle", bold=True, baseline="central")
    c.arrow(420, by, 492, by, color="sage", width=1.4, label="加权叠加", label_dy=-10)

    c.math_chip(496, by - 19, 128, 38, r"\sum_t \alpha_t h_t(x)", style="solid_sage", font_size=13, rx=6)
    c.text(642, by - 7, "主攻：降偏差", size=12, color="sage", bold=True, baseline="central")
    c.text(642, by + 10, "适合树桩等浅层弱模型", size=10.5, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-bagging-vs-boosting.svg")


# =============================================================================
# 3. Boosting — AdaBoost 闭环训练机制
# =============================================================================
def make_adaboost_loop() -> Path:
    c = Canvas(760, 336)

    # --- Right zone (Static accumulator & alpha curve) ---
    sx, sy, sw, sh = 520, 18, 224, 300
    c.raw(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="#f3f0ea"/>')

    tx = sx + 18
    c.text(tx, 46, "集成分类器累加", size=12.5, color="ink", bold=True)
    c.rule(tx, 58, sx + sw - 18, 58, color="#dfd9ce", width=0.8)

    c.math(tx, 84, r"H(x) = \mathrm{sign}\!\left(\sum_t \alpha_t h_t(x)\right)", size=11.5, color="sage", baseline="central")
    c.text(tx, 112, "每轮追加弱分类器及其话语权", size=11, color="muted")

    c.rule(tx, 134, sx + sw - 18, 134, color="#dfd9ce", width=0.8)
    c.rich_line(tx, 158, ["话语权", ("math", r"\alpha_t"), "随错误率", ("math", r"\epsilon_t"), "变化"], size=11.8, color="ink", bold=True)

    gx, gy = tx + 24, 268
    gw, gh = 156, 84
    c.arrow(gx, gy, gx + gw + 6, gy, color="muted", width=1.0)
    c.arrow(gx, gy, gx, gy - gh - 6, color="muted", width=1.0)
    c.math(gx + gw, gy + 16, r"\epsilon_t = 0.5", size=10.5, color="muted", anchor="end")
    c.math(gx + 2, gy + 16, "0", size=10.5, color="muted")
    c.math(gx - 6, gy - gh, r"\alpha_t", size=11.5, color="muted", anchor="end", baseline="central")

    pts = []
    for i in range(45):
        eps = 0.05 + 0.45 * (i / 44)
        alpha = 0.5 * math.log((1.0 - eps) / eps)
        pts.append((gx + (eps / 0.5) * gw, gy - min(1.0, alpha / 1.6) * gh))
    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["sage"]}" stroke-width="2.0" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{gx + gw:.1f}" cy="{gy:.1f}" r="3.5" fill="{COLORS["warm"]}"/>')
    c.rich_line(gx + 68, gy - 54, ["越准 →", ("math", r"\alpha_t"), "越大"], size=10.5, color="sage", bold=True)
    c.rich_line(tx, 302, ["错误率达 0.5（等同乱猜）时", ("math", r"\alpha_t = 0")], size=10.5, color="muted")

    # --- Left zone: Macro closed loop ---
    c.text(20, 26, "AdaBoost 迭代闭环", size=13.5, color="ink", bold=True)
    c.rich_line(
        20, 44,
        ["初始样本等权", ("math", r"D_1 = 1/n"), "，每转一圈产出", ("math", r"(h_t, \alpha_t)"), "并更新权重"],
        size=11.5, color="muted", gap=1.5,
    )

    lx, ly, lw, lh = 86, 68, 370, 244
    c.raw(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" '
        f'fill="#f6f4ef" fill-opacity="0.65" stroke="#d5cfc4" stroke-width="1.1" stroke-dasharray="5 4"/>'
    )

    c.raw(
        f'<path d="M {lx} 266 L 62 266 L 62 110 L {lx - 4} 110" '
        f'fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" marker-end="url(#arr-accent)"/>'
    )
    c.text(32, 180, "重复", size=11, color="accent", anchor="middle", bold=True, baseline="central")
    c.rich_line(32, 198, [("math", "T"), "轮"], size=11, color="accent", anchor="middle", bold=True, baseline="central")

    # Step 1
    c.rich_line(lx + 16, 96, ["① 在样本权重", ("math", "D_t"), "下训练弱分类器", ("math", "h_t")], size=12, color="ink", bold=True)
    c.text(lx + 32, 116, "样本点越大权重越高，迫使模型优先把它们分对", size=11, color="muted")

    dot_y = 140
    for dx, r, col in [(134, 4.0, "accent"), (158, 4.0, "accent"), (186, 7.5, "warm"), (216, 4.0, "sage"), (242, 4.0, "sage"), (272, 7.2, "warm")]:
        c.raw(f'<circle cx="{dx}" cy="{dot_y}" r="{r}" fill="{COLORS[col]}"/>')
    c.text(294, dot_y, "← 上轮分错样本被放大", size=10.5, color="warm", baseline="central")

    c.arrow(lx + 184, 152, lx + 184, 174, color="muted", width=1.2)

    # Step 2 (true fraction!)
    c.rich_line(
        lx + 16, 196,
        ["② 算加权错误率", ("math", r"\epsilon_t"), "与话语权", ("math", r"\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}")],
        size=12, color="ink", bold=True,
    )
    c.arrow(lx + lw, 192, sx - 6, 192, color="sage", width=1.6, label="写入", label_dy=-10)

    c.arrow(lx + 184, 212, lx + 184, 234, color="muted", width=1.2)

    # Step 3
    c.rich_line(
        lx + 16, 256,
        ["③ 更新权重", ("math", r"D_{t+1}(i) \propto D_t(i)\,e^{-\alpha_t y_i h_t(x_i)}")],
        size=12, color="ink", bold=True,
    )
    c.rich_line(
        lx + 32, 282,
        ["分对权重", ("math", r"\times e^{-\alpha_t}"), "（缩小）  |  分错权重", ("math", r"\times e^{+\alpha_t}"), "（放大）"],
        size=10.8, color="body", gap=1.5,
    )

    return c.save(OUT_DIR / "ml-adaboost-loop.svg")


# =============================================================================
# 4. 神经网络 — 感知机 AND vs XOR 困境 & 隐藏层破局
# =============================================================================
def make_perceptron_xor() -> Path:
    c = Canvas(760, 256)

    def draw_truth_square(ox: float, oy: float, size: float, pts: list[tuple[int, int, str]], title: str, sub: str) -> None:
        c.text(ox - 10, 26, title, size=13, color="ink", bold=True)
        c.text(ox - 10, 44, sub, size=11, color="muted")
        c.arrow(ox, oy, ox + size + 16, oy, color="muted", width=1.0)
        c.arrow(ox, oy, ox, oy - size - 16, color="muted", width=1.0)
        c.math(ox + size + 14, oy + 16, "x_1", size=11.5, color="muted", anchor="end")
        c.math(ox - 8, oy - size - 12, "x_2", size=11.5, color="muted", anchor="end", baseline="central")

        for u, v, col in pts:
            px, py = ox + u * size, oy - v * size
            if col == "sage":
                c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{COLORS["sage"]}"/>')
            else:
                c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#ffffff" stroke="{COLORS["accent"]}" stroke-width="2.2"/>')

    p1x, p1y, sz = 48, 198, 108
    draw_truth_square(
        p1x, p1y, sz,
        [(0, 0, "accent"), (1, 0, "accent"), (0, 1, "accent"), (1, 1, "sage")],
        "AND：一条直线可分",
        "单个感知机即可完美解决",
    )
    c.raw(f'<line x1="{p1x + sz*0.35:.1f}" y1="{p1y - sz - 10:.1f}" x2="{p1x + sz + 10:.1f}" y2="{p1y - sz*0.35:.1f}" stroke="{COLORS["sage"]}" stroke-width="2.0"/>')
    c.text(p1x + sz / 2, 238, "实心 = 1，空心 = 0", size=10.5, color="muted", anchor="middle")

    c.rule(224, 20, 224, 240, color="rule", width=0.8)

    p2x, p2y = 278, 198
    draw_truth_square(
        p2x, p2y, sz,
        [(0, 0, "accent"), (1, 1, "accent"), (1, 0, "sage"), (0, 1, "sage")],
        "XOR：单条直线无解",
        "对角同类，任何直线都切不开",
    )
    c.raw(f'<line x1="{p2x - 8:.1f}" y1="{p2y - sz*0.72:.1f}" x2="{p2x + sz + 12:.1f}" y2="{p2y - sz*0.28:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    c.text(p2x + sz / 2, 238, "线性不可分", size=11, color="warm", anchor="middle", bold=True)

    c.arrow(434, 146, 488, 146, color="sage", width=1.8, label="隐藏层变换", label_dy=-10)

    p3x, p3y = 532, 198
    c.text(p3x - 16, 26, "隐藏层折空间：再次线性可分", size=13, color="ink", bold=True)
    c.rich_line(p3x - 16, 44, ["用", ("math", r"h_1 = \mathrm{OR},\, h_2 = \mathrm{NAND}"), "重映射坐标"], size=11, color="muted", gap=1.5)
    c.arrow(p3x, p3y, p3x + sz + 16, p3y, color="muted", width=1.0)
    c.arrow(p3x, p3y, p3x, p3y - sz - 16, color="muted", width=1.0)
    c.math(p3x + sz + 16, p3y + 20, r"h_1\;(\mathrm{OR})", size=11, color="muted", anchor="end")
    c.math(p3x - 8, p3y - sz - 12, "h_2", size=11.5, color="muted", anchor="end", baseline="central")

    for u, v, col, lbl in [
        (0, 1, "accent", "(0,0)"),
        (1, 0, "accent", "(1,1)"),
        (1, 1, "sage", "(1,0),(0,1)"),
    ]:
        px, py = p3x + u * sz, p3y - v * sz
        if col == "sage":
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7.2" fill="{COLORS["sage"]}"/>')
            c.math(px + 10, py - 2, lbl, size=10.5, color="sage", baseline="central")
        else:
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#ffffff" stroke="{COLORS["accent"]}" stroke-width="2.2"/>')
            dx = 12 if u == 0 else -12
            anc = "start" if u == 0 else "end"
            c.math(px + dx, py - 14, lbl, size=10.5, color="muted", anchor=anc)

    c.raw(f'<line x1="{p3x + sz*0.35:.1f}" y1="{p3y - sz - 10:.1f}" x2="{p3x + sz + 12:.1f}" y2="{p3y - sz*0.35:.1f}" stroke="{COLORS["sage"]}" stroke-width="2.0"/>')
    c.text(p3x + sz / 2 + 8, 238, "两层网络即可表达任意布尔函数", size=11, color="sage", anchor="middle", bold=True)

    return c.save(OUT_DIR / "ml-perceptron-xor.svg")


# =============================================================================
# 5. 神经网络 — 激活函数对比 (Sigmoid vs Tanh vs ReLU)
# =============================================================================
def make_activations() -> Path:
    c = Canvas(760, 232)

    def draw_act(cx: float, title: str, tex: str, note: str, fn, y_range: tuple[float, float], color: str) -> None:
        ox = cx - 96
        oy = 174
        pw, ph = 192, 92
        ymin, ymax = y_range

        c.text(cx, 24, title, size=13, color="ink", anchor="middle", bold=True)
        c.math(cx, 48, tex, size=12, color="muted", anchor="middle", baseline="central")

        zx = ox + pw / 2
        zy = oy - ((0.0 - ymin) / (ymax - ymin)) * ph
        c.arrow(ox, zy, ox + pw + 6, zy, color="rule", width=1.0)
        c.arrow(zx, oy + 6, zx, oy - ph - 8, color="rule", width=1.0)

        pts = []
        for i in range(65):
            z = -4.0 + 8.0 * (i / 64)
            y = fn(z)
            pts.append((ox + ((z + 4.0) / 8.0) * pw, oy - ((y - ymin) / (ymax - ymin)) * ph))
        c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS[color]}" stroke-width="2.2" stroke-linecap="round"/>')

        c.text(cx, 214, note, size=11, color="body", anchor="middle")

    draw_act(128, "Sigmoid", r"\sigma(z) = \frac{1}{1 + e^{-z}}", "两端饱和 → 深层易梯度消失", lambda z: 1.0 / (1.0 + math.exp(-z)), (-0.15, 1.15), "warm")
    c.rule(254, 20, 254, 220, color="rule", width=0.8)
    draw_act(380, "Tanh", r"\tanh(z) = 2\sigma(2z) - 1", "零中心化，但两端仍会饱和", math.tanh, (-1.2, 1.2), "accent")
    c.rule(506, 20, 506, 220, color="rule", width=0.8)
    draw_act(632, "ReLU（现代默认）", r"\mathrm{ReLU}(z) = \max(0, z)", "正半轴斜率恒为 1，大幅缓解梯度消失", lambda z: max(0.0, z), (-0.6, 4.2), "sage")

    return c.save(OUT_DIR / "ml-activations.svg")


# =============================================================================
# 6. 神经网络 — 前向传播与反向传播双向数据流
# =============================================================================
def make_mlp_backprop() -> Path:
    c = Canvas(760, 286)

    c.text(20, 24, "前向传播算预测，反向传播按链式法则逐层回传梯度", size=13.5, color="ink", bold=True)
    c.text(20, 42, "反向扫一遍即可复用前向缓存的激活值，一次求出所有层的参数梯度", size=11.5, color="muted")

    # Macro top banner arrow: Forward
    c.arrow(56, 80, 686, 80, color="accent", width=1.6)
    c.rich_line(
        371, 68,
        ["前向传播（Forward）：逐层计算", ("math", r"z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)},\; a^{(l)} = g(z^{(l)})")],
        size=11.5, color="accent", anchor="middle",
    )

    col_x = [82, 244, 422, 578, 696]
    col_labels = [
        ["输入", ("math", "x")],
        ["隐藏层 1"],
        ["隐藏层 2"],
        ["输出", ("math", r"\hat{y}")],
        ["损失", ("math", "L")],
    ]
    node_ys = [[132, 170], [114, 152, 190], [114, 152, 190], [152], [152]]

    for l_idx in range(3):
        x1, x2 = col_x[l_idx], col_x[l_idx + 1]
        for y1 in node_ys[l_idx]:
            for y2 in node_ys[l_idx + 1]:
                c.raw(f'<line x1="{x1 + 11}" y1="{y1}" x2="{x2 - 11}" y2="{y2}" stroke="#d6d1c8" stroke-width="1.0"/>')

    c.arrow(col_x[3] + 16, 152, col_x[4] - 36, 152, color="accent", width=1.5)

    for l_idx, (x, ys) in enumerate(zip(col_x, node_ys)):
        if l_idx == 4:
            c.math_chip(x - 32, 135, 64, 34, r"L(\hat{y}, y)", style="warm", font_size=12.5, rx=6)
        else:
            fill = "#e2edf2" if l_idx in (0, 3) else "#efede8"
            stroke = COLORS["accent"] if l_idx in (0, 3) else "#c9c4ba"
            for y in ys:
                c.raw(f'<circle cx="{x}" cy="{y}" r="11" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        c.rich_line(x, 212, col_labels[l_idx], size=11.5, color="ink" if l_idx in (0, 4) else "body", anchor="middle", bold=(l_idx in (0, 4)))

    c.math(163, 100, r"W^{(1)}, b^{(1)}", size=11, color="muted", anchor="middle")
    c.math(333, 100, r"W^{(2)}, b^{(2)}", size=11, color="muted", anchor="middle")
    c.math(500, 100, r"W^{(3)}, b^{(3)}", size=11, color="muted", anchor="middle")

    # Macro bottom banner arrow: Backward
    c.arrow(686, 244, 56, 244, color="warm", width=1.7)
    c.rich_line(
        371, 232,
        ["反向传播（Backward）：回传误差信号", ("math", r"\delta^{(l)} = \big(W^{(l+1)T}\delta^{(l+1)}\big) \odot g'(z^{(l)})")],
        size=11.5, color="warm", anchor="middle",
    )

    c.rich_line(
        380, 270,
        ["每层顺手算出参数梯度：", ("math", r"\dfrac{\partial L}{\partial W^{(l)}} = \delta^{(l)} a^{(l-1)T},\quad \dfrac{\partial L}{\partial b^{(l)}} = \delta^{(l)}")],
        size=11.5, color="warm", anchor="middle", bold=True,
    )

    return c.save(OUT_DIR / "ml-mlp-backprop.svg")


def main() -> None:
    for fn in [
        make_decision_tree_split,
        make_bagging_vs_boosting,
        make_adaboost_loop,
        make_perceptron_xor,
        make_activations,
        make_mlp_backprop,
    ]:
        out = fn()
        print(f"Generated: {out.relative_to(DIAGRAMS_ROOT.parent)}")


if __name__ == "__main__":
    main()
