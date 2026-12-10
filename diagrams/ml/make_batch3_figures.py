"""Generate open-canvas editorial SVG diagrams for Machine Learning Batch 3 notes (K-Means & PCA, with true LaTeX)."""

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
# 1. K-Means — 交替优化闭环 & 聚类收敛示意
# =============================================================================
def make_kmeans_loop() -> Path:
    c = Canvas(760, 294)

    # --- Left zone: Macro closed loop ---
    c.text(20, 26, "K-Means 交替优化闭环", size=13.5, color="ink", bold=True)
    c.rich_line(20, 44, ["随机选定", ("math", "K"), "个初始质心后，交替执行两步直到质心不再移动"], size=11.5, color="muted")

    lx, ly, lw, lh = 84, 68, 344, 200
    c.raw(
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" '
        f'fill="#f6f4ef" fill-opacity="0.65" stroke="#d5cfc4" stroke-width="1.1" stroke-dasharray="5 4"/>'
    )
    c.raw(
        f'<path d="M {lx} 224 L 60 224 L 60 112 L {lx - 4} 112" '
        f'fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" marker-end="url(#arr-accent)"/>'
    )
    c.text(30, 158, "重复至", size=10.5, color="accent", anchor="middle", bold=True, baseline="central")
    c.text(30, 174, "收敛", size=10.5, color="accent", anchor="middle", bold=True, baseline="central")

    # Step 1: Assignment
    c.text(lx + 16, 98, "① 样本分配：每个点归入最近的质心", size=12, color="ink", bold=True)
    c.math(lx + 36, 128, r"c^{(i)} = \arg\min_j \|x^{(i)} - \mu_j\|^2", size=12.5, color="accent")

    c.arrow(lx + 172, 144, lx + 172, 170, color="muted", width=1.2)

    # Step 2: Update
    c.text(lx + 16, 192, "② 质心更新：移到所属簇样本的几何中心", size=12, color="ink", bold=True)
    c.math(lx + 36, 228, r"\mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x^{(i)}", size=12.5, color="sage")
    c.text(lx + 36, 256, "两步各自单调压低总平方距离 J，必然在有限步收敛", size=10.5, color="muted")

    # Divider
    c.rule(454, 20, 454, 276, color="rule", width=0.8)

    # --- Right zone: Converged clusters & Voronoi partitions ---
    c.text(478, 26, "收敛结果：紧凑的凸形区域划分", size=13.5, color="ink", bold=True)
    c.text(478, 44, "每个簇由距离对应质心最近的全部点组成", size=11.5, color="muted")

    # Soft Voronoi-like dashed dividing rays meeting at center (610, 172)
    vx, vy = 610, 172
    c.rule(vx, vy, 594, 70, color="rule", width=1.2, dashed=True)
    c.rule(vx, vy, 488, 248, color="rule", width=1.2, dashed=True)
    c.rule(vx, vy, 738, 224, color="rule", width=1.2, dashed=True)

    # 3 clusters
    clusters = [
        ("accent", (536, 126), [(-22, -16), (-8, -26), (14, -18), (-28, 6), (-6, 12), (18, 8), (4, -4), (-14, 22)], r"\mu_1"),
        ("sage", (678, 128), [(-18, -18), (6, -24), (26, -10), (-12, 10), (12, 14), (28, 6), (-2, -4), (16, -20)], r"\mu_2"),
        ("warm", (612, 232), [(-26, -6), (-8, -16), (16, -12), (-18, 16), (8, 18), (28, 8), (0, 2), (-32, 12)], r"\mu_3"),
    ]
    for col, (mx, my), offsets, label in clusters:
        fill = COLORS[col]
        # Quiet cluster halo
        c.raw(f'<circle cx="{mx}" cy="{my}" r="42" fill="{fill}" fill-opacity="0.09"/>')
        for dx, dy in offsets:
            c.raw(f'<circle cx="{mx + dx}" cy="{my + dy}" r="3.8" fill="{fill}" fill-opacity="0.72"/>')
        # Centroid cross / ringed star
        c.raw(f'<circle cx="{mx}" cy="{my}" r="6.8" fill="#ffffff" stroke="{fill}" stroke-width="2.0"/>')
        c.raw(f'<circle cx="{mx}" cy="{my}" r="2.8" fill="{fill}"/>')
        c.math(mx + 12, my - 10, label, size=12, color=col)

    return c.save(OUT_DIR / "ml-kmeans-loop.svg")


# =============================================================================
# 2. K-Means — 肘部法则 & 球形假设的边界局限
# =============================================================================
def make_kmeans_elbow() -> Path:
    c = Canvas(760, 266)

    # --- Left panel: Elbow Method ---
    c.text(20, 26, "肘部法则：权衡聚类数与紧凑度", size=13.5, color="ink", bold=True)
    c.rich_line(20, 44, ["增大", ("math", "K"), "总能让失真", ("math", "J"), "继续下降，寻找收益骤减的拐点"], size=11.5, color="muted")

    ox, oy = 52, 210
    pw, ph = 290, 130
    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.05)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.05)
    c.rich_line(ox + pw / 2, oy + 36, ["聚类数", ("math", "K")], size=11.5, color="muted", anchor="middle")
    c.math(ox - 10, oy - ph - 2, "J", size=12, color="muted", anchor="end", baseline="central")

    ks = [1, 2, 3, 4, 5, 6, 7]
    js = [0.92, 0.50, 0.22, 0.16, 0.125, 0.10, 0.085]
    pts = [(ox + (k / 7.5) * pw, oy - j * ph) for k, j in zip(ks, js)]

    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="2.1" stroke-linecap="round"/>')
    for k, (px, py) in zip(ks, pts):
        is_elbow = k == 3
        col = COLORS["warm"] if is_elbow else COLORS["accent"]
        r = 5.2 if is_elbow else 3.4
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        c.math(px, oy + 14, str(k), size=10.5, color="warm" if is_elbow else "muted", anchor="middle")

    ex, ey = pts[2]
    c.rule(ex, ey + 6, ex, oy, color="warm", width=1.0, dashed=True)
    c.rich_line(ex + 14, ey - 16, ["肘部拐点", ("math", "K = 3")], size=11.5, color="warm", bold=True)
    c.text(ex + 14, ey - 1, "再增 K 下降趋缓", size=10.5, color="muted")

    c.rule(396, 20, 396, 240, color="rule", width=0.8)

    # --- Right panel: Non-convex failure case (concentric rings) ---
    c.text(424, 26, "几何局限：隐含凸球形簇假设", size=13.5, color="ink", bold=True)
    c.text(424, 44, "K-Means 只按欧氏距离直线切分，面对环状数据会从中间硬劈", size=11.5, color="muted")

    rcx, rcy = 582, 152
    # Vertical hard cut line produced by K-Means (K=2)
    c.rule(rcx, 76, rcx, 224, color="warm", width=1.6, dashed=True)

    # Outer ring split wrongly into left (accent) and right (sage)
    for i in range(16):
        a = i * (2 * math.pi / 16) + 0.12
        px = rcx + 58 * math.cos(a)
        py = rcy + 52 * math.sin(a)
        col = COLORS["accent"] if px < rcx else COLORS["sage"]
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{col}"/>')
    # Inner ring ALSO split wrongly into left and right
    for i in range(10):
        a = i * (2 * math.pi / 10) + 0.2
        px = rcx + 22 * math.cos(a)
        py = rcy + 20 * math.sin(a)
        col = COLORS["accent"] if px < rcx else COLORS["sage"]
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{col}"/>')

    # Two misplaced centroids
    for mx, col, lbl in [(rcx - 36, "accent", r"\mu_1"), (rcx + 36, "sage", r"\mu_2")]:
        c.raw(f'<circle cx="{mx}" cy="{rcy}" r="6.0" fill="#ffffff" stroke="{COLORS[col]}" stroke-width="2.0"/>')
        c.raw(f'<circle cx="{mx}" cy="{rcy}" r="2.4" fill="{COLORS[col]}"/>')

    c.text(rcx, 236, "左右硬切把同心两圈都劈开（此类结构需谱聚类或 DBSCAN）", size=10.8, color="warm", anchor="middle", bold=True)

    return c.save(OUT_DIR / "ml-kmeans-elbow.svg")


# =============================================================================
# 3. PCA — 最大方差 <=> 最小重构误差（勾股定理几何直觉）
# =============================================================================
def make_pca_geometry() -> Path:
    c = Canvas(760, 286)

    # --- Left panel: 2D centered data + PC1/PC2 + Pythagorean triangle ---
    c.text(20, 26, "几何直觉：最大方差与最小重构误差等价", size=13.5, color="ink", bold=True)
    c.text(20, 44, "中心化后每个点到原点距离固定，投影越长则垂线残差越短", size=11.5, color="muted")

    cx, cy = 204.0, 166.0
    ang = math.radians(-26)
    ux, uy = math.cos(ang), math.sin(ang)     # PC1 unit vector
    vx, vy = -uy, ux                          # PC2 unit vector (pointing down-right)

    # Faint axes through origin
    c.rule(cx - 156, cy, cx + 162, cy, color="rule", width=0.8)
    c.rule(cx, cy + 92, cx, cy - 92, color="rule", width=0.8)

    # PC1 line across the data cloud
    c.raw(
        f'<line x1="{cx - 148 * ux:.1f}" y1="{cy - 148 * uy:.1f}" '
        f'x2="{cx + 150 * ux:.1f}" y2="{cy + 150 * uy:.1f}" '
        f'stroke="{COLORS["sage"]}" stroke-width="2.0" stroke-linecap="round"/>'
    )
    # PC1 & PC2 unit arrows from origin
    c.arrow(cx, cy, cx + 148 * ux, cy + 148 * uy, color="sage", width=2.2)
    c.arrow(cx, cy, cx - 50 * vx, cy - 50 * vy, color="muted", width=1.5)
    c.rich_line(cx + 150 * ux + 10, cy + 150 * uy - 12, ["主成分", ("math", "u_1")], size=11.5, color="sage", anchor="middle", bold=True)
    c.math(cx - 56 * vx - 10, cy - 56 * vy - 2, "u_2", size=11.5, color="muted", anchor="end", baseline="central")

    # Centered elliptical scatter points in (pc1, pc2) local coords
    raw_pts = [
        (-112, -16), (-86, 18), (-64, -22), (-42, 12), (-18, -14),
        (16, 20), (44, -18), (68, 16), (78, -36), (118, 12),
        (-96, 4), (32, -6), (-26, 24), (96, 8),
    ]
    focal_idx = 8  # (78, -36): clean upper-right point for Pythagorean right triangle!
    for idx, (s1, s2) in enumerate(raw_pts):
        px = cx + s1 * ux + s2 * vx
        py = cy + s1 * uy + s2 * vy
        proj_x = cx + s1 * ux
        proj_y = cy + s1 * uy
        if idx == focal_idx:
            # Highlight right triangle: O -> x, O -> proj, proj -> x
            c.raw(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="{COLORS["ink"]}" stroke-width="1.6"/>')
            c.raw(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{proj_x:.1f}" y2="{proj_y:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.8" stroke-dasharray="3 2"/>')
            # Right angle marker at (proj_x, proj_y)
            ra = 9.0
            p_a = (proj_x - ra * ux, proj_y - ra * uy)
            p_b = (proj_x - ra * ux - ra * vx, proj_y - ra * uy - ra * vy)
            p_c = (proj_x - ra * vx, proj_y - ra * vy)
            c.raw(f'<path d="{_path_from_points([p_a, p_b, p_c])}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.15"/>')
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="{COLORS["ink"]}" stroke="#ffffff" stroke-width="1.2"/>')
            c.raw(f'<circle cx="{proj_x:.1f}" cy="{proj_y:.1f}" r="3.6" fill="{COLORS["sage"]}"/>')
            c.math(px - 8, py - 8, "x^{(i)}", size=11.5, color="ink", anchor="end")
            c.math((px + proj_x) / 2 + 12, (py + proj_y) / 2 - 4, "e^{(i)}", size=11.5, color="warm", baseline="central")
        else:
            c.raw(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{proj_x:.1f}" y2="{proj_y:.1f}" stroke="#d4cec4" stroke-width="0.9"/>')
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{COLORS["accent"]}" fill-opacity="0.78"/>')

    c.raw(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{COLORS["ink"]}"/>')
    c.math(cx - 10, cy + 14, "O", size=11, color="muted", anchor="end")

    # Pythagorean identity caption cleanly at bottom-left
    c.rich_line(
        204, 266,
        ["勾股定理：", ("math", r"\|x^{(i)}\|^2 = \|z^{(i)}\|^2 + \|e^{(i)}\|^2", "ink"), "（左端恒定）"],
        size=11.2, color="body", anchor="middle", gap=1.5,
    )

    c.rule(414, 20, 414, 272, color="rule", width=0.8)

    # --- Right panel: Dimension reduction & reconstruction flow ---
    sx, sy, sw, sh = 442, 68, 298, 198
    c.text(442, 26, "投影降维与近似重构", size=13.5, color="ink", bold=True)
    c.rich_line(442, 44, ["保留前", ("math", "k"), "个主成分构成正交矩阵", ("math", "U_k")], size=11.5, color="muted")

    c.raw(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="#f3f0ea"/>')
    tx = sx + 20

    # Step 1: Compress
    c.text(tx, sy + 28, "① 投影压缩（保留最大方差）", size=12, color="ink", bold=True)
    c.math(tx + 18, sy + 56, r"z^{(i)} = U_k^T x^{(i)} \in \mathbb{R}^k", size=12.5, color="sage")

    # Visual 1D projected line
    ly = sy + 88
    c.rule(tx + 16, ly, sx + sw - 26, ly, color="sage", width=1.6)
    for offset in [-96, -74, -52, -30, -10, 14, 38, 60, 82, 102]:
        c.raw(f'<circle cx="{sx + sw / 2 + offset:.1f}" cy="{ly}" r="3.6" fill="{COLORS["sage"]}"/>')

    c.rule(tx, sy + 112, sx + sw - 20, sy + 112, color="#dfd9ce", width=0.8)

    # Step 2: Reconstruct
    c.text(tx, sy + 136, "② 线性重构（最小化垂直残差）", size=12, color="ink", bold=True)
    c.math(tx + 18, sy + 164, r"\hat{x}^{(i)} = U_k z^{(i)} = U_k U_k^T x^{(i)} \in \mathbb{R}^d", size=12, color="accent")
    c.text(tx + 18, sy + 186, "舍弃的只是次要正交方向上的细微波动", size=10.8, color="muted")

    return c.save(OUT_DIR / "ml-pca-geometry.svg")


def main() -> None:
    for fn in [make_kmeans_loop, make_kmeans_elbow, make_pca_geometry]:
        out = fn()
        print(f"Generated: {out.relative_to(DIAGRAMS_ROOT.parent)}")


if __name__ == "__main__":
    main()
