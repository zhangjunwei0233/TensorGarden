"""Generate open-canvas editorial SVG diagrams for Machine Learning Batch 1 notes (with true LaTeX math)."""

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
# 1. 监督学习基本模式 — 超额风险分解 & 偏差-方差权衡
# =============================================================================
def make_error_decomposition() -> Path:
    c = Canvas(760, 276)

    # --- Left zone: Excess Risk Decomposition ---
    c.text(20, 26, "超额风险的三项分解", size=13.5, color="ink", bold=True)
    c.text(20, 44, "实际模型与理论最优之间的差距从哪来", size=11.5, color="muted")

    bar_x = 116
    bar_w = 18
    y_bot = 238
    y_approx = 176
    y_gen = 114
    y_opt = 78

    milestones = [
        (y_bot, ["理论最优", ("math", r"f^*")], "ink", True),
        (y_approx, ["模型空间最优"], "body", False),
        (y_gen, ["有限样本最优"], "body", False),
        (y_opt, ["实际训练模型"], "ink", True),
    ]
    for y, parts, col, is_b in milestones:
        c.rule(bar_x - 8, y, bar_x + bar_w + 18, y, color="rule", width=0.85, dashed=(y not in (y_bot, y_opt)))
        c.rich_line(bar_x - 14, y, parts, size=11.5, color=col, anchor="end", bold=is_b, baseline="central")

    segments = [
        (y_approx, y_bot - y_approx, "#e9c5b8", COLORS["warm"], "近似误差（偏差）", "模型表达力不足 → 换更复杂模型"),
        (y_gen, y_approx - y_gen, "#c9dde8", COLORS["accent"], "泛化误差（方差）", "样本有限易过拟合 → 增数据 / 正则化"),
        (y_opt, y_gen - y_opt, "#cde4dd", COLORS["sage"], "优化误差", "求解不充分 → 调优化器 / 增步数"),
    ]
    for sy, sh, fill, text_col, title, tip in segments:
        c.raw(f'<rect x="{bar_x}" y="{sy + 2}" width="{bar_w}" height="{sh - 4}" rx="3" fill="{fill}"/>')
        mid_y = sy + sh / 2
        c.text(bar_x + bar_w + 16, mid_y - 7, title, size=12.5, color=text_col, bold=True, baseline="central")
        c.text(bar_x + bar_w + 16, mid_y + 10, tip, size=11, color="muted", baseline="central")

    c.rule(396, 20, 396, 256, color="rule", width=0.8)

    # --- Right zone: Bias-Variance Tradeoff U-curve ---
    ox, oy = 444, 234
    pw, ph = 286, 160
    c.text(424, 26, "偏差–方差权衡", size=13.5, color="ink", bold=True)
    c.text(424, 44, "模型复杂度升高时，两项误差此消彼长", size=11.5, color="muted")

    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.1)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.1)
    c.text(ox + pw + 6, oy + 18, "模型复杂度", size=11.5, color="muted", anchor="end")
    c.text(ox - 8, oy - ph - 2, "误差", size=11.5, color="muted", anchor="end", baseline="central")

    bias_pts, var_pts, total_pts = [], [], []
    best_u, best_tot = 0.0, 999.0
    for i in range(60):
        u = 0.06 + 0.88 * (i / 59)
        bias2 = 0.78 * math.exp(-3.6 * u) + 0.05
        var = 0.04 + 0.72 * (u ** 2.6)
        tot = bias2 + var + 0.08
        if tot < best_tot:
            best_tot = tot
            best_u = u
        x = ox + u * pw
        bias_pts.append((x, oy - min(0.95, bias2) * ph))
        var_pts.append((x, oy - min(0.95, var) * ph))
        total_pts.append((x, oy - min(0.98, tot) * ph))

    best_x = ox + best_u * pw
    best_y = oy - best_tot * ph
    c.raw(f'<rect x="{best_x - 16:.1f}" y="{oy - ph:.1f}" width="32" height="{ph:.1f}" fill="#dff0eb" fill-opacity="0.55"/>')
    c.rule(best_x, oy - ph + 4, best_x, oy, color="sage", width=1.0, dashed=True)

    c.raw(f'<path d="{_path_from_points(bias_pts)}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    c.raw(f'<path d="{_path_from_points(var_pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    c.raw(f'<path d="{_path_from_points(total_pts)}" fill="none" stroke="{COLORS["ink"]}" stroke-width="2.2" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{best_x:.1f}" cy="{best_y:.1f}" r="4.2" fill="{COLORS["sage"]}" stroke="#ffffff" stroke-width="1.5"/>')

    c.text(ox + 18, oy - ph + 16, "欠拟合", size=11, color="warm", bold=True)
    c.text(ox + pw - 10, oy - ph + 16, "过拟合", size=11, color="accent", anchor="end", bold=True)
    c.text(best_x, best_y - 16, "最佳平衡", size=11.5, color="sage", anchor="middle", bold=True)

    c.rich_line(ox + 22, bias_pts[6][1] + 16, ["偏差", ("math", r"^2")], size=11, color="warm", gap=0.5)
    c.text(ox + pw - 36, var_pts[-6][1] + 18, "方差", size=11, color="accent")
    c.text(ox + pw - 52, total_pts[-14][1] - 16, "总风险", size=11.5, color="ink", anchor="end", bold=True)

    return c.save(OUT_DIR / "ml-error-decomposition.svg")


# =============================================================================
# 2. 监督学习基本模式 — 三种数据集划分策略
# =============================================================================
def make_data_splitting() -> Path:
    c = Canvas(760, 270)

    c.raw('<rect x="520" y="14" width="12" height="10" rx="2" fill="#e8e5de"/>')
    c.text(537, 19, "训练集", size=11, color="body", baseline="central")
    c.raw('<rect x="594" y="14" width="12" height="10" rx="2" fill="#cde4dd"/>')
    c.text(611, 19, "验证集", size=11, color="sage", bold=True, baseline="central")

    bar_x = 152
    bar_w = 328

    # Row 1: Hold-out
    y1 = 44
    c.text(18, y1 + 14, "留出法", size=13.5, color="ink", bold=True, baseline="central")
    c.text(18, y1 + 31, "Hold-out", size=11, color="muted", mono=True, baseline="central")

    train_w = bar_w * 0.78
    val_w = bar_w - train_w - 4
    c.raw(f'<rect x="{bar_x}" y="{y1 + 5}" width="{train_w:.1f}" height="24" rx="4" fill="#e8e5de"/>')
    c.text(bar_x + train_w / 2, y1 + 17, "训练集 (~80%)", size=11.5, color="body", anchor="middle", baseline="central")
    c.raw(f'<rect x="{bar_x + train_w + 4:.1f}" y="{y1 + 5}" width="{val_w:.1f}" height="24" rx="4" fill="#cde4dd"/>')
    c.text(bar_x + train_w + 4 + val_w / 2, y1 + 17, "验证", size=11.5, color="sage", anchor="middle", bold=True, baseline="central")

    c.text(508, y1 + 17, "一次划分，开销最低；结果受切分波动影响", size=12, color="body", baseline="central")
    c.rule(18, 92, 742, 92, width=0.75)

    # Row 2: K-Fold CV
    y2 = 108
    c.text(18, y2 + 22, "K 折交叉验证", size=13.5, color="ink", bold=True, baseline="central")
    c.text(18, y2 + 39, "K-Fold CV", size=11, color="muted", mono=True, baseline="central")

    k = 4
    gap = 4
    fold_w = (bar_w - gap * (k - 1)) / k
    for row in range(k):
        ry = y2 + row * 16
        for col in range(k):
            fx = bar_x + col * (fold_w + gap)
            is_val = col == row
            fill = "#cde4dd" if is_val else "#e8e5de"
            c.raw(f'<rect x="{fx:.1f}" y="{ry:.1f}" width="{fold_w:.1f}" height="12" rx="2.5" fill="{fill}"/>')
        c.text(bar_x - 10, ry + 6, f"第{row + 1}轮", size=10, color="muted", anchor="end", baseline="central")

    c.text(508, y2 + 22, "每份数据轮流当验证集，取 K 轮均值", size=12, color="body", baseline="central")
    c.text(508, y2 + 40, "评估最稳定，是模型选择默认方案", size=11.5, color="sage", bold=True, baseline="central")
    c.rule(18, 184, 742, 184, width=0.75)

    # Row 3: Bootstrap
    y3 = 200
    c.text(18, y3 + 16, "自助法", size=13.5, color="ink", bold=True, baseline="central")
    c.text(18, y3 + 33, "Bootstrap", size=11, color="muted", mono=True, baseline="central")

    c.token_row(
        bar_x,
        y3 + 4,
        [("1", "plain"), ("2", "accent"), ("2", "accent"), ("4", "plain"), ("6", "accent"), ("6", "accent")],
        height=26,
        gap=4,
        min_width=26,
        pad_x=6,
        font_size=12,
    )
    c.rich_line(bar_x + 88, y3 + 44, ["有放回抽", ("math", "n"), "次（约含 63.2% 原样本）"], size=10.5, color="muted", anchor="middle")

    oob_x = bar_x + 214
    c.token_row(
        oob_x,
        y3 + 4,
        [("3", "sage"), ("5", "sage")],
        height=26,
        gap=5,
        min_width=28,
        pad_x=7,
        font_size=12,
    )
    c.text(oob_x + 30, y3 + 44, "未抽中 OOB (~36.8%)", size=10.5, color="sage", anchor="middle", bold=True)

    c.text(508, y3 + 16, "小样本时保留训练集规模", size=12, color="body", baseline="central")
    c.text(508, y3 + 34, "也是 Bagging / 随机森林的核心采样方式", size=11.5, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-data-splitting.svg")


# =============================================================================
# 3. 监督学习基本模式 — 分类得分分布、阈值移动与 ROC
# =============================================================================
def make_classification_eval() -> Path:
    c = Canvas(760, 290)

    c.rich_line(20, 26, ["得分分布与分类阈值", ("math", "t")], size=13.5, color="ink", bold=True)
    c.text(20, 44, "移动同一条阈值线，同时决定混淆矩阵四块面积", size=11.5, color="muted")

    ox, oy = 32, 224
    pw, ph = 376, 136
    c.arrow(ox, oy, ox + pw + 8, oy, color="muted", width=1.05)
    c.math(ox + 2, oy + 16, "0.0", size=10.5, color="muted")
    c.math(ox + pw - 2, oy + 16, "1.0", size=10.5, color="muted", anchor="end")
    c.rich_line(ox + pw / 2, oy + 16, ["模型预测为正例的得分", ("math", "s")], size=11.5, color="muted", anchor="middle")

    def gauss(u: float, mu: float, sigma: float) -> float:
        return math.exp(-0.5 * ((u - mu) / sigma) ** 2)

    t_u = 0.48
    neg_pts, pos_pts, fp_poly, fn_poly, tp_poly, tn_poly = [], [], [], [], [], []
    steps = 120
    for i in range(steps + 1):
        u = i / steps
        x = ox + u * pw
        yn = oy - gauss(u, 0.34, 0.145) * (ph * 0.86)
        yp = oy - gauss(u, 0.66, 0.145) * (ph * 0.86)
        neg_pts.append((x, yn))
        pos_pts.append((x, yp))
        if u <= t_u:
            tn_poly.append((x, yn))
            fn_poly.append((x, yp))
        if u >= t_u:
            fp_poly.append((x, yn))
            tp_poly.append((x, yp))

    c.raw(f'<path d="{_path_from_points([(ox, oy)] + tn_poly + [(tn_poly[-1][0], oy)], close=True)}" fill="#e6e4de" fill-opacity="0.7"/>')
    c.raw(f'<path d="{_path_from_points([(tp_poly[0][0], oy)] + tp_poly + [(ox + pw, oy)], close=True)}" fill="#cde4dd" fill-opacity="0.72"/>')
    c.raw(f'<path d="{_path_from_points([(ox, oy)] + fn_poly + [(fn_poly[-1][0], oy)], close=True)}" fill="#f3d2c5" fill-opacity="0.82"/>')
    c.raw(f'<path d="{_path_from_points([(fp_poly[0][0], oy)] + fp_poly + [(ox + pw, oy)], close=True)}" fill="#c8dce8" fill-opacity="0.82"/>')

    c.raw(f'<path d="{_path_from_points(neg_pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.8"/>')
    c.raw(f'<path d="{_path_from_points(pos_pts)}" fill="none" stroke="{COLORS["sage"]}" stroke-width="1.8"/>')

    tx = ox + t_u * pw
    c.rule(tx, oy - ph - 8, tx, oy + 4, color="warm", width=1.8, dashed=True)
    c.rich_line(tx, oy - ph - 16, ["阈值", ("math", "t")], size=12, color="warm", anchor="middle", bold=True)

    c.text(ox + 0.28 * pw, oy - ph * 0.90, "真实负例", size=11.5, color="accent", anchor="middle", bold=True)
    c.text(ox + 0.72 * pw, oy - ph * 0.90, "真实正例", size=11.5, color="sage", anchor="middle", bold=True)

    c.math(ox + 0.25 * pw, oy - 34, r"\mathrm{TN}", size=12, color="body", anchor="middle")
    c.math(ox + 0.75 * pw, oy - 34, r"\mathrm{TP}", size=12, color="sage", anchor="middle")
    c.math(tx - 24, oy - 16, r"\mathrm{FN}", size=11, color="warm", anchor="middle")
    c.math(tx + 24, oy - 16, r"\mathrm{FP}", size=11, color="accent", anchor="middle")

    c.rich_line(
        ox + pw / 2, 268,
        ["← 调低", ("math", "t"), "：漏报减少 (Recall↑)  |  调高", ("math", "t"), "：误报减少 (Precision↑) →"],
        size=10.8, color="muted", anchor="middle", gap=1.5,
    )

    c.rule(440, 20, 440, 272, color="rule", width=0.8)

    # --- Right panel: ROC & AUROC ---
    c.text(468, 26, "滑动阈值描出 ROC 曲线", size=13.5, color="ink", bold=True)
    c.text(468, 44, "曲线下面积 AUROC 越大，排序能力越强", size=11.5, color="muted")

    rx, ry = 508, 224
    rw, rh = 196, 152
    c.arrow(rx, ry, rx + rw + 10, ry, color="muted", width=1.05)
    c.arrow(rx, ry, rx, ry - rh - 8, color="muted", width=1.05)
    c.rich_line(rx + rw / 2, ry + 20, ["假阳性率", ("math", r"\mathrm{FPR}")], size=11.5, color="muted", anchor="middle")
    c.math(rx - 10, ry - rh / 2, r"\mathrm{TPR}", size=11.5, color="muted", anchor="end", baseline="central")
    c.text(rx - 10, ry - rh / 2 + 15, "(Recall)", size=10, color="muted", anchor="end", mono=True, baseline="central")

    c.rule(rx, ry, rx + rw, ry - rh, color="rule", width=1.1, dashed=True)
    c.text(rx + rw - 6, ry - rh * 0.42, "随机猜测 (0.5)", size=10.5, color="muted", anchor="end")

    roc_pts = []
    dot_pt = (rx, ry)
    for i in range(60):
        fpr = i / 59
        tpr = fpr ** 0.24
        px = rx + fpr * rw
        py = ry - tpr * rh
        roc_pts.append((px, py))
        if abs(fpr - 0.16) < 0.015:
            dot_pt = (px, py)

    c.raw(f'<path d="{_path_from_points([(rx, ry)] + roc_pts + [(rx + rw, ry)], close=True)}" fill="#dff0eb" fill-opacity="0.58"/>')
    c.raw(f'<path d="{_path_from_points(roc_pts)}" fill="none" stroke="{COLORS["sage"]}" stroke-width="2.2" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{dot_pt[0]:.1f}" cy="{dot_pt[1]:.1f}" r="4.5" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
    c.rich_line(dot_pt[0] + 10, dot_pt[1] - 4, ["当前阈值", ("math", "t")], size=11, color="warm", bold=True, baseline="central")
    c.math(rx + rw * 0.46, ry - rh * 0.24, r"\mathrm{AUROC}", size=13, color="sage", anchor="middle")

    c.text(rx + rw / 2, 268, "正负极度不平衡时，PR 曲线比 ROC 更敏感", size=11, color="muted", anchor="middle")

    return c.save(OUT_DIR / "ml-classification-eval.svg")


# =============================================================================
# 4. 线性回归 — 残差平方和 & 正交投影几何本质
# =============================================================================
def make_linreg_geometry() -> Path:
    c = Canvas(760, 268)

    c.text(20, 26, "数据视角：最小化纵向残差平方和", size=13.5, color="ink", bold=True)
    c.text(20, 44, "寻找直线，使预测值与真实值的偏差平方总和最小", size=11.5, color="muted")

    ox, oy = 42, 232
    pw, ph = 290, 154
    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.05)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.05)
    c.rich_line(ox + pw + 6, oy + 16, ["特征", ("math", "x")], size=11.5, color="muted", anchor="end")
    c.math(ox - 8, oy - ph - 2, "y", size=12.5, color="muted", anchor="end", baseline="central")

    def line_y(u: float) -> float:
        return oy - (0.16 + 0.72 * u) * ph

    x_start, x_end = ox + 12, ox + pw - 10
    c.raw(
        f'<line x1="{x_start:.1f}" y1="{line_y(12/pw):.1f}" x2="{x_end:.1f}" y2="{line_y((pw-10)/pw):.1f}" '
        f'stroke="{COLORS["accent"]}" stroke-width="2.1" stroke-linecap="round"/>'
    )

    samples = [
        (0.12, 0.34), (0.24, 0.24), (0.36, 0.56), (0.49, 0.40),
        (0.62, 0.76), (0.75, 0.57), (0.87, 0.89),
    ]
    for idx, (u, v) in enumerate(samples):
        sx = ox + u * pw
        sy = oy - v * ph
        ly = line_y(u)
        c.raw(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{sx:.1f}" y2="{ly:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.6" stroke-dasharray="3 2"/>')
        c.raw(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4" fill="{COLORS["ink"]}"/>')
        if idx == 4:
            c.rich_line(sx - 8, (sy + ly) / 2 - 4, ["残差", ("math", "e_i")], size=11.5, color="warm", anchor="end", bold=True, baseline="central")

    c.math(x_end, oy - 32, r"\hat{y} = w x + b", size=13, color="accent", anchor="end")

    c.rule(380, 20, 380, 250, color="rule", width=0.8)

    # --- Right panel: Column space orthogonal projection ---
    c.text(406, 26, "几何视角：正交投影到特征列空间", size=13.5, color="ink", bold=True)
    c.rich_line(406, 44, ["残差向量", ("math", "e"), "垂直于特征平面时，距离最短"], size=11.5, color="muted")

    plane = [(422, 224), (636, 224), (722, 152), (508, 152)]
    c.raw(f'<path d="{_path_from_points(plane, close=True)}" fill="#f0ede6"/>')
    c.math(686, 166, r"\mathrm{Col}(X)", size=12, color="muted", anchor="end")

    orig = (474, 206)
    yhat = (604, 184)
    ytgt = (604, 86)

    c.arrow(orig[0], orig[1], ytgt[0], ytgt[1], color="ink", width=1.9)
    c.arrow(orig[0], orig[1], yhat[0], yhat[1], color="accent", width=2.0)
    c.rule(yhat[0], yhat[1], ytgt[0], ytgt[1], color="warm", width=1.8, dashed=True)

    c.raw(
        f'<path d="M {yhat[0] - 11:.1f} {yhat[1] + 2:.1f} L {yhat[0] - 11:.1f} {yhat[1] - 10:.1f} '
        f'L {yhat[0]:.1f} {yhat[1] - 12:.1f}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.2"/>'
    )

    c.raw(f'<circle cx="{orig[0]}" cy="{orig[1]}" r="3" fill="{COLORS["muted"]}"/>')
    c.math(orig[0] - 12, orig[1] + 4, "O", size=11.5, color="muted", anchor="end")
    c.rich_line(516, 130, ["目标", ("math", "y")], size=12, color="ink", anchor="end", bold=True)
    c.rich_line(550, 208, ["预测", ("math", r"\hat{y} = X\theta^*")], size=12, color="accent", bold=True)
    c.rich_line(616, 126, ["残差", ("math", r"e = y - X\theta^*")], size=11.5, color="warm", bold=True)
    c.rich_line(616, 146, ["满足", ("math", r"X^T e = 0")], size=11.5, color="sage", bold=True)

    c.rich_line(
        572, 248,
        ["正交条件直接导出正规方程：", ("math", r"\theta^* = (X^T X)^{-1} X^T y", "ink")],
        size=11.5, color="body", anchor="middle",
    )

    return c.save(OUT_DIR / "ml-linreg-geometry.svg")


# =============================================================================
# 5. 线性回归 — L2 (圆形) vs L1 (菱形) 正则化几何直觉
# =============================================================================
def make_regularization_l1_l2() -> Path:
    c = Canvas(760, 282)

    def draw_panel(cx: float, cy: float, is_l1: bool, title: str, sub_parts: list, note: str) -> None:
        left_x = cx - 155
        c.text(left_x, 26, title, size=13.5, color="ink", bold=True)
        c.rich_line(left_x, 44, sub_parts, size=11.5, color="muted")

        ax_len = 110
        c.arrow(cx - ax_len + 16, cy, cx + ax_len, cy, color="muted", width=1.0)
        c.arrow(cx, cy + 72, cx, cy - 102, color="muted", width=1.0)
        c.math(cx + ax_len - 2, cy + 18, r"\theta_1", size=12.5, color="muted", anchor="end")
        c.math(cx - 10, cy - 96, r"\theta_2", size=12.5, color="muted", anchor="end")

        r = 52
        if is_l1:
            pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
            c.raw(f'<path d="{_path_from_points(pts, close=True)}" fill="#f6e4dc" fill-opacity="0.82" stroke="{COLORS["warm"]}" stroke-width="1.6"/>')
        else:
            c.raw(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="#dff0eb" fill-opacity="0.78" stroke="{COLORS["sage"]}" stroke-width="1.6"/>')

        ols_x, ols_y = cx + 66, cy - 78
        if is_l1:
            for scale, opac in [(0.34, 0.45), (0.66, 0.6), (1.0, 0.95)]:
                rx, ry = 67 * scale, 32 * scale
                c.raw(
                    f'<ellipse cx="{ols_x:.1f}" cy="{ols_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                    f'transform="rotate(-22 {ols_x:.1f} {ols_y:.1f})" fill="none" '
                    f'stroke="{COLORS["accent"]}" stroke-width="{1.6 if scale == 1.0 else 1.0}" stroke-opacity="{opac}"/>'
                )
            tx, ty = cx, cy - r
            c.raw(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
            c.rich_line(tx - 12, ty - 10, [("math", r"\theta_1 = 0"), "（稀疏）"], size=11.5, color="warm", anchor="end", bold=True, gap=1.0)
        else:
            ang = math.radians(52)
            tx = cx + r * math.cos(ang)
            ty = cy - r * math.sin(ang)
            for scale, opac in [(0.36, 0.45), (0.68, 0.6), (1.0, 0.95)]:
                rx, ry = 54 * scale, 34 * scale
                c.raw(
                    f'<ellipse cx="{ols_x:.1f}" cy="{ols_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                    f'transform="rotate(-30 {ols_x:.1f} {ols_y:.1f})" fill="none" '
                    f'stroke="{COLORS["accent"]}" stroke-width="{1.6 if scale == 1.0 else 1.0}" stroke-opacity="{opac}"/>'
                )
            c.raw(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{COLORS["sage"]}" stroke="#ffffff" stroke-width="1.5"/>')
            c.text(tx + 16, ty + 16, "非零缩小解", size=11.5, color="sage", bold=True)

        c.raw(f'<circle cx="{ols_x:.1f}" cy="{ols_y:.1f}" r="3.4" fill="{COLORS["ink"]}"/>')
        c.math(ols_x + 7, ols_y, r"\hat{\theta}", size=12.5, color="ink", baseline="central")
        c.text(ols_x + 48, ols_y + 42, "无约束解等高线", size=10.5, color="muted", anchor="middle")

        c.text(cx, 266, note, size=11.5, color="body", anchor="middle")

    draw_panel(
        186, 166, is_l1=False,
        title="L2 正则化（岭回归）",
        sub_parts=["约束域为光滑圆形", ("math", r"\theta_1^2 + \theta_2^2 \le t")],
        note="切点通常不在坐标轴上 → 整体平滑压小权重",
    )
    c.rule(380, 20, 380, 264, color="rule", width=0.8)
    draw_panel(
        566, 166, is_l1=True,
        title="L1 正则化（Lasso）",
        sub_parts=["约束域为带尖角的菱形", ("math", r"|\theta_1| + |\theta_2| \le t")],
        note="等高线极易先碰坐标轴顶点 → 自动特征选择",
    )

    return c.save(OUT_DIR / "ml-regularization-l1-l2.svg")


# =============================================================================
# 6. 逻辑回归 — Sigmoid 概率映射 & Softmax 多分类
# =============================================================================
def make_logistic_sigmoid_multiclass() -> Path:
    c = Canvas(760, 262)

    c.text(20, 26, "二分类：Sigmoid 把线性打分压成概率", size=13.5, color="ink", bold=True)
    c.rich_line(20, 44, [("math", r"z = w^T x + b"), "越正越接近 1，越负越接近 0"], size=11.5, color="muted")

    ox, oy = 46, 218
    pw, ph = 312, 134
    cx = ox + pw / 2

    c.arrow(ox, oy, ox + pw + 8, oy, color="muted", width=1.05)
    c.arrow(cx, oy + 6, cx, oy - ph - 12, color="muted", width=1.05)
    c.math(ox + pw + 4, oy + 18, r"z = w^T x + b", size=11.5, color="muted", anchor="end")
    c.math(cx + 8, oy - ph - 8, r"\sigma(z)", size=12, color="muted", baseline="central")

    c.rule(ox + 6, oy - ph, ox + pw - 6, oy - ph, color="rule", width=0.85, dashed=True)
    c.rule(ox + 6, oy - ph / 2, ox + pw - 6, oy - ph / 2, color="rule", width=0.85, dashed=True)
    c.math(ox + 4, oy - ph, "1.0", size=10.5, color="muted", baseline="central")
    c.math(ox + 4, oy - ph / 2 - 9, "0.5", size=10.5, color="muted", baseline="central")
    c.math(ox + 4, oy - 8, "0.0", size=10.5, color="muted", baseline="central")

    pts = []
    for i in range(80):
        z = -6.0 + 12.0 * (i / 79)
        p = 1.0 / (1.0 + math.exp(-z))
        pts.append((ox + ((z + 6.0) / 12.0) * pw, oy - p * ph))
    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="2.3" stroke-linecap="round"/>')

    by = oy - ph / 2
    c.raw(f'<circle cx="{cx:.1f}" cy="{by:.1f}" r="4.6" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
    c.rich_line(cx + 12, by + 16, ["决策边界", ("math", "z = 0")], size=11.5, color="warm", bold=True)

    c.rich_line(ox + 72, oy - 24, ["预测", ("math", "y = 0")], size=11, color="muted", anchor="middle")
    c.rich_line(ox + pw - 52, oy - ph + 32, ["预测", ("math", "y = 1")], size=11, color="sage", anchor="middle", bold=True)

    c.rule(396, 20, 396, 246, color="rule", width=0.8)

    # --- Right panel: Softmax multiclass flow ---
    c.text(422, 26, "多分类：Softmax 一步输出概率分布", size=13.5, color="ink", bold=True)
    c.text(422, 44, "对每个类别的线性打分做指数归一化，总和恒为 1", size=11.5, color="muted")

    lx = 428
    c.rich_line(lx + 48, 78, ["线性打分", ("math", r"z = Wx + b")], size=11.5, color="body", anchor="middle", bold=True)
    logits = [("猫", "2.4", "plain"), ("狗", "0.8", "plain"), ("鸟", "-0.5", "plain")]
    for i, (cls, val, st) in enumerate(logits):
        ry = 98 + i * 38
        c.text(lx + 18, ry + 13, cls, size=12, color="muted", anchor="end", baseline="central")
        c.chip(lx + 26, ry, 58, 26, val, style=st, font_size=12.5)

    c.arrow(522, 149, 578, 149, color="accent", width=1.6, label="Softmax", label_dy=-10, label_mono=True)

    rx = 594
    c.text(rx + 68, 78, "类别概率分布", size=11.5, color="ink", anchor="middle", bold=True)
    probs = [("猫", 0.79, "0.79", "sage", True), ("狗", 0.16, "0.16", "muted", False), ("鸟", 0.05, "0.05", "muted", False)]
    for i, (cls, val, vtxt, col, hi) in enumerate(probs):
        ry = 101 + i * 38
        c.bar(rx, ry, label_w=24, max_bar_w=88, height=20, value=val, max_value=1.0, label=cls, value_text=vtxt, color=col, highlight=hi, mono_label=False)

    c.text(586, 232, "训练时只最大化真实类别的对数概率（交叉熵损失）", size=11.5, color="muted", anchor="middle")

    return c.save(OUT_DIR / "ml-logistic-sigmoid-multiclass.svg")


# =============================================================================
# 7. 支持向量机 — 最大间隔、支持向量与软间隔松弛
# =============================================================================
def make_svm_margin() -> Path:
    c = Canvas(760, 304)

    c.text(20, 26, "最大间隔超平面、支持向量与软间隔", size=13.5, color="ink", bold=True)
    c.text(20, 44, "边界只由贴在间隔边上的少数支持向量决定；软间隔允许极少数噪声点越界", size=11.5, color="muted")

    cx, cy = 258.0, 184.0
    ang = math.radians(-38)
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx
    half_margin = 44.0

    def line_seg(offset_n: float, t_min: float = -120, t_max: float = 120) -> tuple[float, float, float, float]:
        return (
            cx + offset_n * nx + t_min * dx,
            cy + offset_n * ny + t_min * dy,
            cx + offset_n * nx + t_max * dx,
            cy + offset_n * ny + t_max * dy,
        )

    p1x, p1y, p2x, p2y = line_seg(-half_margin)
    m1x, m1y, m2x, m2y = line_seg(+half_margin)
    c.raw(f'<path d="{_path_from_points([(p1x, p1y), (p2x, p2y), (m2x, m2y), (m1x, m1y)], close=True)}" fill="#f2efe9" fill-opacity="0.85"/>')

    c.raw(f'<line x1="{p1x:.1f}" y1="{p1y:.1f}" x2="{p2x:.1f}" y2="{p2y:.1f}" stroke="{COLORS["sage"]}" stroke-width="1.3" stroke-dasharray="4.5 3.5"/>')
    c.raw(f'<line x1="{m1x:.1f}" y1="{m1y:.1f}" x2="{m2x:.1f}" y2="{m2y:.1f}" stroke="{COLORS["accent"]}" stroke-width="1.3" stroke-dasharray="4.5 3.5"/>')

    h1x, h1y, h2x, h2y = line_seg(0.0, -132, 132)
    c.raw(f'<line x1="{h1x:.1f}" y1="{h1y:.1f}" x2="{h2x:.1f}" y2="{h2y:.1f}" stroke="{COLORS["ink"]}" stroke-width="2.2" stroke-linecap="round"/>')

    def pt(t: float, s: float) -> tuple[float, float]:
        return cx + t * dx + s * nx, cy + t * dy + s * ny

    for t, s in [(-84, -80), (-42, -92), (10, -72), (56, -82), (-18, -66), (80, -64)]:
        px, py = pt(t, s)
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" fill="{COLORS["sage"]}"/>')
    for t, s in [(-58, -half_margin), (34, -half_margin)]:
        px, py = pt(t, s)
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8.2" fill="none" stroke="{COLORS["sage"]}" stroke-width="1.4"/>')
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" fill="{COLORS["sage"]}"/>')

    for t, s in [(-72, 78), (-16, 86), (34, 70), (76, 82), (48, 92), (-44, 64)]:
        px, py = pt(t, s)
        c.raw(f'<rect x="{px - 4.3:.1f}" y="{py - 4.3:.1f}" width="8.6" height="8.6" rx="1.6" fill="{COLORS["accent"]}"/>')
    for t, s in [(8, half_margin)]:
        px, py = pt(t, s)
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="8.5" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.4"/>')
        c.raw(f'<rect x="{px - 4.3:.1f}" y="{py - 4.3:.1f}" width="8.6" height="8.6" rx="1.6" fill="{COLORS["accent"]}"/>')

    vx, vy = pt(-10, -10)
    vx0, vy0 = pt(-10, -half_margin)
    c.raw(f'<line x1="{vx0:.1f}" y1="{vy0:.1f}" x2="{vx:.1f}" y2="{vy:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.7" stroke-dasharray="3 2"/>')
    c.raw(f'<circle cx="{vx:.1f}" cy="{vy:.1f}" r="5.0" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.3"/>')
    c.math(vx - 4, vy - 30, r"\xi_i > 0", size=12, color="warm", baseline="central")

    ax1, ay1 = pt(-95, -half_margin + 3)
    ax2, ay2 = pt(-95, half_margin - 3)
    c.raw(
        f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" '
        f'stroke="{COLORS["ink"]}" stroke-width="1.4" marker-start="url(#arr-ink)" marker-end="url(#arr-ink)"/>'
    )
    amx, amy = pt(-108, 6)
    c.rich_line(amx - 10, amy + 30, ["总间隔", ("math", r"= \dfrac{2}{\|w\|}")], size=11.5, color="ink", anchor="end", bold=True, baseline="central")

    c.math(p2x + 8, p2y - 4, r"w^T x + b = +1", size=11.5, color="sage", baseline="central")
    c.math(h2x + 8, h2y - 2, r"w^T x + b = 0", size=11.5, color="ink", baseline="central")
    c.math(m2x + 8, m2y + 4, r"w^T x + b = -1", size=11.5, color="accent", baseline="central")

    # Right legend panel
    rx, ry, rw, rh = 524, 82, 220, 194
    c.raw(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f3f0ea"/>')
    tx = rx + 18
    c.text(tx, ry + 26, "图例与核心关系", size=12, color="ink", bold=True)
    c.rule(tx, ry + 38, rx + rw - 18, ry + 38, color="#dfd9ce", width=0.8)

    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 62}" r="7" fill="none" stroke="{COLORS["sage"]}" stroke-width="1.3"/>')
    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 62}" r="3.6" fill="{COLORS["sage"]}"/>')
    c.rich_line(tx + 24, ry + 57, ["支持向量 (", ("math", r"\alpha_i > 0"), ")"], size=11.5, color="ink", bold=True, baseline="central", gap=1.0)
    c.text(tx + 24, ry + 74, "决定超平面，其余点可删", size=10.5, color="muted", baseline="central")

    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 110}" r="4.5" fill="{COLORS["warm"]}"/>')
    c.rich_line(tx + 24, ry + 105, ["软间隔松弛 (", ("math", r"\xi_i > 0"), ")"], size=11.5, color="warm", bold=True, baseline="central", gap=1.0)
    c.text(tx + 24, ry + 122, "容忍越界，防止被噪点带偏", size=10.5, color="muted", baseline="central")

    c.rule(tx, ry + 142, rx + rw - 18, ry + 142, color="#dfd9ce", width=0.8)
    c.rich_line(tx, ry + 162, ["最大间隔", ("math", r"\iff \min \frac{1}{2}\|w\|^2")], size=11.2, color="accent", bold=True, baseline="central")
    c.rich_line(tx, ry + 182, [("math", r"+ C\sum \xi_i", "body"), "权衡间隔与容错"], size=10.5, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-svm-margin.svg")


# =============================================================================
# 8. 支持向量机 — 核技巧升维直觉
# =============================================================================
def make_svm_kernel_trick() -> Path:
    c = Canvas(760, 266)

    c.text(20, 26, "原始低维空间（线性不可分）", size=13.5, color="ink", bold=True)
    c.text(20, 44, "二维平面上任何直线都切不开内外两圈", size=11.5, color="muted")

    lcx, lcy = 148, 162
    c.arrow(lcx - 94, lcy, lcx + 96, lcy, color="rule", width=1.0)
    c.arrow(lcx, lcy + 80, lcx, lcy - 86, color="rule", width=1.0)
    c.math(lcx + 92, lcy + 16, "x_1", size=11.5, color="muted", anchor="end")
    c.math(lcx + 8, lcy - 80, "x_2", size=11.5, color="muted")

    c.raw(f'<line x1="{lcx - 82}" y1="{lcy - 54}" x2="{lcx + 82}" y2="{lcy + 58}" stroke="{COLORS["muted"]}" stroke-width="1.2" stroke-dasharray="4 3"/>')

    outer_angles = [i * (2 * math.pi / 12) + 0.15 for i in range(12)]
    for idx, a in enumerate(outer_angles):
        rad = 62 + (5 if idx % 2 == 0 else -4)
        px, py = lcx + rad * math.cos(a), lcy + rad * math.sin(a)
        c.raw(f'<rect x="{px - 4:.1f}" y="{py - 4:.1f}" width="8" height="8" rx="1.5" fill="{COLORS["accent"]}"/>')

    for dx, dy in [(-16, -12), (14, -16), (20, 8), (-18, 16), (2, 22), (-4, -2), (10, -2)]:
        c.raw(f'<circle cx="{lcx + dx:.1f}" cy="{lcy + dy:.1f}" r="4.5" fill="{COLORS["warm"]}"/>')

    # Center bridge
    c.arrow(276, 156, 392, 156, color="sage", width=1.9, curve=-24)
    c.rich_line(334, 124, ["非线性映射", ("math", r"\phi(x)")], size=12, color="sage", anchor="middle", bold=True)
    c.rich_line(334, 176, ["核函数", ("math", r"K(x, x')")], size=11.5, color="ink", anchor="middle", bold=True)
    c.text(334, 195, "直接算高维内积，无需显式升维", size=10.5, color="muted", anchor="middle")

    # Right panel: 3D lifted paraboloid
    c.text(432, 26, "高维特征空间（线性可分）", size=13.5, color="ink", bold=True)
    c.rich_line(432, 44, ["补上第三维", ("math", r"z = x_1^2 + x_2^2"), "，外圈被整体抬高"], size=11.5, color="muted", gap=1.5)

    rcx, rbase = 584, 228
    c.arrow(rcx, rbase + 6, rcx, 72, color="rule", width=1.0)
    c.math(rcx + 8, 78, r"z = x_1^2 + x_2^2", size=11.5, color="muted")

    c.raw(f'<path d="M {rcx - 108} 106 Q {rcx} 312 {rcx + 108} 106" fill="none" stroke="{COLORS["rule"]}" stroke-width="1.1" stroke-dasharray="3 3"/>')

    for dx, py in [(-26, 204), (-10, 214), (8, 218), (24, 206), (0, 200), (-16, 194), (16, 194)]:
        c.raw(f'<circle cx="{rcx + dx:.1f}" cy="{py:.1f}" r="4.5" fill="{COLORS["warm"]}"/>')

    plane = [(rcx - 118, 174), (rcx + 78, 174), (rcx + 124, 140), (rcx - 72, 140)]
    c.raw(f'<path d="{_path_from_points(plane, close=True)}" fill="#cde4dd" fill-opacity="0.65" stroke="{COLORS["sage"]}" stroke-width="1.4"/>')
    c.text(rcx + 76, 165, "线性超平面", size=11.5, color="sage", anchor="end", bold=True)

    for idx, a in enumerate(outer_angles):
        px = rcx + 88 * math.cos(a)
        py = 112 + 20 * math.sin(a) + (3 if idx % 2 == 0 else -3)
        c.raw(f'<rect x="{px - 4:.1f}" y="{py - 4:.1f}" width="8" height="8" rx="1.5" fill="{COLORS["accent"]}"/>')

    return c.save(OUT_DIR / "ml-svm-kernel-trick.svg")


def main() -> None:
    for fn in [
        make_error_decomposition,
        make_data_splitting,
        make_classification_eval,
        make_linreg_geometry,
        make_regularization_l1_l2,
        make_logistic_sigmoid_multiclass,
        make_svm_margin,
        make_svm_kernel_trick,
    ]:
        out = fn()
        print(f"Generated: {out.relative_to(DIAGRAMS_ROOT.parent)}")


if __name__ == "__main__":
    main()
