"""Generate English open-canvas editorial SVG diagrams for Machine Learning notes (all 17 figures with true LaTeX math)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

DIAGRAMS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIAGRAMS_ROOT))

from lg_svg import Canvas, COLORS  # noqa: E402

OUT_DIR = DIAGRAMS_ROOT.parent / "content" / "Machine-Learning" / "assets"


def _path_from_points(points: list[tuple[float, float]], close: bool = False) -> str:
    parts = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
    for x, y in points[1:]:
        parts.append(f"L {x:.1f} {y:.1f}")
    if close:
        parts.append("Z")
    return " ".join(parts)


# 1. Error Decomposition & Bias-Variance Tradeoff
def make_error_decomposition() -> Path:
    c = Canvas(760, 276)

    c.text(20, 26, "Excess Risk Decomposition", size=13.5, color="ink", bold=True)
    c.text(20, 44, "Where the gap from theoretical optimum comes from", size=11.5, color="muted")

    bar_x, bar_w = 116, 18
    y_bot, y_approx, y_gen, y_opt = 238, 176, 114, 78

    milestones = [
        (y_bot, ["Bayes opt.", ("math", r"f^*")], "ink", True),
        (y_approx, ["Best in", ("math", r"\mathcal{F}")], "body", False),
        (y_gen, ["ERM opt."], "body", False),
        (y_opt, ["Trained", ("math", r"\hat{f}")], "ink", True),
    ]
    for y, parts, col, is_b in milestones:
        c.rule(bar_x - 8, y, bar_x + bar_w + 18, y, color="rule", width=0.85, dashed=(y not in (y_bot, y_opt)))
        c.rich_line(bar_x - 14, y, parts, size=11.2, color=col, anchor="end", bold=is_b, baseline="central")

    segments = [
        (y_approx, y_bot - y_approx, "#e9c5b8", COLORS["warm"], "Approximation (Bias)", "Weak hypothesis class → richer model"),
        (y_gen, y_approx - y_gen, "#c9dde8", COLORS["accent"], "Generalization (Variance)", "Finite noisy sample → more data / reg."),
        (y_opt, y_gen - y_opt, "#cde4dd", COLORS["sage"], "Optimization Error", "Incomplete solve → tune optimizer / steps"),
    ]
    for sy, sh, fill, text_col, title, tip in segments:
        c.raw(f'<rect x="{bar_x}" y="{sy + 2}" width="{bar_w}" height="{sh - 4}" rx="3" fill="{fill}"/>')
        mid_y = sy + sh / 2
        c.text(bar_x + bar_w + 16, mid_y - 7, title, size=12, color=text_col, bold=True, baseline="central")
        c.text(bar_x + bar_w + 16, mid_y + 10, tip, size=10.5, color="muted", baseline="central")

    c.rule(396, 20, 396, 256, color="rule", width=0.8)

    ox, oy, pw, ph = 444, 234, 286, 160
    c.text(424, 26, "Bias–Variance Tradeoff", size=13.5, color="ink", bold=True)
    c.text(424, 44, "Rising complexity trades bias for variance", size=11.5, color="muted")

    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.1)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.1)
    c.text(ox + pw + 6, oy + 18, "Model complexity", size=11, color="muted", anchor="end")
    c.text(ox - 8, oy - ph - 2, "Error", size=11, color="muted", anchor="end", baseline="central")

    bias_pts, var_pts, total_pts = [], [], []
    best_u, best_tot = 0.0, 999.0
    for i in range(60):
        u = 0.06 + 0.88 * (i / 59)
        bias2 = 0.78 * math.exp(-3.6 * u) + 0.05
        var = 0.04 + 0.72 * (u ** 2.6)
        tot = bias2 + var + 0.08
        if tot < best_tot:
            best_tot, best_u = tot, u
        x = ox + u * pw
        bias_pts.append((x, oy - min(0.95, bias2) * ph))
        var_pts.append((x, oy - min(0.95, var) * ph))
        total_pts.append((x, oy - min(0.98, tot) * ph))

    best_x, best_y = ox + best_u * pw, oy - best_tot * ph
    c.raw(f'<rect x="{best_x - 16:.1f}" y="{oy - ph:.1f}" width="32" height="{ph:.1f}" fill="#dff0eb" fill-opacity="0.55"/>')
    c.rule(best_x, oy - ph + 4, best_x, oy, color="sage", width=1.0, dashed=True)

    c.raw(f'<path d="{_path_from_points(bias_pts)}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    c.raw(f'<path d="{_path_from_points(var_pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" stroke-dasharray="4 3"/>')
    c.raw(f'<path d="{_path_from_points(total_pts)}" fill="none" stroke="{COLORS["ink"]}" stroke-width="2.2" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{best_x:.1f}" cy="{best_y:.1f}" r="4.2" fill="{COLORS["sage"]}" stroke="#ffffff" stroke-width="1.5"/>')

    c.text(ox + 16, oy - ph + 16, "Underfit", size=11, color="warm", bold=True)
    c.text(ox + pw - 8, oy - ph + 16, "Overfit", size=11, color="accent", anchor="end", bold=True)
    c.text(best_x, best_y - 16, "Sweet spot", size=11, color="sage", anchor="middle", bold=True)
    c.rich_line(ox + 22, bias_pts[6][1] + 16, ["Bias", ("math", r"^2")], size=11, color="warm", gap=0.5)
    c.text(ox + pw - 52, var_pts[-6][1] + 18, "Variance", size=11, color="accent")
    c.text(ox + pw - 44, total_pts[-14][1] - 16, "Total risk", size=11, color="ink", anchor="end", bold=True)

    return c.save(OUT_DIR / "ml-error-decomposition-en.svg")


# 2. Data Splitting Strategies
def make_data_splitting() -> Path:
    c = Canvas(760, 270)

    c.raw('<rect x="520" y="14" width="12" height="10" rx="2" fill="#e8e5de"/>')
    c.text(537, 19, "Train", size=11, color="body", baseline="central")
    c.raw('<rect x="594" y="14" width="12" height="10" rx="2" fill="#cde4dd"/>')
    c.text(611, 19, "Validation", size=11, color="sage", bold=True, baseline="central")

    bar_x, bar_w = 152, 328

    y1 = 44
    c.text(18, y1 + 14, "Hold-out", size=13, color="ink", bold=True, baseline="central")
    c.text(18, y1 + 31, "Single split", size=11, color="muted", baseline="central")
    train_w, val_w = bar_w * 0.78, bar_w * 0.22 - 4
    c.raw(f'<rect x="{bar_x}" y="{y1 + 5}" width="{train_w:.1f}" height="24" rx="4" fill="#e8e5de"/>')
    c.text(bar_x + train_w / 2, y1 + 17, "Train (~80%)", size=11.5, color="body", anchor="middle", baseline="central")
    c.raw(f'<rect x="{bar_x + train_w + 4:.1f}" y="{y1 + 5}" width="{val_w:.1f}" height="24" rx="4" fill="#cde4dd"/>')
    c.text(bar_x + train_w + 4 + val_w / 2, y1 + 17, "Val", size=11.5, color="sage", anchor="middle", bold=True, baseline="central")
    c.text(504, y1 + 17, "Fast, but sensitive to split luck", size=11.5, color="body", baseline="central")
    c.rule(18, 92, 742, 92, width=0.75)

    y2 = 108
    c.text(18, y2 + 22, "K-Fold CV", size=13, color="ink", bold=True, baseline="central")
    c.text(18, y2 + 39, "Cross-validation", size=11, color="muted", baseline="central")
    k, gap = 4, 4
    fold_w = (bar_w - gap * (k - 1)) / k
    for row in range(k):
        ry = y2 + row * 16
        for col in range(k):
            fx = bar_x + col * (fold_w + gap)
            c.raw(f'<rect x="{fx:.1f}" y="{ry:.1f}" width="{fold_w:.1f}" height="12" rx="2.5" fill="{"#cde4dd" if col == row else "#e8e5de"}"/>')
        c.text(bar_x - 10, ry + 6, f"Fold {row + 1}", size=10, color="muted", anchor="end", baseline="central")
    c.text(504, y2 + 22, "Rotate validation fold & average scores", size=11.5, color="body", baseline="central")
    c.text(504, y2 + 40, "Default choice for model selection", size=11.2, color="sage", bold=True, baseline="central")
    c.rule(18, 184, 742, 184, width=0.75)

    y3 = 200
    c.text(18, y3 + 16, "Bootstrap", size=13, color="ink", bold=True, baseline="central")
    c.text(18, y3 + 33, "With replacement", size=11, color="muted", baseline="central")
    c.token_row(bar_x, y3 + 4, [("1", "plain"), ("2", "accent"), ("2", "accent"), ("4", "plain"), ("6", "accent"), ("6", "accent")], height=26, gap=4, min_width=26, pad_x=6, font_size=12)
    c.rich_line(bar_x + 88, y3 + 44, ["Draw", ("math", "n"), "times (~63.2% unique)"], size=10.5, color="muted", anchor="middle")
    oob_x = bar_x + 214
    c.token_row(oob_x, y3 + 4, [("3", "sage"), ("5", "sage")], height=26, gap=5, min_width=28, pad_x=7, font_size=12)
    c.text(oob_x + 30, y3 + 44, "OOB (~36.8%)", size=10.5, color="sage", anchor="middle", bold=True)
    c.text(504, y3 + 16, "Preserves full train size on small data", size=11.5, color="body", baseline="central")
    c.text(504, y3 + 34, "Core sampling engine of Bagging / RF", size=11.2, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-data-splitting-en.svg")


# 3. Classification Score Distributions & ROC
def make_classification_eval() -> Path:
    c = Canvas(760, 290)

    c.rich_line(20, 26, ["Score Distribution & Threshold", ("math", "t")], size=13.5, color="ink", bold=True)
    c.text(20, 44, "Sliding one threshold moves all four confusion regions at once", size=11.2, color="muted")

    ox, oy, pw, ph = 32, 224, 376, 136
    c.arrow(ox, oy, ox + pw + 8, oy, color="muted", width=1.05)
    c.math(ox + 2, oy + 16, "0.0", size=10.5, color="muted")
    c.math(ox + pw - 2, oy + 16, "1.0", size=10.5, color="muted", anchor="end")
    c.rich_line(ox + pw / 2, oy + 16, ["Predicted positive score", ("math", "s")], size=11.2, color="muted", anchor="middle")

    def gauss(u: float, mu: float, sigma: float) -> float:
        return math.exp(-0.5 * ((u - mu) / sigma) ** 2)

    t_u = 0.48
    neg_pts, pos_pts, fp_poly, fn_poly, tp_poly, tn_poly = [], [], [], [], [], []
    for i in range(121):
        u = i / 120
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
    c.rich_line(tx, oy - ph - 16, ["Threshold", ("math", "t")], size=11.5, color="warm", anchor="middle", bold=True)

    c.text(ox + 0.28 * pw, oy - ph * 0.90, "True Negatives", size=11, color="accent", anchor="middle", bold=True)
    c.text(ox + 0.72 * pw, oy - ph * 0.90, "True Positives", size=11, color="sage", anchor="middle", bold=True)

    c.math(ox + 0.25 * pw, oy - 34, r"\mathrm{TN}", size=12, color="body", anchor="middle")
    c.math(ox + 0.75 * pw, oy - 34, r"\mathrm{TP}", size=12, color="sage", anchor="middle")
    c.math(tx - 24, oy - 16, r"\mathrm{FN}", size=11, color="warm", anchor="middle")
    c.math(tx + 24, oy - 16, r"\mathrm{FP}", size=11, color="accent", anchor="middle")

    c.rich_line(ox + pw / 2, 268, ["← Lower", ("math", "t"), ": Recall ↑   |   Higher", ("math", "t"), ": Precision ↑ →"], size=10.8, color="muted", anchor="middle", gap=1.5)

    c.rule(440, 20, 440, 272, color="rule", width=0.8)

    c.text(468, 26, "Sweeping t Traces the ROC Curve", size=13.5, color="ink", bold=True)
    c.text(468, 44, "Larger AUROC means cleaner ranking separation", size=11.2, color="muted")

    rx, ry, rw, rh = 508, 224, 196, 152
    c.arrow(rx, ry, rx + rw + 10, ry, color="muted", width=1.05)
    c.arrow(rx, ry, rx, ry - rh - 8, color="muted", width=1.05)
    c.rich_line(rx + rw / 2, ry + 20, ["False Positive Rate", ("math", r"\mathrm{FPR}")], size=11, color="muted", anchor="middle")
    c.math(rx - 10, ry - rh / 2, r"\mathrm{TPR}", size=11.5, color="muted", anchor="end", baseline="central")
    c.text(rx - 10, ry - rh / 2 + 15, "(Recall)", size=10, color="muted", anchor="end", mono=True, baseline="central")

    c.rule(rx, ry, rx + rw, ry - rh, color="rule", width=1.1, dashed=True)
    c.text(rx + rw - 6, ry - rh * 0.42, "Random (0.5)", size=10.5, color="muted", anchor="end")

    roc_pts, dot_pt = [], (rx, ry)
    for i in range(60):
        fpr = i / 59
        tpr = fpr ** 0.24
        px, py = rx + fpr * rw, ry - tpr * rh
        roc_pts.append((px, py))
        if abs(fpr - 0.16) < 0.015:
            dot_pt = (px, py)

    c.raw(f'<path d="{_path_from_points([(rx, ry)] + roc_pts + [(rx + rw, ry)], close=True)}" fill="#dff0eb" fill-opacity="0.58"/>')
    c.raw(f'<path d="{_path_from_points(roc_pts)}" fill="none" stroke="{COLORS["sage"]}" stroke-width="2.2" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{dot_pt[0]:.1f}" cy="{dot_pt[1]:.1f}" r="4.5" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
    c.rich_line(dot_pt[0] + 10, dot_pt[1] - 4, ["Current", ("math", "t")], size=11, color="warm", bold=True, baseline="central")
    c.math(rx + rw * 0.46, ry - rh * 0.24, r"\mathrm{AUROC}", size=13, color="sage", anchor="middle")

    c.text(rx + rw / 2, 268, "Under severe imbalance, PR curves are more informative", size=10.5, color="muted", anchor="middle")

    return c.save(OUT_DIR / "ml-classification-eval-en.svg")


# 4. Linear Regression Geometry
def make_linreg_geometry() -> Path:
    c = Canvas(760, 268)

    c.text(20, 26, "Data Space: Minimize Squared Residuals", size=13.5, color="ink", bold=True)
    c.text(20, 44, "Fit a line minimizing total squared vertical deviations", size=11.2, color="muted")

    ox, oy, pw, ph = 42, 232, 290, 154
    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.05)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.05)
    c.rich_line(ox + pw + 6, oy + 16, ["Feature", ("math", "x")], size=11.2, color="muted", anchor="end")
    c.math(ox - 8, oy - ph - 2, "y", size=12.5, color="muted", anchor="end", baseline="central")

    def line_y(u: float) -> float:
        return oy - (0.16 + 0.72 * u) * ph

    x_start, x_end = ox + 12, ox + pw - 10
    c.raw(f'<line x1="{x_start:.1f}" y1="{line_y(12/pw):.1f}" x2="{x_end:.1f}" y2="{line_y((pw-10)/pw):.1f}" stroke="{COLORS["accent"]}" stroke-width="2.1" stroke-linecap="round"/>')

    for idx, (u, v) in enumerate([(0.12, 0.34), (0.24, 0.24), (0.36, 0.56), (0.49, 0.40), (0.62, 0.76), (0.75, 0.57), (0.87, 0.89)]):
        sx, sy, ly = ox + u * pw, oy - v * ph, line_y(u)
        c.raw(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{sx:.1f}" y2="{ly:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.6" stroke-dasharray="3 2"/>')
        c.raw(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4" fill="{COLORS["ink"]}"/>')
        if idx == 4:
            c.rich_line(sx - 8, (sy + ly) / 2 - 4, ["Residual", ("math", "e_i")], size=11, color="warm", anchor="end", bold=True, baseline="central")

    c.math(x_end, oy - 32, r"\hat{y} = w x + b", size=13, color="accent", anchor="end")
    c.rule(380, 20, 380, 250, color="rule", width=0.8)

    c.text(406, 26, "Vector Space: Orthogonal Projection", size=13.5, color="ink", bold=True)
    c.rich_line(406, 44, ["Distance is shortest when residual", ("math", "e"), "is orthogonal to", ("math", r"\mathrm{Col}(X)")], size=11, color="muted", gap=1.5)

    plane = [(422, 224), (636, 224), (722, 152), (508, 152)]
    c.raw(f'<path d="{_path_from_points(plane, close=True)}" fill="#f0ede6"/>')
    c.math(686, 166, r"\mathrm{Col}(X)", size=12, color="muted", anchor="end")

    orig, yhat, ytgt = (474, 206), (604, 184), (604, 86)
    c.arrow(orig[0], orig[1], ytgt[0], ytgt[1], color="ink", width=1.9)
    c.arrow(orig[0], orig[1], yhat[0], yhat[1], color="accent", width=2.0)
    c.rule(yhat[0], yhat[1], ytgt[0], ytgt[1], color="warm", width=1.8, dashed=True)
    c.raw(f'<path d="M {yhat[0] - 11:.1f} {yhat[1] + 2:.1f} L {yhat[0] - 11:.1f} {yhat[1] - 10:.1f} L {yhat[0]:.1f} {yhat[1] - 12:.1f}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.2"/>')

    c.raw(f'<circle cx="{orig[0]}" cy="{orig[1]}" r="3" fill="{COLORS["muted"]}"/>')
    c.math(orig[0] - 12, orig[1] + 4, "O", size=11.5, color="muted", anchor="end")
    c.rich_line(516, 130, ["Target", ("math", "y")], size=11.5, color="ink", anchor="end", bold=True)
    c.rich_line(550, 208, ["Pred.", ("math", r"\hat{y} = X\theta^*")], size=11.5, color="accent", bold=True)
    c.rich_line(616, 126, ["Residual", ("math", r"e = y - X\theta^*")], size=11, color="warm", bold=True)
    c.rich_line(616, 146, ["Satisfies", ("math", r"X^T e = 0")], size=11, color="sage", bold=True)

    c.rich_line(572, 248, ["Orthogonality yields the Normal Equation:", ("math", r"\theta^* = (X^T X)^{-1} X^T y", "ink")], size=11, color="body", anchor="middle")

    return c.save(OUT_DIR / "ml-linreg-geometry-en.svg")


# 5. L2 vs L1 Regularization
def make_regularization_l1_l2() -> Path:
    c = Canvas(760, 282)

    def draw_panel(cx: float, cy: float, is_l1: bool, title: str, sub_parts: list, note: str) -> None:
        left_x = cx - 155
        c.text(left_x, 26, title, size=13.5, color="ink", bold=True)
        c.rich_line(left_x, 44, sub_parts, size=11.2, color="muted")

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
                c.raw(f'<ellipse cx="{ols_x:.1f}" cy="{ols_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" transform="rotate(-22 {ols_x:.1f} {ols_y:.1f})" fill="none" stroke="{COLORS["accent"]}" stroke-width="{1.6 if scale == 1.0 else 1.0}" stroke-opacity="{opac}"/>')
            tx, ty = cx, cy - r
            c.raw(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
            c.rich_line(tx - 12, ty - 10, [("math", r"\theta_1 = 0"), "(sparse)"], size=11, color="warm", anchor="end", bold=True, gap=2.0)
        else:
            ang = math.radians(52)
            tx, ty = cx + r * math.cos(ang), cy - r * math.sin(ang)
            for scale, opac in [(0.36, 0.45), (0.68, 0.6), (1.0, 0.95)]:
                rx, ry = 54 * scale, 34 * scale
                c.raw(f'<ellipse cx="{ols_x:.1f}" cy="{ols_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" transform="rotate(-30 {ols_x:.1f} {ols_y:.1f})" fill="none" stroke="{COLORS["accent"]}" stroke-width="{1.6 if scale == 1.0 else 1.0}" stroke-opacity="{opac}"/>')
            c.raw(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4.8" fill="{COLORS["sage"]}" stroke="#ffffff" stroke-width="1.5"/>')
            c.text(tx + 14, ty + 16, "Shrunk, non-zero", size=11, color="sage", bold=True)

        c.raw(f'<circle cx="{ols_x:.1f}" cy="{ols_y:.1f}" r="3.4" fill="{COLORS["ink"]}"/>')
        c.math(ols_x + 7, ols_y, r"\hat{\theta}", size=12.5, color="ink", baseline="central")
        c.text(ols_x + 44, ols_y + 42, "MSE contours", size=10.5, color="muted", anchor="middle")
        c.text(cx, 266, note, size=11.2, color="body", anchor="middle")

    draw_panel(186, 166, False, "L2 Regularization (Ridge)", ["Smooth circular budget", ("math", r"\theta_1^2 + \theta_2^2 \le t")], "Tangent off-axis → shrinks weights smoothly")
    c.rule(380, 20, 380, 264, color="rule", width=0.8)
    draw_panel(566, 166, True, "L1 Regularization (Lasso)", ["Diamond budget with corners", ("math", r"|\theta_1| + |\theta_2| \le t")], "Hits axis corner → automatic feature selection")

    return c.save(OUT_DIR / "ml-regularization-l1-l2-en.svg")


# 6. Logistic Sigmoid & Softmax
def make_logistic_sigmoid_multiclass() -> Path:
    c = Canvas(760, 262)

    c.text(20, 26, "Binary: Sigmoid Maps Scores to Probabilities", size=13, color="ink", bold=True)
    c.rich_line(20, 44, [("math", r"z = w^T x + b"), "squeezed smoothly into", ("math", "(0, 1)")], size=11.2, color="muted")

    ox, oy, pw, ph = 46, 218, 312, 134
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

    pts = [(ox + ((z + 6.0) / 12.0) * pw, oy - (1.0 / (1.0 + math.exp(-z))) * ph) for z in (-6.0 + 12.0 * i / 79 for i in range(80))]
    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="2.3" stroke-linecap="round"/>')

    by = oy - ph / 2
    c.raw(f'<circle cx="{cx:.1f}" cy="{by:.1f}" r="4.6" fill="{COLORS["warm"]}" stroke="#ffffff" stroke-width="1.5"/>')
    c.rich_line(cx + 12, by + 16, ["Boundary", ("math", "z = 0")], size=11.2, color="warm", bold=True)
    c.rich_line(ox + 72, oy - 24, ["Predict", ("math", "y = 0")], size=11, color="muted", anchor="middle")
    c.rich_line(ox + pw - 52, oy - ph + 32, ["Predict", ("math", "y = 1")], size=11, color="sage", anchor="middle", bold=True)

    c.rule(396, 20, 396, 246, color="rule", width=0.8)

    c.text(422, 26, "Multi-class: Softmax Distribution", size=13, color="ink", bold=True)
    c.text(422, 44, "Exponentiate class logits and normalize to sum to 1", size=11.2, color="muted")

    lx = 428
    c.rich_line(lx + 48, 78, ["Logits", ("math", r"z = Wx + b")], size=11.2, color="body", anchor="middle", bold=True)
    for i, (cls, val) in enumerate([("Cat", "2.4"), ("Dog", "0.8"), ("Bird", "-0.5")]):
        ry = 98 + i * 38
        c.text(lx + 24, ry + 13, cls, size=11.5, color="muted", anchor="end", baseline="central")
        c.chip(lx + 32, ry, 54, 26, val, style="plain", font_size=12.5)

    c.arrow(522, 149, 578, 149, color="accent", width=1.6, label="Softmax", label_dy=-10, label_mono=True)

    rx = 594
    c.text(rx + 68, 78, "Class probabilities", size=11.2, color="ink", anchor="middle", bold=True)
    for i, (cls, val, vtxt, col, hi) in enumerate([("Cat", 0.79, "0.79", "sage", True), ("Dog", 0.16, "0.16", "muted", False), ("Bird", 0.05, "0.05", "muted", False)]):
        c.bar(rx, 101 + i * 38, label_w=28, max_bar_w=84, height=20, value=val, max_value=1.0, label=cls, value_text=vtxt, color=col, highlight=hi, mono_label=False)

    c.text(586, 232, "Training maximizes the true class log-probability (cross-entropy)", size=10.8, color="muted", anchor="middle")

    return c.save(OUT_DIR / "ml-logistic-sigmoid-multiclass-en.svg")


# 7. SVM Margin
def make_svm_margin() -> Path:
    c = Canvas(760, 304)

    c.text(20, 26, "Maximum-Margin Hyperplane, Support Vectors & Soft Margin", size=13.5, color="ink", bold=True)
    c.text(20, 44, "Only boundary support vectors fix the hyperplane; slack allows rare noisy violations", size=11.2, color="muted")

    cx, cy, ang, half_margin = 258.0, 184.0, math.radians(-38), 44.0
    dx, dy = math.cos(ang), math.sin(ang)
    nx, ny = -dy, dx

    def line_seg(offset_n: float, t_min: float = -120, t_max: float = 120):
        return (cx + offset_n * nx + t_min * dx, cy + offset_n * ny + t_min * dy, cx + offset_n * nx + t_max * dx, cy + offset_n * ny + t_max * dy)

    p1x, p1y, p2x, p2y = line_seg(-half_margin)
    m1x, m1y, m2x, m2y = line_seg(+half_margin)
    c.raw(f'<path d="{_path_from_points([(p1x, p1y), (p2x, p2y), (m2x, m2y), (m1x, m1y)], close=True)}" fill="#f2efe9" fill-opacity="0.85"/>')
    c.raw(f'<line x1="{p1x:.1f}" y1="{p1y:.1f}" x2="{p2x:.1f}" y2="{p2y:.1f}" stroke="{COLORS["sage"]}" stroke-width="1.3" stroke-dasharray="4.5 3.5"/>')
    c.raw(f'<line x1="{m1x:.1f}" y1="{m1y:.1f}" x2="{m2x:.1f}" y2="{m2y:.1f}" stroke="{COLORS["accent"]}" stroke-width="1.3" stroke-dasharray="4.5 3.5"/>')

    h1x, h1y, h2x, h2y = line_seg(0.0, -132, 132)
    c.raw(f'<line x1="{h1x:.1f}" y1="{h1y:.1f}" x2="{h2x:.1f}" y2="{h2y:.1f}" stroke="{COLORS["ink"]}" stroke-width="2.2" stroke-linecap="round"/>')

    def pt(t: float, s: float):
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
    c.raw(f'<line x1="{ax1:.1f}" y1="{ay1:.1f}" x2="{ax2:.1f}" y2="{ay2:.1f}" stroke="{COLORS["ink"]}" stroke-width="1.4" marker-start="url(#arr-ink)" marker-end="url(#arr-ink)"/>')
    amx, amy = pt(-108, 6)
    c.rich_line(amx - 10, amy + 30, ["Width", ("math", r"= \dfrac{2}{\|w\|}")], size=11.5, color="ink", anchor="end", bold=True, baseline="central")

    c.math(p2x + 8, p2y - 4, r"w^T x + b = +1", size=11.5, color="sage", baseline="central")
    c.math(h2x + 8, h2y - 2, r"w^T x + b = 0", size=11.5, color="ink", baseline="central")
    c.math(m2x + 8, m2y + 4, r"w^T x + b = -1", size=11.5, color="accent", baseline="central")

    rx, ry, rw, rh = 520, 82, 224, 194
    c.raw(f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="#f3f0ea"/>')
    tx = rx + 16
    c.text(tx, ry + 26, "Key Relationships", size=12, color="ink", bold=True)
    c.rule(tx, ry + 38, rx + rw - 16, ry + 38, color="#dfd9ce", width=0.8)

    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 62}" r="7" fill="none" stroke="{COLORS["sage"]}" stroke-width="1.3"/>')
    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 62}" r="3.6" fill="{COLORS["sage"]}"/>')
    c.rich_line(tx + 22, ry + 57, ["Support vectors (", ("math", r"\alpha_i > 0"), ")"], size=11, color="ink", bold=True, baseline="central", gap=1.0)
    c.text(tx + 22, ry + 74, "Fix the plane; rest can be dropped", size=10.2, color="muted", baseline="central")

    c.raw(f'<circle cx="{tx + 8}" cy="{ry + 110}" r="4.5" fill="{COLORS["warm"]}"/>')
    c.rich_line(tx + 22, ry + 105, ["Soft-margin slack (", ("math", r"\xi_i > 0"), ")"], size=11, color="warm", bold=True, baseline="central", gap=1.0)
    c.text(tx + 22, ry + 122, "Tolerates noisy margin violations", size=10.2, color="muted", baseline="central")

    c.rule(tx, ry + 142, rx + rw - 16, ry + 142, color="#dfd9ce", width=0.8)
    c.rich_line(tx, ry + 162, ["Max margin", ("math", r"\iff \min \frac{1}{2}\|w\|^2")], size=10.8, color="accent", bold=True, baseline="central")
    c.rich_line(tx, ry + 182, [("math", r"+ C\sum \xi_i", "body"), "trades width vs. errors"], size=10.2, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-svm-margin-en.svg")


# 8. SVM Kernel Trick
def make_svm_kernel_trick() -> Path:
    c = Canvas(760, 266)

    c.text(20, 26, "Original 2D Space (Inseparable)", size=13, color="ink", bold=True)
    c.text(20, 44, "No straight line can separate concentric rings", size=11.2, color="muted")

    lcx, lcy = 148, 162
    c.arrow(lcx - 94, lcy, lcx + 96, lcy, color="rule", width=1.0)
    c.arrow(lcx, lcy + 80, lcx, lcy - 86, color="rule", width=1.0)
    c.math(lcx + 92, lcy + 16, "x_1", size=11.5, color="muted", anchor="end")
    c.math(lcx + 8, lcy - 80, "x_2", size=11.5, color="muted")
    c.raw(f'<line x1="{lcx - 82}" y1="{lcy - 54}" x2="{lcx + 82}" y2="{lcy + 58}" stroke="{COLORS["muted"]}" stroke-width="1.2" stroke-dasharray="4 3"/>')

    outer_angles = [i * (2 * math.pi / 12) + 0.15 for i in range(12)]
    for idx, a in enumerate(outer_angles):
        rad = 62 + (5 if idx % 2 == 0 else -4)
        c.raw(f'<rect x="{lcx + rad * math.cos(a) - 4:.1f}" y="{lcy + rad * math.sin(a) - 4:.1f}" width="8" height="8" rx="1.5" fill="{COLORS["accent"]}"/>')
    for dx, dy in [(-16, -12), (14, -16), (20, 8), (-18, 16), (2, 22), (-4, -2), (10, -2)]:
        c.raw(f'<circle cx="{lcx + dx:.1f}" cy="{lcy + dy:.1f}" r="4.5" fill="{COLORS["warm"]}"/>')

    c.arrow(276, 156, 392, 156, color="sage", width=1.9, curve=-24)
    c.rich_line(334, 124, ["Lift via", ("math", r"\phi(x)")], size=12, color="sage", anchor="middle", bold=True)
    c.rich_line(334, 176, ["Kernel", ("math", r"K(x, x')")], size=11.5, color="ink", anchor="middle", bold=True)
    c.text(334, 195, "Computes inner product implicitly", size=10.3, color="muted", anchor="middle")

    c.text(432, 26, "Lifted Feature Space (Separable)", size=13, color="ink", bold=True)
    c.rich_line(432, 44, ["Adding", ("math", r"z = x_1^2 + x_2^2"), "lifts the outer ring"], size=11.2, color="muted")

    rcx, rbase = 584, 228
    c.arrow(rcx, rbase + 6, rcx, 72, color="rule", width=1.0)
    c.math(rcx + 8, 78, r"z = x_1^2 + x_2^2", size=11.5, color="muted")
    c.raw(f'<path d="M {rcx - 108} 106 Q {rcx} 312 {rcx + 108} 106" fill="none" stroke="{COLORS["rule"]}" stroke-width="1.1" stroke-dasharray="3 3"/>')
    for dx, py in [(-26, 204), (-10, 214), (8, 218), (24, 206), (0, 200), (-16, 194), (16, 194)]:
        c.raw(f'<circle cx="{rcx + dx:.1f}" cy="{py:.1f}" r="4.5" fill="{COLORS["warm"]}"/>')

    plane = [(rcx - 118, 174), (rcx + 78, 174), (rcx + 124, 140), (rcx - 72, 140)]
    c.raw(f'<path d="{_path_from_points(plane, close=True)}" fill="#cde4dd" fill-opacity="0.65" stroke="{COLORS["sage"]}" stroke-width="1.4"/>')
    c.text(rcx + 78, 165, "Linear hyperplane", size=11, color="sage", anchor="end", bold=True)

    for idx, a in enumerate(outer_angles):
        px, py = rcx + 88 * math.cos(a), 112 + 20 * math.sin(a) + (3 if idx % 2 == 0 else -3)
        c.raw(f'<rect x="{px - 4:.1f}" y="{py - 4:.1f}" width="8" height="8" rx="1.5" fill="{COLORS["accent"]}"/>')

    return c.save(OUT_DIR / "ml-svm-kernel-trick-en.svg")


# 9. Decision Tree Split
def make_decision_tree_split() -> Path:
    c = Canvas(760, 276)

    c.text(20, 26, "Tree Structure: Sequential Threshold Tests", size=13, color="ink", bold=True)
    c.text(20, 44, "Each internal node routes samples along one feature split", size=11.2, color="muted")

    root_x, root_y = 186, 88
    c.math_chip(root_x - 48, root_y - 16, 96, 32, r"x_1 \le 0.5\ ?", style="accent", font_size=12.5, rx=6)

    l1_x, l1_y = 92, 174
    c.arrow(root_x - 20, root_y + 16, l1_x + 12, l1_y - 17, color="muted", width=1.2)
    c.text(122, 128, "Yes", size=10.8, color="body", anchor="end")
    c.chip(l1_x - 38, l1_y - 15, 76, 30, "Class A", style="solid_accent", font_size=11.8, mono=False, rx=15)

    r1_x, r1_y = 278, 168
    c.arrow(root_x + 20, root_y + 16, r1_x - 10, r1_y - 17, color="muted", width=1.2)
    c.text(248, 128, "No", size=10.8, color="body", anchor="start")
    c.math_chip(r1_x - 48, r1_y - 16, 96, 32, r"x_2 \le 0.4\ ?", style="plain", font_size=12.5, rx=6)

    rl_x, rl_y, rr_x, rr_y = 204, 244, 342, 244
    c.arrow(r1_x - 16, r1_y + 16, rl_x + 10, rl_y - 16, color="muted", width=1.2)
    c.text(226, 206, "Yes", size=10.8, color="body", anchor="end")
    c.chip(rl_x - 36, rl_y - 14, 72, 28, "Class B", style="warm", font_size=11.8, mono=False, rx=14)
    c.arrow(r1_x + 16, r1_y + 16, rr_x - 10, rr_y - 16, color="muted", width=1.2)
    c.text(320, 206, "No", size=10.8, color="body", anchor="start")
    c.chip(rr_x - 36, rr_y - 14, 72, 28, "Class C", style="sage", font_size=11.8, mono=False, rx=14)

    c.rule(404, 20, 404, 258, color="rule", width=0.8)

    c.text(432, 26, "Geometric View: Axis-Aligned Partitions", size=13, color="ink", bold=True)
    c.text(432, 44, "Every split cuts orthogonally to a single coordinate axis", size=11.2, color="muted")

    ox, oy, pw, ph = 456, 236, 264, 166
    split_x, split_y = ox + pw * 0.50, oy - ph * 0.40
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

    return c.save(OUT_DIR / "ml-decision-tree-split-en.svg")


# 10. Bagging vs Boosting
def make_bagging_vs_boosting() -> Path:
    c = Canvas(760, 320)

    c.text(20, 24, "Bagging: Train Independently in Parallel to Cut Variance", size=13, color="ink", bold=True)
    c.text(20, 42, "Bootstrap resampling creates diversity; equal-weight averaging cancels individual noise", size=11.2, color="muted")

    c.raw('<rect x="20" y="92" width="76" height="34" rx="6" fill="#efede8"/>')
    c.rich_line(58, 109, ["Dataset", ("math", "D")], size=11.5, color="ink", anchor="middle", baseline="central")

    for idx, y in enumerate([66, 109, 152], 1):
        c.arrow(98, 109, 154, y, color="muted", width=1.15)
        c.raw(f'<rect x="158" y="{y - 14}" width="108" height="28" rx="5" fill="#efede8"/>')
        c.rich_line(212, y, ["Bootstrap", ("math", f"D_{idx}")], size=11.2, color="ink", anchor="middle", baseline="central")
        c.arrow(268, y, 324, y, color="accent", width=1.15)
        c.raw(f'<rect x="328" y="{y - 14}" width="98" height="28" rx="5" fill="#e2edf2"/>')
        c.rich_line(377, y, ["Learner", ("math", f"h_{idx}")], size=11.5, color="accent", anchor="middle", bold=True, baseline="central")
        c.arrow(428, y, 490, 109, color="accent", width=1.15)

    c.chip(494, 90, 128, 38, "Average / Vote", style="solid_accent", font_size=12, mono=False, rx=6)
    c.text(638, 102, "Targets: Variance", size=11.5, color="accent", bold=True, baseline="central")
    c.text(638, 119, "Best with deep trees", size=10.5, color="muted", baseline="central")

    c.rule(20, 184, 740, 184, color="rule", width=0.9)

    c.text(20, 208, "Boosting: Train Sequentially to Reduce Bias", size=13, color="ink", bold=True)
    c.text(20, 226, "Each round up-weights missed samples (or fits residuals), then combines with learned weights", size=11.2, color="muted")

    by = 270
    c.raw(f'<rect x="20" y="{by - 16}" width="88" height="32" rx="5" fill="#efede8"/>')
    c.rich_line(64, by, ["Weak", ("math", "h_1")], size=11.5, color="ink", anchor="middle", baseline="central")
    c.arrow(110, by, 174, by, color="warm", width=1.4, label="focus errors", label_dy=-10)

    c.raw(f'<rect x="178" y="{by - 16}" width="88" height="32" rx="5" fill="#f8e8e2"/>')
    c.rich_line(222, by, ["Weak", ("math", "h_2")], size=11.5, color="warm", anchor="middle", bold=True, baseline="central")
    c.arrow(268, by, 330, by, color="warm", width=1.4, label="refine", label_dy=-10)

    c.raw(f'<rect x="334" y="{by - 16}" width="88" height="32" rx="5" fill="#f8e8e2"/>')
    c.rich_line(378, by, ["Weak", ("math", "h_3")], size=11.5, color="warm", anchor="middle", bold=True, baseline="central")
    c.arrow(424, by, 490, by, color="sage", width=1.4, label="weighted sum", label_dy=-10)

    c.math_chip(494, by - 19, 128, 38, r"\sum_t \alpha_t h_t(x)", style="solid_sage", font_size=13, rx=6)
    c.text(638, by - 7, "Targets: Bias", size=11.5, color="sage", bold=True, baseline="central")
    c.text(638, by + 10, "Best with shallow stumps", size=10.5, color="muted", baseline="central")

    return c.save(OUT_DIR / "ml-bagging-vs-boosting-en.svg")


# 11. AdaBoost Loop
def make_adaboost_loop() -> Path:
    c = Canvas(760, 336)

    sx, sy, sw, sh = 520, 18, 224, 300
    c.raw(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="#f3f0ea"/>')

    tx = sx + 16
    c.text(tx, 46, "Ensemble Accumulator", size=12, color="ink", bold=True)
    c.rule(tx, 58, sx + sw - 16, 58, color="#dfd9ce", width=0.8)
    c.math(tx, 84, r"H(x) = \mathrm{sign}\!\left(\sum_t \alpha_t h_t(x)\right)", size=11.5, color="sage", baseline="central")
    c.text(tx, 112, "Append each weak learner & weight", size=10.5, color="muted")

    c.rule(tx, 134, sx + sw - 16, 134, color="#dfd9ce", width=0.8)
    c.rich_line(tx, 158, ["Learner weight", ("math", r"\alpha_t"), "vs. error", ("math", r"\epsilon_t")], size=11.2, color="ink", bold=True)

    gx, gy, gw, gh = tx + 24, 268, 156, 84
    c.arrow(gx, gy, gx + gw + 6, gy, color="muted", width=1.0)
    c.arrow(gx, gy, gx, gy - gh - 6, color="muted", width=1.0)
    c.math(gx + gw, gy + 16, r"\epsilon_t = 0.5", size=10.5, color="muted", anchor="end")
    c.math(gx + 2, gy + 16, "0", size=10.5, color="muted")
    c.math(gx - 6, gy - gh, r"\alpha_t", size=11.5, color="muted", anchor="end", baseline="central")

    pts = [(gx + ((0.05 + 0.45 * i / 44) / 0.5) * gw, gy - min(1.0, (0.5 * math.log((1 - (0.05 + 0.45 * i / 44)) / (0.05 + 0.45 * i / 44))) / 1.6) * gh) for i in range(45)]
    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["sage"]}" stroke-width="2.0" stroke-linecap="round"/>')
    c.raw(f'<circle cx="{gx + gw:.1f}" cy="{gy:.1f}" r="3.5" fill="{COLORS["warm"]}"/>')
    c.rich_line(gx + 60, gy - 54, ["Lower error → higher", ("math", r"\alpha_t")], size=10.2, color="sage", bold=True)
    c.rich_line(tx, 302, ["Random guessing (0.5) gets", ("math", r"\alpha_t = 0")], size=10.2, color="muted")

    c.text(20, 26, "AdaBoost Training Loop", size=13.5, color="ink", bold=True)
    c.rich_line(20, 44, ["Start with uniform weights", ("math", r"D_1 = 1/n"), "; each round emits", ("math", r"(h_t, \alpha_t)")], size=11.2, color="muted", gap=1.5)

    lx, ly, lw, lh = 86, 68, 370, 244
    c.raw(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#f6f4ef" fill-opacity="0.65" stroke="#d5cfc4" stroke-width="1.1" stroke-dasharray="5 4"/>')
    c.raw(f'<path d="M {lx} 266 L 62 266 L 62 110 L {lx - 4} 110" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" marker-end="url(#arr-accent)"/>')
    c.text(32, 180, "Repeat", size=10.5, color="accent", anchor="middle", bold=True, baseline="central")
    c.rich_line(32, 198, [("math", "T"), "rounds"], size=10.5, color="accent", anchor="middle", bold=True, baseline="central")

    c.rich_line(lx + 16, 96, ["① Fit weak learner", ("math", "h_t"), "under sample weights", ("math", "D_t")], size=11.5, color="ink", bold=True)
    c.text(lx + 32, 116, "Larger dots carry higher weight, forcing focus on hard points", size=10.5, color="muted")

    dot_y = 140
    for dx, r, col in [(134, 4.0, "accent"), (158, 4.0, "accent"), (186, 7.5, "warm"), (216, 4.0, "sage"), (242, 4.0, "sage"), (272, 7.2, "warm")]:
        c.raw(f'<circle cx="{dx}" cy="{dot_y}" r="{r}" fill="{COLORS[col]}"/>')
    c.text(294, dot_y, "← missed points up-weighted", size=10.5, color="warm", baseline="central")

    c.arrow(lx + 184, 152, lx + 184, 174, color="muted", width=1.2)
    c.rich_line(lx + 16, 196, ["② Weighted error", ("math", r"\epsilon_t"), "& weight", ("math", r"\alpha_t = \frac{1}{2}\ln\frac{1-\epsilon_t}{\epsilon_t}")], size=11.5, color="ink", bold=True)
    c.arrow(lx + lw, 192, sx - 6, 192, color="sage", width=1.6, label="add", label_dy=-10)

    c.arrow(lx + 184, 212, lx + 184, 234, color="muted", width=1.2)
    c.rich_line(lx + 16, 256, ["③ Reweight", ("math", r"D_{t+1}(i) \propto D_t(i)\,e^{-\alpha_t y_i h_t(x_i)}")], size=11.5, color="ink", bold=True)
    c.rich_line(lx + 32, 282, ["Correct", ("math", r"\times e^{-\alpha_t}"), "(down)   |   Missed", ("math", r"\times e^{+\alpha_t}"), "(up)"], size=10.5, color="body", gap=1.5)

    return c.save(OUT_DIR / "ml-adaboost-loop-en.svg")


# 12. Perceptron XOR
def make_perceptron_xor() -> Path:
    c = Canvas(760, 256)

    def draw_truth_square(ox: float, oy: float, size: float, pts, title: str, sub: str) -> None:
        c.text(ox - 10, 26, title, size=12.5, color="ink", bold=True)
        c.text(ox - 10, 44, sub, size=10.8, color="muted")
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
    draw_truth_square(p1x, p1y, sz, [(0, 0, "accent"), (1, 0, "accent"), (0, 1, "accent"), (1, 1, "sage")], "AND: Linearly Separable", "One perceptron solves it")
    c.raw(f'<line x1="{p1x + sz*0.35:.1f}" y1="{p1y - sz - 10:.1f}" x2="{p1x + sz + 10:.1f}" y2="{p1y - sz*0.35:.1f}" stroke="{COLORS["sage"]}" stroke-width="2.0"/>')
    c.text(p1x + sz / 2, 238, "Solid = 1, hollow = 0", size=10.5, color="muted", anchor="middle")

    c.rule(224, 20, 224, 240, color="rule", width=0.8)

    p2x, p2y = 278, 198
    draw_truth_square(p2x, p2y, sz, [(0, 0, "accent"), (1, 1, "accent"), (1, 0, "sage"), (0, 1, "sage")], "XOR: No Single Line Works", "Opposite corners share labels")
    c.raw(f'<line x1="{p2x - 8:.1f}" y1="{p2y - sz*0.72:.1f}" x2="{p2x + sz + 12:.1f}" y2="{p2y - sz*0.28:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.6" stroke-dasharray="4 3"/>')
    c.text(p2x + sz / 2, 238, "Linearly inseparable", size=11, color="warm", anchor="middle", bold=True)

    c.arrow(434, 146, 488, 146, color="sage", width=1.8, label="hidden layer", label_dy=-10)

    p3x, p3y = 532, 198
    c.text(p3x - 16, 26, "Hidden Layer Folds Space", size=12.5, color="ink", bold=True)
    c.rich_line(p3x - 16, 44, ["Map to", ("math", r"h_1 = \mathrm{OR},\, h_2 = \mathrm{NAND}")], size=10.8, color="muted", gap=1.5)
    c.arrow(p3x, p3y, p3x + sz + 16, p3y, color="muted", width=1.0)
    c.arrow(p3x, p3y, p3x, p3y - sz - 16, color="muted", width=1.0)
    c.math(p3x + sz + 16, p3y + 20, r"h_1\;(\mathrm{OR})", size=11, color="muted", anchor="end")
    c.math(p3x - 8, p3y - sz - 12, "h_2", size=11.5, color="muted", anchor="end", baseline="central")

    for u, v, col, lbl in [(0, 1, "accent", "(0,0)"), (1, 0, "accent", "(1,1)"), (1, 1, "sage", "(1,0),(0,1)")]:
        px, py = p3x + u * sz, p3y - v * sz
        if col == "sage":
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7.2" fill="{COLORS["sage"]}"/>')
            c.math(px + 10, py - 2, lbl, size=10.5, color="sage", baseline="central")
        else:
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="#ffffff" stroke="{COLORS["accent"]}" stroke-width="2.2"/>')
            c.math(px + (12 if u == 0 else -12), py - 14, lbl, size=10.5, color="muted", anchor="start" if u == 0 else "end")

    c.raw(f'<line x1="{p3x + sz*0.35:.1f}" y1="{p3y - sz - 10:.1f}" x2="{p3x + sz + 12:.1f}" y2="{p3y - sz*0.35:.1f}" stroke="{COLORS["sage"]}" stroke-width="2.0"/>')
    c.text(p3x + sz / 2 + 8, 238, "Linearly separable again", size=11, color="sage", anchor="middle", bold=True)

    return c.save(OUT_DIR / "ml-perceptron-xor-en.svg")


# 13. Activations
def make_activations() -> Path:
    c = Canvas(760, 232)

    def draw_act(cx: float, title: str, tex: str, note: str, fn, y_range, color: str) -> None:
        ox, oy, pw, ph = cx - 96, 174, 192, 92
        ymin, ymax = y_range
        c.text(cx, 24, title, size=13, color="ink", anchor="middle", bold=True)
        c.math(cx, 48, tex, size=12, color="muted", anchor="middle", baseline="central")
        zx, zy = ox + pw / 2, oy - ((0.0 - ymin) / (ymax - ymin)) * ph
        c.arrow(ox, zy, ox + pw + 6, zy, color="rule", width=1.0)
        c.arrow(zx, oy + 6, zx, oy - ph - 8, color="rule", width=1.0)
        pts = [(ox + ((z + 4.0) / 8.0) * pw, oy - ((fn(z) - ymin) / (ymax - ymin)) * ph) for z in (-4.0 + 8.0 * i / 64 for i in range(65))]
        c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS[color]}" stroke-width="2.2" stroke-linecap="round"/>')
        c.text(cx, 214, note, size=10.8, color="body", anchor="middle")

    draw_act(128, "Sigmoid", r"\sigma(z) = \frac{1}{1 + e^{-z}}", "Saturates at both tails → vanishing grad", lambda z: 1.0 / (1.0 + math.exp(-z)), (-0.15, 1.15), "warm")
    c.rule(254, 20, 254, 220, color="rule", width=0.8)
    draw_act(380, "Tanh", r"\tanh(z) = 2\sigma(2z) - 1", "Zero-centered, still saturates at tails", math.tanh, (-1.2, 1.2), "accent")
    c.rule(506, 20, 506, 220, color="rule", width=0.8)
    draw_act(632, "ReLU (Default)", r"\mathrm{ReLU}(z) = \max(0, z)", "Unit slope on z > 0 eases deep training", lambda z: max(0.0, z), (-0.6, 4.2), "sage")

    return c.save(OUT_DIR / "ml-activations-en.svg")


# 14. MLP Backprop
def make_mlp_backprop() -> Path:
    c = Canvas(760, 286)

    c.text(20, 24, "Forward Pass Computes Predictions; Backprop Propagates Gradients", size=13, color="ink", bold=True)
    c.text(20, 42, "One backward sweep reuses cached activations to compute every layer's parameter gradients", size=11, color="muted")

    c.arrow(56, 80, 686, 80, color="accent", width=1.6)
    c.rich_line(371, 68, ["Forward pass:", ("math", r"z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)},\; a^{(l)} = g(z^{(l)})")], size=11.5, color="accent", anchor="middle")

    col_x = [82, 244, 422, 578, 696]
    col_labels = [["Input", ("math", "x")], ["Hidden 1"], ["Hidden 2"], ["Output", ("math", r"\hat{y}")], ["Loss", ("math", "L")]]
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
        c.rich_line(x, 212, col_labels[l_idx], size=11.2, color="ink" if l_idx in (0, 4) else "body", anchor="middle", bold=(l_idx in (0, 4)))

    c.math(163, 100, r"W^{(1)}, b^{(1)}", size=11, color="muted", anchor="middle")
    c.math(333, 100, r"W^{(2)}, b^{(2)}", size=11, color="muted", anchor="middle")
    c.math(500, 100, r"W^{(3)}, b^{(3)}", size=11, color="muted", anchor="middle")

    c.arrow(686, 244, 56, 244, color="warm", width=1.7)
    c.rich_line(371, 232, ["Backward pass (error signal):", ("math", r"\delta^{(l)} = \big(W^{(l+1)T}\delta^{(l+1)}\big) \odot g'(z^{(l)})")], size=11.5, color="warm", anchor="middle")
    c.rich_line(380, 270, ["Layer gradients:", ("math", r"\dfrac{\partial L}{\partial W^{(l)}} = \delta^{(l)} a^{(l-1)T},\quad \dfrac{\partial L}{\partial b^{(l)}} = \delta^{(l)}")], size=11.5, color="warm", anchor="middle", bold=True)

    return c.save(OUT_DIR / "ml-mlp-backprop-en.svg")


# 15. K-Means Loop
def make_kmeans_loop() -> Path:
    c = Canvas(760, 294)

    c.text(20, 26, "K-Means Alternating Loop", size=13.5, color="ink", bold=True)
    c.rich_line(20, 44, ["Pick", ("math", "K"), "initial centroids, then alternate two exact steps until convergence"], size=11.2, color="muted")

    lx, ly, lw, lh = 84, 68, 344, 200
    c.raw(f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="10" fill="#f6f4ef" fill-opacity="0.65" stroke="#d5cfc4" stroke-width="1.1" stroke-dasharray="5 4"/>')
    c.raw(f'<path d="M {lx} 224 L 60 224 L 60 112 L {lx - 4} 112" fill="none" stroke="{COLORS["accent"]}" stroke-width="1.5" marker-end="url(#arr-accent)"/>')
    c.text(30, 158, "Repeat", size=10.5, color="accent", anchor="middle", bold=True, baseline="central")
    c.text(30, 174, "to stop", size=10.5, color="accent", anchor="middle", bold=True, baseline="central")

    c.text(lx + 16, 98, "① Assign each point to its nearest centroid", size=11.8, color="ink", bold=True)
    c.math(lx + 36, 128, r"c^{(i)} = \arg\min_j \|x^{(i)} - \mu_j\|^2", size=12.5, color="accent")
    c.arrow(lx + 172, 144, lx + 172, 170, color="muted", width=1.2)
    c.text(lx + 16, 192, "② Move each centroid to its cluster mean", size=11.8, color="ink", bold=True)
    c.math(lx + 36, 228, r"\mu_j = \frac{1}{|S_j|} \sum_{i \in S_j} x^{(i)}", size=12.5, color="sage")
    c.text(lx + 36, 256, "Each step monotonically lowers J → finite convergence", size=10.5, color="muted")

    c.rule(454, 20, 454, 276, color="rule", width=0.8)

    c.text(478, 26, "Converged Voronoi Partitions", size=13.5, color="ink", bold=True)
    c.text(478, 44, "Each cluster holds all points closest to its centroid", size=11.2, color="muted")

    vx, vy = 610, 172
    c.rule(vx, vy, 594, 70, color="rule", width=1.2, dashed=True)
    c.rule(vx, vy, 488, 248, color="rule", width=1.2, dashed=True)
    c.rule(vx, vy, 738, 224, color="rule", width=1.2, dashed=True)

    clusters = [
        ("accent", (536, 126), [(-22, -16), (-8, -26), (14, -18), (-28, 6), (-6, 12), (18, 8), (4, -4), (-14, 22)], r"\mu_1"),
        ("sage", (678, 128), [(-18, -18), (6, -24), (26, -10), (-12, 10), (12, 14), (28, 6), (-2, -4), (16, -20)], r"\mu_2"),
        ("warm", (612, 232), [(-26, -6), (-8, -16), (16, -12), (-18, 16), (8, 18), (28, 8), (0, 2), (-32, 12)], r"\mu_3"),
    ]
    for col, (mx, my), offsets, label in clusters:
        fill = COLORS[col]
        c.raw(f'<circle cx="{mx}" cy="{my}" r="42" fill="{fill}" fill-opacity="0.09"/>')
        for dx, dy in offsets:
            c.raw(f'<circle cx="{mx + dx}" cy="{my + dy}" r="3.8" fill="{fill}" fill-opacity="0.72"/>')
        c.raw(f'<circle cx="{mx}" cy="{my}" r="6.8" fill="#ffffff" stroke="{fill}" stroke-width="2.0"/>')
        c.raw(f'<circle cx="{mx}" cy="{my}" r="2.8" fill="{fill}"/>')
        c.math(mx + 12, my - 10, label, size=12, color=col)

    return c.save(OUT_DIR / "ml-kmeans-loop-en.svg")


# 16. K-Means Elbow & Limitation
def make_kmeans_elbow() -> Path:
    c = Canvas(760, 266)

    c.text(20, 26, "Elbow Method: Choosing Cluster Count", size=13, color="ink", bold=True)
    c.rich_line(20, 44, ["Increasing", ("math", "K"), "always lowers", ("math", "J"), "; look for diminishing returns"], size=11, color="muted")

    ox, oy, pw, ph = 52, 210, 290, 130
    c.arrow(ox, oy, ox + pw + 10, oy, color="muted", width=1.05)
    c.arrow(ox, oy, ox, oy - ph - 8, color="muted", width=1.05)
    c.rich_line(ox + pw / 2, oy + 36, ["Number of clusters", ("math", "K")], size=11, color="muted", anchor="middle")
    c.math(ox - 10, oy - ph - 2, "J", size=12, color="muted", anchor="end", baseline="central")

    ks, js = [1, 2, 3, 4, 5, 6, 7], [0.92, 0.50, 0.22, 0.16, 0.125, 0.10, 0.085]
    pts = [(ox + (k / 7.5) * pw, oy - j * ph) for k, j in zip(ks, js)]
    c.raw(f'<path d="{_path_from_points(pts)}" fill="none" stroke="{COLORS["accent"]}" stroke-width="2.1" stroke-linecap="round"/>')
    for k, (px, py) in zip(ks, pts):
        is_elbow = k == 3
        c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{5.2 if is_elbow else 3.4}" fill="{COLORS["warm"] if is_elbow else COLORS["accent"]}" stroke="#ffffff" stroke-width="1.3"/>')
        c.math(px, oy + 14, str(k), size=10.5, color="warm" if is_elbow else "muted", anchor="middle")

    ex, ey = pts[2]
    c.rule(ex, ey + 6, ex, oy, color="warm", width=1.0, dashed=True)
    c.rich_line(ex + 14, ey - 16, ["Elbow at", ("math", "K = 3")], size=11.5, color="warm", bold=True)
    c.text(ex + 14, ey - 1, "Flatter drop beyond here", size=10.5, color="muted")

    c.rule(396, 20, 396, 250, color="rule", width=0.8)

    c.text(424, 26, "Geometric Limit: Convex Cluster Assumption", size=13, color="ink", bold=True)
    c.text(424, 44, "Linear Euclidean boundaries slice right through concentric rings", size=11, color="muted")

    rcx, rcy = 582, 152
    c.rule(rcx, 76, rcx, 224, color="warm", width=1.6, dashed=True)
    for n_pts, rx_r, ry_r, ph0 in [(16, 58, 52, 0.12), (10, 22, 20, 0.2)]:
        for i in range(n_pts):
            a = i * (2 * math.pi / n_pts) + ph0
            px, py = rcx + rx_r * math.cos(a), rcy + ry_r * math.sin(a)
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{COLORS["accent"] if px < rcx else COLORS["sage"]}"/>')
    for mx, col in [(rcx - 36, "accent"), (rcx + 36, "sage")]:
        c.raw(f'<circle cx="{mx}" cy="{rcy}" r="6.0" fill="#ffffff" stroke="{COLORS[col]}" stroke-width="2.0"/>')
        c.raw(f'<circle cx="{mx}" cy="{rcy}" r="2.4" fill="{COLORS[col]}"/>')

    c.text(rcx, 240, "Splits both rings in half (use spectral clustering or DBSCAN)", size=10.5, color="warm", anchor="middle", bold=True)

    return c.save(OUT_DIR / "ml-kmeans-elbow-en.svg")


# 17. PCA Geometry
def make_pca_geometry() -> Path:
    c = Canvas(760, 286)

    c.text(20, 26, "Max Variance = Min Reconstruction Error", size=13, color="ink", bold=True)
    c.text(20, 44, "After centering, each point's norm is fixed: longer projection = shorter error", size=10.8, color="muted")

    cx, cy, ang = 204.0, 166.0, math.radians(-26)
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux

    c.rule(cx - 156, cy, cx + 162, cy, color="rule", width=0.8)
    c.rule(cx, cy + 92, cx, cy - 92, color="rule", width=0.8)
    c.raw(f'<line x1="{cx - 148 * ux:.1f}" y1="{cy - 148 * uy:.1f}" x2="{cx + 150 * ux:.1f}" y2="{cy + 150 * uy:.1f}" stroke="{COLORS["sage"]}" stroke-width="2.0" stroke-linecap="round"/>')
    c.arrow(cx, cy, cx + 148 * ux, cy + 148 * uy, color="sage", width=2.2)
    c.arrow(cx, cy, cx - 50 * vx, cy - 50 * vy, color="muted", width=1.5)
    c.rich_line(cx + 150 * ux + 8, cy + 150 * uy - 12, ["PC1", ("math", "u_1")], size=11.5, color="sage", anchor="middle", bold=True)
    c.math(cx - 56 * vx - 10, cy - 56 * vy - 2, "u_2", size=11.5, color="muted", anchor="end", baseline="central")

    raw_pts = [(-112, -16), (-86, 18), (-64, -22), (-42, 12), (-18, -14), (16, 20), (44, -18), (68, 16), (78, -36), (118, 12), (-96, 4), (32, -6), (-26, 24), (96, 8)]
    for idx, (s1, s2) in enumerate(raw_pts):
        px, py = cx + s1 * ux + s2 * vx, cy + s1 * uy + s2 * vy
        proj_x, proj_y = cx + s1 * ux, cy + s1 * uy
        if idx == 8:
            c.raw(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{px:.1f}" y2="{py:.1f}" stroke="{COLORS["ink"]}" stroke-width="1.6"/>')
            c.raw(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{proj_x:.1f}" y2="{proj_y:.1f}" stroke="{COLORS["warm"]}" stroke-width="1.8" stroke-dasharray="3 2"/>')
            ra = 9.0
            c.raw(f'<path d="{_path_from_points([(proj_x - ra*ux, proj_y - ra*uy), (proj_x - ra*ux - ra*vx, proj_y - ra*uy - ra*vy), (proj_x - ra*vx, proj_y - ra*vy)])}" fill="none" stroke="{COLORS["warm"]}" stroke-width="1.15"/>')
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="{COLORS["ink"]}" stroke="#ffffff" stroke-width="1.2"/>')
            c.raw(f'<circle cx="{proj_x:.1f}" cy="{proj_y:.1f}" r="3.6" fill="{COLORS["sage"]}"/>')
            c.math(px - 8, py - 8, "x^{(i)}", size=11.5, color="ink", anchor="end")
            c.math((px + proj_x) / 2 + 12, (py + proj_y) / 2 - 4, "e^{(i)}", size=11.5, color="warm", baseline="central")
        else:
            c.raw(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{proj_x:.1f}" y2="{proj_y:.1f}" stroke="#d4cec4" stroke-width="0.9"/>')
            c.raw(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{COLORS["accent"]}" fill-opacity="0.78"/>')

    c.raw(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{COLORS["ink"]}"/>')
    c.math(cx - 10, cy + 14, "O", size=11, color="muted", anchor="end")
    c.rich_line(204, 266, ["Pythagoras:", ("math", r"\|x^{(i)}\|^2 = \|z^{(i)}\|^2 + \|e^{(i)}\|^2", "ink"), "(LHS fixed)"], size=11, color="body", anchor="middle", gap=2.0)

    c.rule(414, 20, 414, 272, color="rule", width=0.8)

    sx, sy, sw, sh = 442, 68, 298, 198
    c.text(442, 26, "Projection & Linear Reconstruction", size=13, color="ink", bold=True)
    c.rich_line(442, 44, ["Keep top", ("math", "k"), "orthonormal directions in", ("math", "U_k")], size=11.2, color="muted")

    c.raw(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="#f3f0ea"/>')
    tx = sx + 20
    c.text(tx, sy + 28, "① Compress (maximize variance)", size=11.8, color="ink", bold=True)
    c.math(tx + 18, sy + 56, r"z^{(i)} = U_k^T x^{(i)} \in \mathbb{R}^k", size=12.5, color="sage")

    ly = sy + 88
    c.rule(tx + 16, ly, sx + sw - 26, ly, color="sage", width=1.6)
    for offset in [-96, -74, -52, -30, -10, 14, 38, 60, 82, 102]:
        c.raw(f'<circle cx="{sx + sw / 2 + offset:.1f}" cy="{ly}" r="3.6" fill="{COLORS["sage"]}"/>')

    c.rule(tx, sy + 112, sx + sw - 20, sy + 112, color="#dfd9ce", width=0.8)
    c.text(tx, sy + 136, "② Reconstruct (minimize orthogonal residual)", size=11.8, color="ink", bold=True)
    c.math(tx + 18, sy + 164, r"\hat{x}^{(i)} = U_k z^{(i)} = U_k U_k^T x^{(i)} \in \mathbb{R}^d", size=12, color="accent")
    c.text(tx + 18, sy + 186, "Discards only minor orthogonal fluctuations", size=10.5, color="muted")

    return c.save(OUT_DIR / "ml-pca-geometry-en.svg")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in [
        make_error_decomposition,
        make_data_splitting,
        make_classification_eval,
        make_linreg_geometry,
        make_regularization_l1_l2,
        make_logistic_sigmoid_multiclass,
        make_svm_margin,
        make_svm_kernel_trick,
        make_decision_tree_split,
        make_bagging_vs_boosting,
        make_adaboost_loop,
        make_perceptron_xor,
        make_activations,
        make_mlp_backprop,
        make_kmeans_loop,
        make_kmeans_elbow,
        make_pca_geometry,
    ]:
        out = fn()
        print(f"Generated: {out.relative_to(DIAGRAMS_ROOT.parent)}")


if __name__ == "__main__":
    main()
