"""
TensorGarden Editorial SVG Primitives (`lg_svg.py`)

Design philosophy (Open-Canvas Editorial / Keynote style):
- Open transparent canvas: no outer card border, no nested container boxes, no drop shadows.
- Structure comes from whitespace, alignment, typography, and delicate hairlines.
- Reserve color and fill strictly for the ONE focal point that carries the insight.
- Compatible with both Light Mode and Dark Mode (via CSS invert + hue-rotate on transparent SVG).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
from xml.sax.saxutils import escape

_DIAGRAMS_DIR = Path(__file__).resolve().parent
_MATH_CACHE_PATH = _DIAGRAMS_DIR / ".math_cache.json"
_TEX_WORKER_PATH = _DIAGRAMS_DIR / "tex_to_svg.mjs"
_MATH_CACHE: dict[str, dict] | None = None
_MATH_CACHE_DIRTY = False
_TEX_PROC: subprocess.Popen[str] | None = None


def _load_math_cache() -> dict[str, dict]:
    global _MATH_CACHE
    if _MATH_CACHE is None:
        if _MATH_CACHE_PATH.exists():
            try:
                _MATH_CACHE = json.loads(_MATH_CACHE_PATH.read_text(encoding="utf-8"))
            except Exception:
                _MATH_CACHE = {}
        else:
            _MATH_CACHE = {}
    return _MATH_CACHE


def _save_math_cache() -> None:
    global _MATH_CACHE_DIRTY
    if _MATH_CACHE_DIRTY and _MATH_CACHE is not None:
        _MATH_CACHE_PATH.write_text(
            json.dumps(_MATH_CACHE, ensure_ascii=False), encoding="utf-8"
        )
        _MATH_CACHE_DIRTY = False


def _shutdown_tex_worker() -> None:
    global _TEX_PROC
    _save_math_cache()
    if _TEX_PROC is not None:
        try:
            if _TEX_PROC.stdin:
                _TEX_PROC.stdin.close()
            _TEX_PROC.wait(timeout=2)
        except Exception:
            _TEX_PROC.kill()
        _TEX_PROC = None


atexit.register(_shutdown_tex_worker)


def _get_tex_worker() -> subprocess.Popen[str]:
    global _TEX_PROC
    if _TEX_PROC is None or _TEX_PROC.poll() is not None:
        node_bin = shutil.which("node") or "/opt/homebrew/bin/node"
        _TEX_PROC = subprocess.Popen(
            [node_bin, str(_TEX_WORKER_PATH)],
            cwd=str(_DIAGRAMS_DIR.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PATH": f"/opt/homebrew/bin:{os.environ.get('PATH', '')}"},
        )
    return _TEX_PROC


def render_tex_svg(tex: str, display: bool = False) -> dict:
    """Render a LaTeX expression to cached pure-SVG vector paths via MathJax."""
    global _MATH_CACHE_DIRTY
    cache = _load_math_cache()
    key = f"{'D' if display else 'I'}:{tex}"
    if key in cache:
        return cache[key]
    proc = _get_tex_worker()
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps({"tex": tex, "display": display}, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    resp_line = proc.stdout.readline()
    if not resp_line:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"tex_to_svg worker exited unexpectedly: {err}")
    data = json.loads(resp_line)
    if "error" in data:
        raise RuntimeError(f"TeX render error for {tex!r}: {data['error']}")
    cache[key] = data
    _MATH_CACHE_DIRTY = True
    return data

FONT_SANS = (
    "'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', "
    "'Microsoft YaHei', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
FONT_MONO = (
    "'SF Mono', 'JetBrains Mono', 'LXGW WenKai Mono TC', "
    "Menlo, Monaco, Consolas, 'PingFang SC', monospace"
)

COLORS = {
    "ink": "#242424",
    "body": "#4c4c4c",
    "muted": "#8c8780",
    "rule": "#dedad2",
    "accent": "#284b63",
    "sage": "#3b7668",
    "warm": "#b8563a",
}


@dataclass(frozen=True)
class ChipStyle:
    fill: str
    text: str
    stroke: str | None = None
    bold: bool = False


# Borderless by default: subtle wash for ordinary tokens, clear tint only for focal points.
CHIP_STYLES: dict[str, ChipStyle] = {
    "plain": ChipStyle(fill="#efede8", text="#2f2f2f"),
    "ghost": ChipStyle(fill="none", text="#4c4c4c", stroke="#d8d3ca"),
    "accent": ChipStyle(fill="#e2edf2", text="#1f4258", bold=True),
    "sage": ChipStyle(fill="#dff0eb", text="#23574b", bold=True),
    "warm": ChipStyle(fill="#f8e8e2", text="#9a3f25", bold=True),
    "solid_sage": ChipStyle(fill="#3b7668", text="#ffffff", bold=True),
    "solid_accent": ChipStyle(fill="#284b63", text="#ffffff", bold=True),
}


def estimate_text_width(text: str, font_size: float = 13.0, mono: bool = False) -> float:
    width = 0.0
    for ch in text:
        code = ord(ch)
        if code > 0x2E80 or (0x2460 <= code <= 0x24FF) or (0x2190 <= code <= 0x21FF):
            width += font_size * 1.04
        elif mono:
            width += font_size * 0.62
        elif ch in "ilI.,;:!|'\" ()[]":
            width += font_size * 0.30
        elif ch in "mwMW@":
            width += font_size * 0.78
        elif ch.isupper():
            width += font_size * 0.64
        else:
            width += font_size * 0.49
    return width


class Canvas:
    """Open, borderless SVG canvas."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self._elements: list[str] = []

    def raw(self, fragment: str) -> None:
        self._elements.append(fragment)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        size: float = 13,
        color: str = "body",
        anchor: str = "start",
        bold: bool = False,
        mono: bool = False,
        baseline: str = "alphabetic",
        letter_spacing: float | None = None,
    ) -> None:
        fill = COLORS.get(color, color)
        font = FONT_MONO if mono else FONT_SANS
        weight = "600" if bold else "400"
        ls = f' letter-spacing="{letter_spacing}"' if letter_spacing is not None else ""
        self._elements.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{escape(font)}" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}" dominant-baseline="{baseline}"{ls}>{escape(content)}</text>'
        )

    def math(
        self,
        x: float,
        y: float,
        tex: str,
        *,
        size: float = 13.0,
        color: str = "ink",
        anchor: str = "start",
        baseline: str = "alphabetic",
        display: bool = False,
    ) -> tuple[float, float]:
        """Render a LaTeX formula as crisp self-contained SVG vector paths; returns (w_px, h_px)."""
        fill = COLORS.get(color, color)
        data = render_tex_svg(tex, display=display)
        vx, vy, vw, vh = data["viewBox"]
        # 1em = 1000 MathJax units; 1.06 matches PingFang SC visual cap-height cleanly
        scale = (size * 1.06) / 1000.0
        w_px = vw * scale
        h_px = vh * scale

        if anchor == "middle":
            tx = x - (vx + vw / 2.0) * scale
        elif anchor == "end":
            tx = x - (vx + vw) * scale
        else:
            tx = x - vx * scale

        if baseline == "central":
            ty = y - (vy + vh / 2.0) * scale
        else:
            ty = y

        inner = data["inner"].replace("currentColor", fill)
        self._elements.append(
            f'<g transform="translate({tx:.2f},{ty:.2f}) scale({scale:.5f})">{inner}</g>'
        )
        return w_px, h_px

    def math_chip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        tex: str,
        *,
        style: str = "plain",
        font_size: float = 13.0,
        rx: float = 6,
    ) -> tuple[float, float]:
        """Borderless tinted chip containing a centered LaTeX formula; returns (cx, cy)."""
        s = CHIP_STYLES[style]
        stroke_attr = f' stroke="{s.stroke}" stroke-width="0.9"' if s.stroke else ""
        self._elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{s.fill}"{stroke_attr}/>'
        )
        cx, cy = x + w / 2.0, y + h / 2.0
        self.math(cx, cy, tex, size=font_size, color=s.text, anchor="middle", baseline="central")
        return cx, cy

    def rich_line(
        self,
        x: float,
        y: float,
        parts: list[str | tuple],
        *,
        size: float = 12.0,
        color: str = "ink",
        anchor: str = "start",
        bold: bool = False,
        baseline: str = "alphabetic",
        gap: float = 2.5,
    ) -> float:
        """
        Render a single line mixing prose strings and LaTeX math on a unified baseline.
        Each item in `parts` is either:
          - a str (rendered with FONT_SANS)
          - ("math", tex) or ("math", tex, color_override)
          - ("text", content, color_override) or ("text", content, color_override, bold_override)
        Returns total rendered width in px.
        """
        measured: list[tuple[str, str, float, str, bool]] = []
        math_scale = (size * 1.06) / 1000.0
        for item in parts:
            if isinstance(item, str):
                w = estimate_text_width(item, size, mono=False)
                measured.append(("text", item, w, color, bold))
            elif item[0] == "math":
                tex = item[1]
                col = item[2] if len(item) > 2 else color
                data = render_tex_svg(tex, display=False)
                w = data["viewBox"][2] * math_scale
                measured.append(("math", tex, w, col, False))
            elif item[0] == "text":
                txt = item[1]
                col = item[2] if len(item) > 2 else color
                b = item[3] if len(item) > 3 else bold
                w = estimate_text_width(txt, size, mono=False)
                measured.append(("text", txt, w, col, b))
            else:
                raise ValueError(f"Unsupported rich_line part: {item!r}")

        total_w = sum(m[2] for m in measured) + gap * max(0, len(measured) - 1)
        if anchor == "middle":
            cur_x = x - total_w / 2.0
        elif anchor == "end":
            cur_x = x - total_w
        else:
            cur_x = x

        y_base = y + 0.36 * size if baseline == "central" else y
        for idx, (kind, val, w, col, b) in enumerate(measured):
            if kind == "text":
                self.text(cur_x, y_base, val, size=size, color=col, anchor="start", bold=b, baseline="alphabetic")
            else:
                self.math(cur_x, y_base, val, size=size, color=col, anchor="start", baseline="alphabetic")
            cur_x += w + (gap if idx < len(measured) - 1 else 0.0)
        return total_w

    def rule(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = "rule",
        width: float = 0.9,
        dashed: bool = False,
    ) -> None:
        stroke = COLORS.get(color, color)
        dash = ' stroke-dasharray="3.5 3.5"' if dashed else ""
        self._elements.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{dash}/>'
        )

    def chip(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        style: str = "plain",
        font_size: float = 13.5,
        mono: bool = True,
        rx: float = 4,
    ) -> tuple[float, float]:
        """Borderless tinted token chip; returns (cx, cy)."""
        s = CHIP_STYLES[style]
        stroke_attr = f' stroke="{s.stroke}" stroke-width="0.9"' if s.stroke else ""
        self._elements.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{s.fill}"{stroke_attr}/>'
        )
        cx, cy = x + w / 2, y + h / 2
        self.text(
            cx,
            cy,
            text,
            size=font_size,
            color=s.text,
            anchor="middle",
            bold=s.bold,
            mono=mono,
            baseline="central",
        )
        return cx, cy

    def token_row(
        self,
        x: float,
        y: float,
        tokens: list[tuple[str, str]] | list[str],
        *,
        height: float = 28,
        gap: float = 5,
        min_width: float = 26,
        pad_x: float = 9,
        font_size: float = 13.5,
        mono: bool = True,
        default_style: str = "plain",
    ) -> tuple[float, list[tuple[float, float, float]]]:
        """Lay out a horizontal row of borderless token chips."""
        cur_x = x
        boxes: list[tuple[float, float, float]] = []
        for item in tokens:
            label, style = item if isinstance(item, tuple) else (item, default_style)
            w = max(min_width, estimate_text_width(label, font_size, mono=mono) + pad_x * 2)
            cx, _ = self.chip(cur_x, y, w, height, label, style=style, font_size=font_size, mono=mono)
            boxes.append((cur_x, w, cx))
            cur_x += w + gap
        return (cur_x - gap if boxes else x), boxes

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        *,
        color: str = "muted",
        width: float = 1.25,
        dashed: bool = False,
        curve: float = 0.0,
        label: str | None = None,
        label_dy: float = -8,
        label_mono: bool = False,
    ) -> None:
        stroke = COLORS.get(color, color)
        marker_id = f"arr-{color}" if color in COLORS else "arr-muted"
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        if curve == 0.0:
            self._elements.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{stroke}" stroke-width="{width}"{dash} marker-end="url(#{marker_id})"/>'
            )
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        else:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + curve
            self._elements.append(
                f'<path d="M {x1:.1f} {y1:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2:.1f}" '
                f'fill="none" stroke="{stroke}" stroke-width="{width}"{dash} marker-end="url(#{marker_id})"/>'
            )
            my = (y1 + y2) / 2 + curve * 0.5

        if label:
            self.text(mx, my + label_dy, label, size=11.5, color=color, anchor="middle", mono=label_mono)

    def bracket_under(
        self,
        x1: float,
        x2: float,
        y: float,
        *,
        depth: float = 6,
        color: str = "sage",
        label: str | None = None,
        label_mono: bool = True,
    ) -> None:
        """Delicate open bracket underneath a span of tokens."""
        stroke = COLORS.get(color, color)
        path = (
            f"M {x1:.1f} {y:.1f} L {x1:.1f} {y + depth:.1f} "
            f"L {x2:.1f} {y + depth:.1f} L {x2:.1f} {y:.1f}"
        )
        self._elements.append(
            f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="1.15" stroke-linecap="round"/>'
        )
        if label:
            self.text(
                (x1 + x2) / 2,
                y + depth + 14,
                label,
                size=11,
                color=color,
                anchor="middle",
                mono=label_mono,
                bold=True,
            )

    def bar(
        self,
        x: float,
        y: float,
        label_w: float,
        max_bar_w: float,
        height: float,
        value: float,
        max_value: float,
        label: str,
        value_text: str,
        *,
        color: str = "muted",
        highlight: bool = False,
        mono_label: bool = True,
    ) -> None:
        """Tufte-style minimal horizontal bar without heavy background track."""
        fill = COLORS.get(color, color)
        bar_x = x + label_w
        bar_w = max(3.0, max_bar_w * (value / max_value)) if max_value > 0 else 0.0
        cy = y + height / 2

        self.text(
            bar_x - 10,
            cy,
            label,
            size=12.5,
            color="ink" if highlight else "muted",
            anchor="end",
            bold=highlight,
            mono=mono_label,
            baseline="central",
        )
        self._elements.append(
            f'<rect x="{bar_x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{height:.1f}" '
            f'rx="2.5" fill="{fill}" fill-opacity="{0.9 if highlight else 0.32}"/>'
        )
        self.text(
            bar_x + bar_w + 8,
            cy,
            value_text,
            size=12,
            color=color if highlight else "muted",
            anchor="start",
            bold=highlight,
            mono=True,
            baseline="central",
        )

    def _defs(self) -> str:
        markers = []
        for name, hex_color in COLORS.items():
            markers.append(
                f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8" refY="5" '
                f'markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">'
                f'<path d="M 1 1.5 L 8.5 5 L 1 8.5" fill="none" stroke="{hex_color}" '
                f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
                f"</marker>"
            )
        return "<defs>\n  " + "\n  ".join(markers) + "\n</defs>"

    def render(self) -> str:
        body = "\n  ".join(self._elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" role="img">\n'
            f"{self._defs()}\n"
            f"  {body}\n"
            f"</svg>\n"
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.render(), encoding="utf-8")
        return out
