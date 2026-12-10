"""
TensorGarden Editorial SVG Primitives (`lg_svg.py`)

Design philosophy (Open-Canvas Editorial / Keynote style):
- Open transparent canvas: no outer card border, no nested container boxes, no drop shadows.
- Structure comes from whitespace, alignment, typography, and delicate hairlines.
- Reserve color and fill strictly for the ONE focal point that carries the insight.
- Compatible with both Light Mode and Dark Mode (via CSS invert + hue-rotate on transparent SVG).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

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
        if ord(ch) > 0x2E80:
            width += font_size * 1.02
        elif mono:
            width += font_size * 0.62
        elif ch in "ilI.,;:!|'\" ":
            width += font_size * 0.34
        elif ch in "mwMW@":
            width += font_size * 0.80
        else:
            width += font_size * 0.56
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
