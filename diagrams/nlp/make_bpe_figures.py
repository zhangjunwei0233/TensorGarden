"""Generate open-canvas editorial SVG diagrams for the BPE Tokenizer note."""

from __future__ import annotations

from pathlib import Path
import sys

DIAGRAMS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIAGRAMS_ROOT))

from lg_svg import Canvas, COLORS, FONT_SANS  # noqa: E402

OUT_DIR = DIAGRAMS_ROOT.parent / "content" / "zh" / "NLP" / "assets"


def make_tradeoff() -> Path:
    c = Canvas(680, 174)

    rows = [
        ("整词", [("hugs", "plain")], "序列最短，词表装不完"),
        ("字节", [("h", "plain"), ("u", "plain"), ("g", "plain"), ("s", "plain")], "词表极小，序列被拉长"),
        ("BPE 子词", [("h", "plain"), ("ug", "sage"), ("s", "plain")], "常见片段打包，陌生拼法拆开"),
    ]

    y = 20
    for idx, (name, tokens, note) in enumerate(rows):
        cy = y + 15
        is_focal = idx == 2
        c.text(16, cy, name, size=13.5, color="ink" if is_focal else "muted", bold=is_focal, baseline="central")
        c.token_row(
            120,
            y,
            tokens,
            height=30,
            gap=5,
            min_width=32,
            pad_x=14 if idx == 0 else 10,
            font_size=14,
        )
        c.text(336, cy, note, size=13, color="ink" if is_focal else "body", bold=is_focal, baseline="central")
        if idx < 2:
            c.rule(16, y + 44, 664, y + 44, width=0.75)
        y += 56

    return c.save(OUT_DIR / "bpe-tradeoff.svg")


def make_train_flow() -> Path:
    """
    Hierarchical training diagram:
    - Macro view: Left = dynamic process (entry -> explicit closed loop of Count -> Merge -> Repeat);
                  Right = static persistent entities (Vocab & Merges ledger on a soft borderless sheet).
    - Micro view: Concrete transformation of `hug pug bug bug.` inside the loop.
    """
    c = Canvas(770, 396)

    # ============================================================
    # RIGHT ZONE (Static Data Entities): borderless warm-stone sheet
    # ============================================================
    sx, sy, sw, sh = 534, 18, 222, 360
    c.raw(
        f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" rx="8" fill="#f3f0ea"/>'
    )

    # Table 1: Vocab (clean tabular typography, no boxes around rows)
    tx = sx + 20
    c.text(tx, 46, "词表  Vocab", size=12.5, color="ink", bold=True)
    c.rule(tx, 58, sx + sw - 20, 58, color="#dfd9ce", width=0.8)

    vocab_entries = [
        ("0", "0x00", "body", False),
        ("⋮", "256 个单字节", "muted", False),
        ("255", "0xFF", "body", False),
        ("256", "<|endoftext|>", "warm", False),
    ]
    vy = 80
    for vid, tok, col, is_bold in vocab_entries:
        c.text(tx + 28, vy, vid, size=12, color="muted", anchor="end", mono=True, baseline="central")
        c.text(tx + 44, vy, tok, size=12.5, color=col, mono=(vid != "⋮"), bold=is_bold, baseline="central")
        vy += 28

    # Highlighted newly appended row: 257 -> ug
    row_y = vy - 13
    c.raw(
        f'<rect x="{sx + 10}" y="{row_y}" width="{sw - 20}" height="28" rx="4" fill="#dff0eb"/>'
    )
    c.text(tx + 28, vy + 1, "257", size=12, color="sage", anchor="end", mono=True, bold=True, baseline="central")
    c.text(tx + 44, vy + 1, "ug", size=13, color="sage", mono=True, bold=True, baseline="central")

    # Table 2: Merges
    c.rule(tx, 248, sx + sw - 20, 248, color="#dfd9ce", width=0.8)
    c.text(tx, 276, "合并规则  Merges", size=12.5, color="ink", bold=True)
    c.rule(tx, 288, sx + sw - 20, 288, color="#dfd9ce", width=0.8)

    # Highlighted newly appended rule: #0 (u, g) -> ug
    c.raw(
        f'<rect x="{sx + 10}" y="302" width="{sw - 20}" height="28" rx="4" fill="#dff0eb"/>'
    )
    c.text(tx + 28, 316, "#0", size=12, color="sage", anchor="end", mono=True, bold=True, baseline="central")
    c.text(tx + 44, 316, "(u, g) → ug", size=12.5, color="sage", mono=True, bold=True, baseline="central")

    # ============================================================
    # LEFT ZONE (Dynamic Process): Entry -> Explicit Closed Loop
    # ============================================================

    # --- Entry (outside the loop): Pretokenized bytes ---
    lx = 88
    c.text(lx, 30, "初始切分", size=12, color="muted", bold=True)
    y0 = 46
    c.token_row(lx, y0, [("h", "plain"), ("u", "accent"), ("g", "accent")], height=25, gap=4, min_width=23, pad_x=6, font_size=12.5)
    c.text(lx + 83, y0 + 12.5, "×1", size=11, color="muted", mono=True, baseline="central")

    c.token_row(lx + 114, y0, [("␠", "plain"), ("p", "plain"), ("u", "accent"), ("g", "accent")], height=25, gap=4, min_width=23, pad_x=6, font_size=12.5)
    c.text(lx + 224, y0 + 12.5, "×1", size=11, color="muted", mono=True, baseline="central")

    c.token_row(lx + 254, y0, [("␠", "plain"), ("b", "plain"), ("u", "accent"), ("g", "accent")], height=25, gap=4, min_width=23, pad_x=6, font_size=12.5)
    c.text(lx + 364, y0 + 12.5, "×2", size=11, color="warm", bold=True, mono=True, baseline="central")

    c.token_row(lx + 390, y0, [(".", "plain")], height=25, gap=4, min_width=22, pad_x=6, font_size=12.5)

    # Entry arrow into the loop
    c.arrow(260, 82, 260, 114, color="muted", width=1.35)

    # --- Macro Loop Track (explicit closed cycle on the left) ---
    # Subtle open-wash zone behind the loop steps to anchor macro grouping without heavy borders
    c.raw(
        f'<rect x="68" y="118" width="424" height="248" rx="10" '
        f'fill="#3b7668" fill-opacity="0.045"/>'
    )

    # Explicit return arrow cycling from Step 2 (bottom-left) back up to Step 1 (top-left)
    loop_path = (
        "M 84 322 "
        "L 38 322 "
        "Q 24 322 24 308 "
        "L 24 156 "
        "Q 24 142 38 142 "
        "L 76 142"
    )
    c.raw(
        f'<path d="{loop_path}" fill="none" stroke="{COLORS["sage"]}" '
        f'stroke-width="1.65" stroke-linecap="round" marker-end="url(#arr-sage)"/>'
    )
    # Vertical loop label nestled cleanly beside the return rail
    c.raw(
        f'<text x="15" y="232" font-family="{FONT_SANS}" '
        f'font-size="11.5" font-weight="600" fill="{COLORS["sage"]}" '
        f'text-anchor="middle" transform="rotate(-90 15 232)">循环直到词表达到设定大小</text>'
    )

    # --- Loop Step 1: Count adjacent pairs ---
    c.text(lx, 142, "1  统计相邻对", size=12.5, color="ink", bold=True, baseline="central")

    c.bar(lx, 160, 52, 118, 16, 4, 4, "(u, g)", "4", color="sage", highlight=True)
    c.bar(lx, 184, 52, 118, 13, 2, 4, "(␠, b)", "2", color="muted")
    c.bar(lx, 205, 52, 118, 13, 2, 4, "(b, u)", "2", color="muted")

    c.bar(lx + 216, 161, 52, 58, 13, 1, 4, "(h, u)", "1", color="muted")
    c.bar(lx + 216, 184, 52, 58, 13, 1, 4, "(␠, p)", "1", color="muted")
    c.bar(lx + 216, 205, 52, 58, 13, 1, 4, "(p, u)", "1", color="muted")

    # Flow arrow Step 1 -> Step 2
    c.arrow(260, 232, 260, 266, color="sage", width=1.45)

    # --- Loop Step 2: Merge top pair ---
    c.text(lx, 286, "2  合并最高频对  (u, g) → ug", size=12.5, color="sage", bold=True, baseline="central")

    y2 = 308
    c.token_row(lx, y2, [("h", "plain"), ("ug", "sage")], height=27, gap=4, min_width=24, pad_x=8, font_size=13)
    c.text(lx + 68, y2 + 13.5, "×1", size=11, color="muted", mono=True, baseline="central")

    c.token_row(lx + 104, y2, [("␠", "plain"), ("p", "plain"), ("ug", "sage")], height=27, gap=4, min_width=24, pad_x=8, font_size=13)
    c.text(lx + 198, y2 + 13.5, "×1", size=11, color="muted", mono=True, baseline="central")

    c.token_row(lx + 234, y2, [("␠", "plain"), ("b", "plain"), ("ug", "sage")], height=27, gap=4, min_width=24, pad_x=8, font_size=13)
    c.text(lx + 328, y2 + 13.5, "×2", size=11, color="warm", bold=True, mono=True, baseline="central")

    c.token_row(lx + 362, y2, [(".", "plain")], height=27, gap=4, min_width=23, pad_x=6, font_size=13)

    # ============================================================
    # BRIDGE: Loop -> Static Entities (each iteration writes 1 vocab + 1 merge)
    # ============================================================
    # Branching clean connector from Step 2 right edge (x=492, y=316) to both new rows
    # Break the vertical segment around the "每轮写入" label so no line cuts through text
    c.raw(
        f'<path d="M 492 316 L 512 316 L 512 262" '
        f'fill="none" stroke="{COLORS["sage"]}" stroke-width="1.35"/>'
    )
    c.raw(
        f'<path d="M 512 238 L 512 193 L 528 193" '
        f'fill="none" stroke="{COLORS["sage"]}" stroke-width="1.35" '
        f'marker-end="url(#arr-sage)"/>'
    )
    c.arrow(492, 316, 528, 316, color="sage", width=1.35)
    c.text(512, 250, "每轮写入", size=10.5, color="sage", anchor="middle", bold=True, baseline="central")

    return c.save(OUT_DIR / "bpe-train-flow.svg")


def make_encode_decode() -> Path:
    c = Canvas(720, 206)

    # === Row 1: Encode ===
    c.text(16, 22, "编码", size=12.5, color="ink", bold=True)

    y1 = 38
    c.text(16, y1 + 15, '"hugs"', size=14.5, color="ink", mono=True, bold=True, baseline="central")
    c.arrow(82, y1 + 15, 118, y1 + 15, color="muted")

    end_b, b_boxes = c.token_row(
        126,
        y1,
        [("h", "plain"), ("u", "accent"), ("g", "accent"), ("s", "plain")],
        height=30,
        gap=5,
        min_width=30,
        pad_x=8,
        font_size=13.5,
    )
    c.bracket_under(b_boxes[1][0] + 2, b_boxes[2][0] + b_boxes[2][1] - 2, y1 + 34, depth=5, color="sage", label="#0")

    c.arrow(end_b + 12, y1 + 15, end_b + 90, y1 + 15, color="sage", label="按规则合并", label_dy=-9)

    end_m, _ = c.token_row(
        end_b + 100,
        y1,
        [("h", "plain"), ("ug", "sage"), ("s", "plain")],
        height=30,
        gap=5,
        min_width=30,
        pad_x=9,
        font_size=13.5,
    )

    c.arrow(end_m + 12, y1 + 15, end_m + 62, y1 + 15, color="muted", label="查词表", label_dy=-9)

    c.token_row(
        end_m + 72,
        y1,
        [("104", "plain"), ("257", "sage"), ("115", "plain")],
        height=30,
        gap=5,
        min_width=40,
        pad_x=7,
        font_size=13,
    )

    # Subtle separator
    c.rule(16, 110, 704, 110, width=0.75)

    # === Row 2: Decode ===
    c.text(16, 136, "解码", size=12.5, color="ink", bold=True)

    y2 = 152
    end_id, _ = c.token_row(
        16,
        y2,
        [("104", "plain"), ("257", "sage"), ("115", "plain")],
        height=30,
        gap=5,
        min_width=42,
        pad_x=8,
        font_size=13,
    )
    c.arrow(end_id + 12, y2 + 15, end_id + 74, y2 + 15, color="muted", label="查词表", label_dy=-9)

    end_by, _ = c.token_row(
        end_id + 84,
        y2,
        [("b'h'", "plain"), ("b'ug'", "sage"), ("b's'", "plain")],
        height=30,
        gap=5,
        min_width=44,
        pad_x=8,
        font_size=12.5,
    )
    c.arrow(end_by + 12, y2 + 15, end_by + 74, y2 + 15, color="muted", label="拼接字节", label_dy=-9)

    c.chip(end_by + 84, y2, 78, 30, "b'hugs'", style="plain", font_size=13)
    c.arrow(end_by + 172, y2 + 15, end_by + 236, y2 + 15, color="sage", label="UTF-8", label_dy=-9, label_mono=True)

    c.text(end_by + 246, y2 + 15, '"hugs"', size=14.5, color="ink", mono=True, bold=True, baseline="central")

    return c.save(OUT_DIR / "bpe-encode-decode.svg")


def make_engineering() -> Path:
    """
    Appendix diagram for large-scale BPE training acceleration:
    - Top (Macro): Heap + Inverted Index collaborate to touch only affected pretokens.
    - Bottom (Micro): Local boundary delta updates only the 4 pairs adjacent to a merge.
    """
    c = Canvas(760, 324)

    # ============================================================
    # TOP (Macro): Static index structures (warm-stone) -> Dynamic update (open canvas)
    # ============================================================
    c.text(16, 22, "宏观架构  跳过无关预词，消除全表扫描", size=12.5, color="ink", bold=True)

    # Static structure 1: Lazy Max-Heap (borderless warm-stone sheet)
    c.raw('<rect x="16" y="38" width="186" height="114" rx="8" fill="#f3f0ea"/>')
    c.text(30, 60, "懒删除最大堆", size=12, color="ink", bold=True)
    c.rule(30, 70, 188, 70, color="#dfd9ce", width=0.8)
    c.raw('<rect x="26" y="78" width="166" height="26" rx="4" fill="#dff0eb"/>')
    c.text(36, 91, "top  4  (u, g)", size=12, color="sage", mono=True, bold=True, baseline="central")
    c.text(36, 122, "stale 5  (a, b)  ✗", size=11.5, color="muted", mono=True, baseline="central")
    c.text(36, 140, "O(log P) 取最大值", size=10.5, color="muted", baseline="central")

    # Arrow Heap -> Inverted Index
    c.arrow(206, 94, 248, 94, color="sage", width=1.35, label="核对", label_dy=-8)

    # Static structure 2: Inverted Index (borderless warm-stone sheet)
    c.raw('<rect x="254" y="38" width="218" height="114" rx="8" fill="#f3f0ea"/>')
    c.text(268, 60, "倒排索引  Pair Table", size=12, color="ink", bold=True)
    c.rule(268, 70, 458, 70, color="#dfd9ce", width=0.8)
    c.raw('<rect x="264" y="78" width="198" height="26" rx="4" fill="#dff0eb"/>')
    c.text(274, 91, "(u, g) → 4  {0, 1, 2}", size=11.8, color="sage", mono=True, bold=True, baseline="central")
    c.text(274, 122, "(␠, b) → 2  {2}", size=11.5, color="muted", mono=True, baseline="central")
    c.text(274, 140, "按 pair 直达受影响预词", size=10.5, color="muted", baseline="central")

    # Arrow Inverted Index -> Pretoken updates (open canvas)
    c.arrow(476, 94, 534, 94, color="sage", width=1.35, label="精准定位", label_dy=-8)

    # Right (Dynamic update targets on open canvas — NO background box)
    rx = 544
    c.text(rx, 58, "只更新命中的预词", size=12, color="sage", bold=True)
    c.chip(rx, 72, 196, 24, "pid 0..2  含 (u, g) → 合并", style="sage", font_size=11.5)
    c.chip(rx, 102, 196, 24, "pid 3..N  其余预词 → 跳过", style="plain", font_size=11.5)
    # Feedback arrow back to Inverted Index / Heap
    c.raw(
        f'<path d="M 642 132 L 642 162 L 363 162 L 363 156" '
        f'fill="none" stroke="{COLORS["muted"]}" stroke-width="1.2" stroke-dasharray="4 3" '
        f'marker-end="url(#arr-muted)"/>'
    )
    c.text(502, 174, "仅回写受影响的边界 delta 并 push 新计数", size=11, color="muted", anchor="middle")

    # ============================================================
    # BOTTOM (Micro): Local-Only Boundary Delta
    # ============================================================
    c.rule(16, 194, 744, 194, width=0.8)
    c.text(16, 218, "微观更新  合并 (A, B) 时只改紧邻的 4 个边界对", size=12.5, color="ink", bold=True)

    by = 238
    _, b_before = c.token_row(
        16,
        by,
        [("…", "plain"), ("X", "plain"), ("A", "warm"), ("B", "warm"), ("Y", "plain"), ("…", "plain")],
        height=30,
        gap=5,
        min_width=32,
        pad_x=8,
        font_size=13,
    )
    c.bracket_under(b_before[1][0] + 2, b_before[4][0] + b_before[4][1] - 2, by + 34, depth=5, color="warm", label="- (X, A)   - (B, Y)")

    c.arrow(252, by + 15, 326, by + 15, color="sage", width=1.4, label="合并 (A, B)", label_dy=-9)

    _, b_after = c.token_row(
        336,
        by,
        [("…", "plain"), ("X", "plain"), ("AB", "sage"), ("Y", "plain"), ("…", "plain")],
        height=30,
        gap=5,
        min_width=32,
        pad_x=8,
        font_size=13,
    )
    c.bracket_under(b_after[1][0] + 2, b_after[3][0] + b_after[3][1] - 2, by + 34, depth=5, color="sage", label="+ (X, AB)   + (AB, Y)")

    c.text(558, by + 15, "词内其余位置（…）完全不变", size=12, color="muted", baseline="central")

    return c.save(OUT_DIR / "bpe-engineering.svg")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in (make_tradeoff, make_train_flow, make_encode_decode, make_engineering):
        out = fn()
        print(f"Generated {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
