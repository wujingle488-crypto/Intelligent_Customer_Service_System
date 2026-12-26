# -*- coding: utf-8 -*-
"""把终端文本渲染成清晰的 PNG，便于插入作业文档。"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\consola.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_line(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    if text == "":
        return [""]
    lines: list[str] = []
    current = ""
    for ch in text:
        trial = current + ch
        width = draw.textlength(trial, font=font)
        if width <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = ch
    if current:
        lines.append(current)
    return lines or [""]


def render_text_image(text: str, output: Path, title: str = "运行输出") -> None:
    font = load_font(20)
    title_font = load_font(24)
    padding = 28
    line_gap = 8
    max_text_width = 1400

    dummy = Image.new("RGB", (10, 10), "white")
    dummy_draw = ImageDraw.Draw(dummy)

    wrapped: list[str] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        wrapped.extend(wrap_line(dummy_draw, raw, font, max_text_width))

    line_height = 20 + line_gap
    width = max_text_width + padding * 2
    height = padding * 2 + 48 + max(1, len(wrapped)) * line_height + 12
    image = Image.new("RGB", (width, height), "#1e1e1e")
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, width, 52), fill="#2d2d30")
    draw.text((padding, 12), title, font=title_font, fill="#ffffff")

    y = 68
    for line in wrapped:
        draw.text((padding, y), line, font=font, fill="#d4d4d4")
        y += line_height

    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="文本文件路径")
    parser.add_argument("--output", required=True, help="输出 PNG 路径")
    parser.add_argument("--title", default="运行输出")
    args = parser.parse_args()
    text = Path(args.input).read_text(encoding="utf-8", errors="replace")
    render_text_image(text, Path(args.output), title=args.title)
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
