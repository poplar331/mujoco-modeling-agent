"""Pack rendered showcase sequence frames into 2x2 grid PNG and animated GIF (uses system python)."""

from __future__ import annotations

import shutil
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "showcase"
FRAME_DIR = OUT_DIR / "_frames"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def build_sequence_grid() -> None:
    labels = [
        ("1. Approach Target", "识别并接近目标物 A-01"),
        ("2. IK Descend & Grasp", "解析逆解下降与二指夹持"),
        ("3. Carry & Stabilize", "自动收臂防倾翻搬运"),
        ("4. Place on Drop Zone", "精准投放至蓝色目标区"),
    ]
    cell_w, cell_h = 720, 450
    gap = 16
    canvas = Image.new("RGB", (cell_w * 2 + gap * 3, cell_h * 2 + gap * 3), (242, 245, 249))
    draw = ImageDraw.Draw(canvas)
    font_title = _load_font(22)
    font_sub = _load_font(16)

    for idx in range(4):
        p = FRAME_DIR / f"seq_{idx + 1}.png"
        im = Image.open(p).resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        row, col = divmod(idx, 2)
        x0 = gap + col * (cell_w + gap)
        y0 = gap + row * (cell_h + gap)
        canvas.paste(im, (x0, y0))
        # Dark badge in top-left of each cell
        draw.rounded_rectangle([x0 + 14, y0 + 14, x0 + 290, y0 + 74], radius=8, fill=(20, 42, 74))
        draw.text((x0 + 26, y0 + 20), labels[idx][0], fill=(240, 178, 56), font=font_title)
        draw.text((x0 + 26, y0 + 48), labels[idx][1], fill=(240, 245, 252), font=font_sub)

    canvas.save(OUT_DIR / "03_grasp_sequence.png")
    print("Saved 03_grasp_sequence.png")


def build_gif() -> None:
    stack_path = FRAME_DIR / "gif_stack.npy"
    if not stack_path.exists():
        print("No gif_stack.npy found, skipping GIF")
        return
    frames = np.load(stack_path)
    # Subsample if very long to keep file size reasonable (~2-4 MB)
    if len(frames) > 120:
        idx = np.linspace(0, len(frames) - 1, 120, dtype=int)
        frames = frames[idx]
    imageio.mimsave(OUT_DIR / "demo_pick_place.gif", list(frames), fps=15, loop=0)
    print(f"Saved demo_pick_place.gif ({len(frames)} frames)")


def main() -> None:
    build_sequence_grid()
    build_gif()
    if FRAME_DIR.exists():
        shutil.rmtree(FRAME_DIR)
        print("Cleaned _frames/")


if __name__ == "__main__":
    main()
