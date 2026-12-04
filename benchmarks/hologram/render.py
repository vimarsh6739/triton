"""Show a fixed phase mask next to the corresponding simulated screen at each depth."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def write_sweep(output_dir, phase, planes, frames):
    """Write a looping focus-sweep.gif and the native, unannotated far.png."""
    if len(planes) != len(frames) or len(planes) < 2 or planes[0] >= planes[-1]:
        raise ValueError("Pass one screen per depth, ordered from near to far.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    title, label = _font(22), _font(16)
    base = Image.new("L", (704, 420), 19)
    pen = ImageDraw.Draw(base)
    pen.text((30, 20), "Fixed phase mask", fill=242, font=title)
    pen.text((287, 20), "Simulated screen", fill=242, font=title)
    pen.line((255, 25, 255, 391), fill=64)

    turns = np.remainder(np.asarray(phase) / (2 * np.pi), 1.0)
    mask = Image.fromarray(np.rint(255 * turns).astype(np.uint8))
    base.paste(mask.resize((184, 184), Image.Resampling.NEAREST), (35, 102))
    ramp = Image.fromarray(np.linspace(0, 255, 184, dtype=np.uint8)[None, :])
    base.paste(ramp.resize((184, 5)), (35, 304))
    pen.text((35, 315), "0", fill=190, font=label)
    pen.text((219, 315), "2π rad", fill=190, font=label, anchor="ra")

    sweep = []
    for depth, pixels in zip(planes, frames):
        pixels = np.asarray(pixels)
        if pixels.ndim != 2 or pixels.dtype != np.uint8:
            raise ValueError("Screen frames must be two-dimensional uint8 intensities.")
        image = Image.fromarray(pixels)
        canvas = base.copy()
        scale = min(380 / image.width, 310 / image.height)
        width, height = round(image.width * scale), round(image.height * scale)
        canvas.paste(image.resize((width, height), Image.Resampling.NEAREST),
                     (480 - width // 2, 213 - height // 2))
        pen = ImageDraw.Draw(canvas)
        pen.text((674, 24), f"{depth:.1f} mm", fill=226, font=label, anchor="ra")
        pen.line((313, 392, 649, 392), fill=102, width=2)
        x = round(313 + 336 * (depth - planes[0]) / (planes[-1] - planes[0]))
        pen.ellipse((x - 5, 387, x + 5, 397), fill=242)
        sweep.append(canvas)

    Image.fromarray(np.asarray(frames[-1])).save(output_dir / "far.png")
    sequence = sweep + sweep[-2:0:-1]
    duration = [max(40, round(150 / (len(sweep) - 1)) * 10)] * len(sequence)
    duration[0] = 1300
    duration[len(sweep) - 1] = 2200
    sequence[0].save(output_dir / "focus-sweep.gif", save_all=True,
                     append_images=sequence[1:], duration=duration, loop=0)
