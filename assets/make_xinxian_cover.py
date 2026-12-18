#!/usr/bin/env python3

"""Cover: 溺爱 · Adored — seg16 (titles-100 #14, next after #13 偏爱).

Based on the make_cover_b.py / make_v3_cover.py template (same style as the
series covers): 1280x720, warm-dark gradient, right hero panel (560px,
flush right), big serif title, English name, tagline, "for my ..." foot
tag with heart, triptych dividers + low play button on the hero panel.

Hero = 2x source first frame at t=0 (content box detected on the 2x frame).

Usage: python3 make_weiyi_cover.py [--out cover.png] [--hero xinxian_hero.jpg]

"""

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASSETS = "/workspaces/hermes/assets"

SRC = f"{ASSETS}/seg18_source_esrgan2x.mp4"

HERO = f"{ASSETS}/xinxian_hero.jpg"

W, H = 1280, 720

SANS_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

SERIF_BOLD = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"

TITLE_CN = "心弦"

TITLE_EN = "THE HEARTSTRINGS"

TAGLINE = "拨动心弦 · 一眼万年"

FOOT = "for the heartstrings"


# warm-dark palette (matching the series covers)

DARK = (12, 14, 18)

MID = (42, 44, 52)

ACCENT = (120, 210, 255)

SOFT = (230, 235, 240)

WHITE = (255, 255, 255)


def font(p, s):

    return ImageFont.truetype(p, s)


def detect_content_box(frame_path):

    """Bounding box of non-black columns (content between black bars)."""

    a = np.asarray(Image.open(frame_path).convert("L"))

    col = (a > 16).mean(axis=0)

    xs = np.where(col > 0.5)[0]

    if len(xs) == 0:

        return (0, 0, a.shape[1], a.shape[0])

    return (int(xs[0]), 0, int(xs[-1]) - int(xs[0]) + 1, a.shape[0])


def extract_hero_frame(video, at=0.0):

    """First frame at t=0 of the 2x source, cropped to its content box."""

    tmp = "/tmp/xinxian_first_frame.png"

    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", str(at), "-i", video,
         "-frames:v", "1", tmp],
        check=True,
    )

    x, y, w, h = detect_content_box(tmp)

    print(f"content box on 2x frame: x={x}..{x + w - 1} (w={w}), y={y}..{y + h - 1} (h={h})")

    hero = Image.open(tmp).convert("RGB").crop((x, y, x + w, y + h))

    hero.save(HERO, "JPEG", quality=92)

    return hero


def load_hero(path):

    return Image.open(path).convert("RGB")


def cover_crop_offset(img, tw, th, yoff=0.0):

    iw, ih = img.size

    s = max(tw / iw, th / ih)

    nw, nh = int(iw * s + 0.5), int(ih * s + 0.5)

    img2 = img.resize((nw, nh), Image.LANCZOS)

    left = (nw - tw) // 2

    top = int((nh - th) * (0.5 + yoff))

    top = max(0, min(top, nh - th))

    return img2.crop((left, top, left + tw, top + th))


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--out", default=None, help="cover output path (PNG)")

    ap.add_argument("--hero", default=None, help="hero image (default: extract from 2x source t=0)")

    ap.add_argument("--source", default=SRC)

    args = ap.parse_args()


    if args.hero:

        hero_src = load_hero(args.hero)

    else:

        try:

            hero_src = extract_hero_frame(args.source, 0.0)

        except Exception as e:

            print(f"hero extraction failed ({e}); using {HERO}")

            hero_src = load_hero(HERO)


    # ---- warm-dark gradient base ----

    base = Image.new("RGB", (W, H), DARK)

    bd = ImageDraw.Draw(base)

    for yy in range(H):

        t = yy / (H - 1)

        bd.line([(0, yy), (W, yy)],
                fill=tuple(int(DARK[i] + (MID[i] - DARK[i]) * t) for i in range(3)))

    canvas = base


    # ---- RIGHT hero panel (fixed 560px, flush to right edge) ----

    hero_w = 560  # EXACT MATCH series cover - fixed 560px panel width

    hero_x = W - hero_w  # flush to right edge - solid panel, no gap

    hero = cover_crop_offset(hero_src, hero_w, H, yoff=-0.02)

    hero_rgba = hero.convert("RGBA")

    ax = np.concatenate([np.linspace(0, 1, 48) ** 1.5, np.ones(hero_w - 48)])

    alpha = np.tile((ax * 255).astype("uint8"), (H, 1))

    mask = Image.fromarray(alpha, "L")

    canvas.paste(hero_rgba, (hero_x, 0), mask)


    draw = ImageDraw.Draw(canvas, "RGBA")


    # (left edge of hero is already feathered via alpha mask above - no hard seam needed)


    # ---- top kicker ----

    kicker_font = font(SANS_BOLD, 30)

    draw.rounded_rectangle([(70, 88), (104, 126)], radius=8, fill=ACCENT)

    draw.text((118, 88), "COOL · DARK VIBES", font=kicker_font, fill=SOFT)


    # ---- big title ----

    title_font = font(SERIF_BOLD, 190)

    draw.text((62, 148), TITLE_CN, font=title_font, fill=WHITE)

    en_font = font(SANS_BOLD, 78)

    draw.text((68, 392), TITLE_EN, font=en_font, fill=ACCENT)


    # rule

    draw.line([(70, 496), (520, 496)], fill=WHITE + (90,), width=3)


    # tagline

    tag_font = font(SANS_BOLD, 38)

    draw.text((68, 516), TAGLINE, font=tag_font, fill=SOFT)


    # little sparkles (keep within text zone)

    for sx, sy, ss in [(480, 180, 18), (520, 300, 14)]:

        draw.line([(sx - ss, sy), (sx + ss, sy)], fill=ACCENT, width=6)

        draw.line([(sx, sy - ss), (sx, sy + ss)], fill=ACCENT, width=6)


    # ---- "for the one I adore" tag under the tagline ----

    def heart(cx, cy, s, col):

        pts = []

        for t in range(0, 315):

            th = t * math.pi / 180.0

            pts.append((cx + s * 16 * math.sin(th) ** 3,
                        cy - s * (13 * math.cos(th) - 5 * math.cos(2 * th)
                                  - 2 * math.cos(3 * th) - math.cos(4 * th))))

        draw.polygon(pts, fill=col)


    tag2_font = font(SANS_BOLD, 30)

    draw.text((68, 570), FOOT, font=tag2_font, fill=SOFT)

    tb = draw.textbbox((0, 0), FOOT, font=tag2_font)

    heart(68 + (tb[2] - tb[0]) + 34, 588, 2.4, ACCENT)


    # ---- triptych motif: 2 dividers => 3 equal panels ----

    for k in range(1, 3):

        lx = hero_x + hero_w * k // 3

        draw.line([(lx, 0), (lx, H)], fill=(60, 40, 34, 130), width=8)

        draw.line([(lx, 0), (lx, H)], fill=(255, 255, 255, 235), width=3)


    # ---- play button centered on the photo panel, placed low to avoid the face ----

    pcx, pcy, pr = hero_x + hero_w // 2, int(H * 0.72), 56

    draw.ellipse([pcx - pr - 4, pcy - pr - 4, pcx + pr + 4, pcy + pr + 4],
                 fill=(10, 12, 16, 130))

    draw.ellipse([pcx - pr, pcy - pr, pcx + pr, pcy + pr],
                 fill=(255, 255, 255, 235))

    draw.polygon([(pcx - 18, pcy - 27), (pcx - 18, pcy + 27), (pcx + 30, pcy)],
                 fill=ACCENT)


    # subtle vignette (darken edges)

    arr = np.asarray(canvas).astype(np.float32)

    yy, xx = np.mgrid[0:H, 0:W]

    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)

    factor = 1 - 0.30 * np.clip(d - 0.75, 0, 1) ** 2

    canvas = Image.fromarray((arr * factor[..., None]).astype("uint8"))


    out = args.out or f"{ASSETS}/cover_xinxian.png"

    canvas.save(out, "PNG")

    canvas.convert("RGB").save(out.replace(".png", ".jpg"), "JPEG", quality=92)

    print(f"cover saved: {out}")

    print(f"cover jpg saved: {out.replace('.png', '.jpg')}")


if __name__ == "__main__":

    main()
