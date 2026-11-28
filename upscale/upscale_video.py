"""Upscale a video with Real-ESRGAN x2, CPU, resumable.
Only the non-black content strip is upscaled (the rest is pure black bars),
then padded back to a full 2x frame so the downstream pipeline sees the
same layout, just at 2x resolution.

Usage:
  python upscale_video.py <src.mp4> <out.mp4> [--weights ...] [--tile 256]
Frames are extracted to <out>.frames/, upscaled frames to <out>.up/,
so re-running resumes where it left off.
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_realesrgan import load_model, upscale_tiled


def find_content_x(frame_gray, thresh=10):
    col_mean = frame_gray.mean(axis=0)
    cols = np.where(col_mean > thresh)[0]
    if len(cols) == 0:
        return 0, frame_gray.shape[1]
    return int(cols.min()), int(cols.max()) + 1  # exclusive end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--weights', default='weights/RealESRGAN_x2plus.pth')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--pad', type=int, default=16)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(4)

    src = args.src
    out = args.out
    frames_dir = out + '.frames'
    up_dir = out + '.up'
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(up_dir, exist_ok=True)

    # extract frames (only if not already extracted)
    probe = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=r_frame_rate,nb_frames,width,height',
         '-of', 'csv=p=0', src], capture_output=True, text=True)
    print('probe:', probe.stdout.strip(), flush=True)
    # fps as float
    parts = probe.stdout.strip().split(',')
    rate = parts[2]
    num, den = rate.split('/')
    fps = float(num) / float(den)

    existing = [f for f in os.listdir(frames_dir) if f.endswith('.png')]
    if not existing:
        print('extracting frames...', flush=True)
        subprocess.run(['ffmpeg', '-hide_banner', '-y', '-loglevel', 'error',
                        '-i', src, os.path.join(frames_dir, 'f%05d.png')],
                       check=True)
    frame_files = sorted(os.listdir(frames_dir))
    print(f'{len(frame_files)} frames', flush=True)

    # content x-range from first frame
    first = cv2.imread(os.path.join(frames_dir, frame_files[0]),
                       cv2.IMREAD_GRAYSCALE)
    x0, x1 = find_content_x(first)
    print(f'content x: {x0}..{x1} (w={x1 - x0})', flush=True)
    h, w = first.shape
    scale = 2
    W, H = w * scale, h * scale

    model = load_model(args.weights)
    print('model loaded', flush=True)

    done = 0
    for i, fn in enumerate(frame_files):
        up_path = os.path.join(up_dir, fn)
        if os.path.exists(up_path):
            done += 1
            continue
        img_bgr = cv2.imread(os.path.join(frames_dir, fn), cv2.IMREAD_COLOR)
        strip_bgr = img_bgr[:, x0:x1]
        strip_rgb = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        up_rgb = upscale_tiled(model, strip_rgb, tile=args.tile, pad=args.pad)
        up_bgr = cv2.cvtColor((up_rgb * 255.0).round().astype(np.uint8),
                              cv2.COLOR_RGB2BGR)
        # pad back to full 2x frame
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        sh, sw = up_bgr.shape[:2]
        canvas[:, x0 * scale:x0 * scale + sw] = up_bgr
        cv2.imwrite(up_path, canvas)
        done += 1
        if done % 10 == 0 or done == len(frame_files):
            print(f'{done}/{len(frame_files)} frames upscaled', flush=True)

    print('all frames upscaled, reassembling...', flush=True)
    has_audio = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'a',
         '-show_entries', 'stream=index', '-of', 'csv=p=0', src],
        capture_output=True, text=True).stdout.strip() != ''
    cmd = ['ffmpeg', '-hide_banner', '-y', '-loglevel', 'error',
           '-framerate', str(fps), '-i', os.path.join(up_dir, 'f%05d.png')]
    if has_audio:
        cmd += ['-i', src, '-map', '0:v', '-map', '1:a', '-c:a', 'copy']
    cmd += ['-c:v', 'libx264', '-preset', 'slow', '-crf', '16',
            '-pix_fmt', 'yuv420p', '-shortest', out]
    subprocess.run(cmd, check=True)
    print('wrote', out, flush=True)


if __name__ == '__main__':
    main()
