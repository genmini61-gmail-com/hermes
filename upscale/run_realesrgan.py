"""Minimal Real-ESRGAN x2 inference (RRDBNet), CPU, tiled to save RAM.
Usage: python run_realesrgan.py <in.png> <out.png> [--tile 256] [--pad 16]
"""
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                 num_grow_ch=32, scale=2):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch * scale * scale, num_feat, 3, 1, 1)
        self.body = nn.ModuleList(
            [RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = F.pixel_unshuffle(x, self.scale)
        feat = self.conv_first(feat)
        body_feat = feat
        for block in self.body:
            body_feat = block(body_feat)
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat
        feat = self.lrelu(
            self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(
            self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_model(weights_path, device='cpu'):
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23,
                    num_grow_ch=32, scale=2)
    sd = torch.load(weights_path, map_location=device, weights_only=True)
    params = sd['params_ema'] if 'params_ema' in sd else sd
    model.load_state_dict(params, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def upscale_tile(model, img_rgb):
    """img_rgb: HxWx3 float32 in [0,1]. Returns 2x upscaled HxWx3 float32."""
    t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        out = model(t)
    out = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
    return out


def upscale_tiled(model, img_rgb, tile=256, pad=16, scale=2):
    h, w, _ = img_rgb.shape
    out = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    weight = np.zeros((h * scale, w * scale, 3), dtype=np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            # padded crop (pixel_unshuffle needs even dims: make w/h even)
            py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
            py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
            if (px1 - px0) % 2 == 1:
                if px1 < w:
                    px1 += 1
                else:
                    px0 -= 1
            if (py1 - py0) % 2 == 1:
                if py1 < h:
                    py1 += 1
                else:
                    py0 -= 1
            crop = img_rgb[py0:py1, px0:px1]
            up = upscale_tile(model, crop)
            # where this crop's non-padded region lands in the output
            oy0, ox0 = (y0 - py0) * scale, (x0 - px0) * scale
            oy1, ox1 = oy0 + (y1 - y0) * scale, ox0 + (x1 - x0) * scale
            region = up[oy0:oy1, ox0:ox1]
            out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] += region
            weight[y0 * scale:y1 * scale, x0 * scale:x1 * scale] += 1
    out = out / np.maximum(weight, 1)
    return np.clip(out, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp')
    ap.add_argument('outp')
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--pad', type=int, default=16)
    ap.add_argument('--weights', default='weights/RealESRGAN_x2plus.pth')
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = load_model(args.weights)
    img_bgr = cv2.imread(args.inp, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise SystemExit(f'cannot read {args.inp}')
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    print('input', img_rgb.shape, flush=True)
    up = upscale_tiled(model, img_rgb, tile=args.tile, pad=args.pad)
    print('output', up.shape, flush=True)
    out_bgr = cv2.cvtColor((up * 255.0).round().astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.outp, out_bgr)
    print('wrote', args.outp, flush=True)


if __name__ == '__main__':
    main()
