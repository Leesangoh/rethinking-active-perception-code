#!/usr/bin/env python3
"""Pack the VG-AVS training data: every referenced image downscaled once to the trainer's pixel cap and stored as
JPEG, plus copies of the JSONL files whose image paths point at the packed files.

The trainer caps images at 524,288 pixels anyway (training_common), so downscaling here only moves that step earlier and
reduces the size of the training data. Source images are read relative to ESI_ROOT; paths in the
pack stay relative to the pack root (pass it to the trainers as --data-root).
usage: pack_images.py --data <data dir> --out <pack dir> [--max-pixels 524288]
"""
import argparse, concurrent.futures, json, math
from pathlib import Path

from PIL import Image

from common import ROOT

FILES = ('train_sft', 'val_sft', 'train_states', 'val_states')
IMAGE_KEYS = ('image', 'images')


def packed(rel):
    return 'images/' + str(Path(rel).with_suffix('.jpg'))


def convert(rel, out, max_pixels, quality):
    dest = out / packed(rel)
    if dest.exists():
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(ROOT / rel) as im:
        im = im.convert('RGB')
        scale = math.sqrt(max_pixels / (im.width * im.height))
        if scale < 1:
            im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.BICUBIC)
        im.save(dest, 'JPEG', quality=quality)
    return dest.stat().st_size


def rewrite(value):
    if isinstance(value, str) and value.lower().endswith('.png'):
        return packed(value)
    if isinstance(value, list):
        return [rewrite(v) for v in value]
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True, help='output directory of build_sft.py')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-pixels', type=int, default=524288)
    ap.add_argument('--quality', type=int, default=90)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    images = set()
    for name in FILES:
        src = a.data / f'{name}.jsonl'
        if not src.exists():
            continue
        rows = [json.loads(line) for line in open(src)]
        for row in rows:
            for key in IMAGE_KEYS:
                if key not in row:
                    continue
                v = row[key]
                images.update([v] if isinstance(v, str) else [x for x in (v or []) if isinstance(x, str)])
                row[key] = rewrite(v)
        (a.out / 'data').mkdir(parents=True, exist_ok=True)
        with open(a.out / 'data' / f'{name}.jsonl', 'w') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
    images = sorted(p for p in images if p.lower().endswith('.png'))
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        total = sum(pool.map(lambda p: convert(p, a.out, a.max_pixels, a.quality), images))
    print(f'{len(images)} images packed, {total / 1e9:.2f} GB new -> {a.out}')


if __name__ == '__main__':
    main()
