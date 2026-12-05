"""Build a portable public-development training snapshot from prepare_fruits_v2.py output.
Run from FruitScan: python pack_training.py
No images are newly annotated here. Keep this separate from the reviewed hackathon dataset.
"""
import csv
import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'datasets' / 'prepared_v2'
OUT = ROOT / 'training_pack'
ARCHIVE = ROOT / 'FruitScan_training.zip'
NAMES = ['apple', 'banana', 'pear', 'orange']
TRAINER = r'''"""Train a four-class YOLO detector from Open Images weights."""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--model', default='yolov8m-oiv7.pt')
    p.add_argument('--name', default='baseline')
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    import torch
    import ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():
        sys.exit('CUDA unavailable. Install CUDA-enabled PyTorch before training.')
    root = Path(__file__).resolve().parent
    dataset = root / 'data'
    yaml = dataset / 'data.yaml'
    if not (dataset / 'images' / 'train').is_dir() or not (dataset / 'images' / 'val').is_dir():
        sys.exit('Missing dataset directories.')
    yaml.write_text('path: ' + json.dumps(dataset.as_posix()) + '\ntrain: images/train\nval: images/val\nnames:\n  0: apple\n  1: banana\n  2: pear\n  3: orange\n', encoding='utf-8')
    print('Python:', sys.version, '\nPyTorch:', torch.__version__, '\nCUDA:', torch.version.cuda,
          '\nGPU:', torch.cuda.get_device_name(0), '\nUltralytics:', ultralytics.__version__, flush=True)
    model = YOLO(args.model)
    model.train(data=str(yaml), epochs=args.epochs, imgsz=640, batch=args.batch,
                device=0, workers=args.workers, seed=42, deterministic=True,
                patience=8, save=True, save_period=5, plots=True,
                project=str(root / 'runs'), name=args.name, exist_ok=False,
                max_det=300)
    print('Run directory:', model.trainer.save_dir, flush=True)
    print('Best weights:', Path(model.trainer.save_dir) / 'weights' / 'best.pt', flush=True)


if __name__ == '__main__':
    main()
'''


def labels_for(path):
    labels = []
    for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c, x, y, w, h = int(c), *map(float, (x, y, w, h))
        if c not in range(4) or not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            raise ValueError(f'Invalid class or coordinates, line {i}')
        if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
            raise ValueError(f'Box outside image, line {i}')
        labels.append(c)
    if not labels:
        raise ValueError('Empty label in this positive-only development snapshot')
    return labels


def main():
    if OUT.exists() or ARCHIVE.exists():
        raise SystemExit('training_pack or FruitScan_training.zip already exists. Move it away before rebuilding.')
    with (SOURCE / 'sources.csv').open(encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f))
    accepted, problems, hashes = [], [], set()
    counts, images = Counter(), Counter()
    for r in records:
        try:
            name, old = r['filename'], r['split']
            if Path(name).name != name or old not in ('train','val'):
                raise ValueError('Unexpected manifest entry')
            im = SOURCE / 'images' / old / name
            lab = SOURCE / 'labels' / old / (im.stem + '.txt')
            with Image.open(im) as picture:
                picture.verify()
            digest = hashlib.sha256(im.read_bytes()).hexdigest()
            if digest != r['sha256']:
                raise ValueError('Image differs from source manifest')
            if digest in hashes:
                raise ValueError('Duplicate image hash')
            classes = labels_for(lab)
            # Keep source test split out of fine-tuning, and preserve existing val.
            new = 'val' if r['source'] == 'openimages_test' or old == 'val' else 'train'
            hashes.add(digest)
            accepted.append((r, im, lab, new))
            images[new] += 1
            counts.update((new,c) for c in classes)
        except Exception as e:
            problems.append(f"{r.get('filename')}: {e}")
    print('Images checked:', len(records), 'Errors:', len(problems), flush=True)
    if problems:
        print('\n'.join(problems[:40]))
        raise SystemExit('Fix the errors before packing. No data copied.')
    for split in ('train','val'):
        print(split, images[split], {n: counts[split,c] for c,n in enumerate(NAMES)}, flush=True)
        if not all(counts[split,c] for c in range(4)):
            raise SystemExit('Missing class in split. No data copied.')
    for split in ('train','val'):
        for kind in ('images','labels'):
            (OUT/'data'/kind/split).mkdir(parents=True, exist_ok=True)
    rows = []
    for r, im, lab, split in accepted:
        shutil.copy2(im, OUT/'data'/'images'/split/im.name)
        shutil.copy2(lab, OUT/'data'/'labels'/split/lab.name)
        rows.append(dict(r, split=split))
    with (OUT/'data'/'sources.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=['filename','split','source','original','sha256']); writer.writeheader(); writer.writerows(rows)
    (OUT/'data'/'data.yaml').write_text('train: images/train\nval: images/val\nnames:\n  0: apple\n  1: banana\n  2: pear\n  3: orange\n', encoding='utf-8')
    (OUT/'train_model.py').write_text(TRAINER, encoding='utf-8')
    (OUT/'DATA_NOTES.txt').write_text('Public development data only. Open Images test is held out from fine-tuning; all original validation remains validation. Exact image hashes checked. No visual review, negative examples, near-duplicate screening, or independent qualifying self-annotated set claimed.\nSources: Kaggle mbkinaci/fruit-images-for-object-detection; Hugging Face sirunchained/fruit-dataset-annotation; Open Images V7 (V6/V5 bounding box files). Pretrained model: Ultralytics YOLOv8m Open Images V7.\n', encoding='utf-8')
    with zipfile.ZipFile(ARCHIVE,'w',compression=zipfile.ZIP_STORED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(OUT))
    print('Archive:', ARCHIVE, 'Size MiB:', round(ARCHIVE.stat().st_size/1024**2,1), flush=True)

if __name__ == '__main__':
    main()
