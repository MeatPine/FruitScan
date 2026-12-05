"""Train a four-class YOLO detector from Open Images weights."""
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
