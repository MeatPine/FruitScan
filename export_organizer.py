"""Convert FruitScan batch predictions to one JSON row per detected object."""
import argparse
import json
from pathlib import Path


def convert(source, destination):
    images = json.loads(source.read_text(encoding='utf-8-sig'))
    rows = []
    seen = set()
    classes = {1: 'apple', 2: 'banana', 3: 'pear', 4: 'orange'}
    for image in images:
        name = image['filename']
        if name in seen:
            raise ValueError(f'Duplicate image: {name}')
        seen.add(name)
        for detection in image['detections']:
            class_id = detection['class_id']
            if classes.get(class_id) != detection['class_name']:
                raise ValueError(f'Class ID/name mismatch: {name}')
            rows.append({
                'id': len(rows) + 1,
                'filename': name,
                'class': detection['class_name'],
                'class_id': class_id,
                'confidence': detection['confidence'],
                'bbox': detection['bbox'],
            })
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Images: {len(images)}; detections: {len(rows)}; output: {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error('Input and output must be different files')
    convert(args.source, args.destination)


if __name__ == '__main__':
    main()
