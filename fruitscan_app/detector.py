"""Local YOLO inference. No predictions are fabricated when weights are missing."""
import json
from pathlib import Path
from threading import Lock
from PIL import Image

CLASSES = ('apple', 'banana', 'pear', 'orange')
BASE = Path(__file__).resolve().parent

class ModelUnavailable(RuntimeError):
    pass

class Detector:
    def __init__(self, config_path=BASE / 'settings.json'):
        self.config_path = Path(config_path)
        self.config = json.loads(self.config_path.read_text(encoding='utf-8-sig'))
        self.weights = self.config_path.parent / self.config['weights']
        self.model = None
        self.lock = Lock()

    def status(self):
        return {'available': self.weights.is_file(), 'loaded': self.model is not None,
                'confidence': self.config['confidence'], 'imgsz': self.config['imgsz'],
                'device': self.config['device'], 'weights': self.config['weights']}

    def detect(self, image: Image.Image):
        with self.lock:
            if not self.weights.is_file():
                raise ModelUnavailable('Файл обученных весов не найден. Добавьте models/best.pt.')
            if self.model is None:
                try:
                    from ultralytics import YOLO
                    model = YOLO(str(self.weights))
                    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
                        raise ValueError(f'Unexpected classes: {model.names}')
                    if model.task != 'detect':
                        raise ValueError('Expected object detection weights')
                    self.model = model
                except Exception as exc:
                    raise ModelUnavailable('Не удалось загрузить модель. Проверьте веса, классы и зависимости.') from exc
            c = self.config
            result = self.model.predict(source=image, imgsz=c['imgsz'], conf=c['confidence'],
                                        iou=c['nms_iou'], max_det=c['max_det'], device=c['device'],
                                        verbose=False)[0]
            return [{'class_id': int(k), 'class_name': CLASSES[int(k)], 'confidence': float(s),
                     'bbox': [float(v) for v in b]}
                    for b, s, k in zip(result.boxes.xyxy.cpu().tolist(),
                                      result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist())]
