"""FastAPI + SQLite. Run from repository root: python -m uvicorn fruitscan_app.main:app."""
import csv
import io
import json
import logging
import math
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .detector import CLASSES, Detector, ModelUnavailable

BASE = Path(__file__).resolve().parent
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000
log = logging.getLogger(__name__)


def decode_image(data):
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in ('JPEG', 'PNG'):
                raise ValueError('Поддерживаются только JPEG и PNG.')
            if original.width * original.height > MAX_PIXELS:
                raise ValueError('Изображение слишком большое (максимум 24 Мп).')
            if getattr(original, 'is_animated', False):
                raise ValueError('Загрузите статическую фотографию.')
            img = ImageOps.exif_transpose(original).convert('RGB')
            img.load()
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=95)
        # Inference and saved picture refer to exactly the same decoded pixels.
        encoded = buf.getvalue()
        with Image.open(io.BytesIO(encoded)) as normalized:
            img = normalized.copy()
        return img, encoded
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Не удалось прочитать фотографию.') from exc


def validate_detections(items, width, height):
    result = []
    for item in items:
        k = int(item['class_id'])
        if not 0 <= k < len(CLASSES) or item['class_name'] != CLASSES[k]:
            raise ValueError('Invalid model class')
        s = float(item['confidence'])
        coords = list(map(float, item['bbox']))
        if len(coords) != 4 or not all(math.isfinite(x) for x in [s, *coords]) or not 0 <= s <= 1:
            raise ValueError('Invalid model output')
        x1,y1,x2,y2 = coords
        x1,x2 = max(0,min(width,x1)),max(0,min(width,x2))
        y1,y2 = max(0,min(height,y1)),max(0,min(height,y2))
        if x2 <= x1 or y2 <= y1:
            continue
        result.append({'class_id': k, 'class_name': CLASSES[k], 'confidence': s,
                       'bbox': [x1,y1,x2,y2]})
    return result


def public_record(row):
    objects = json.loads(row['detections'])
    counts = dict.fromkeys(CLASSES, 0)
    for obj in objects:
        counts[obj['class_name']] += 1
    return {'id': row['id'], 'created_at': row['created_at'], 'filename': row['filename'],
            'width': row['width'], 'height': row['height'], 'detections': objects,
            'counts': counts, 'total': len(objects), 'saved': bool(row['saved']),
            'settings': json.loads(row['settings']), 'image_url': f"/api/records/{row['id']}/image"}


def create_app(db_path=None, detector=None):
    db_path = Path(db_path or BASE / 'storage' / 'fruitscan.sqlite3')
    db_path.parent.mkdir(parents=True, exist_ok=True)
    detector = detector if detector is not None else Detector()
    app = FastAPI(title='FruitScan', version='1.0.0')

    @contextmanager
    def db():
        conn = sqlite3.connect(db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    with db() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS records (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, filename TEXT NOT NULL,
            width INTEGER NOT NULL, height INTEGER NOT NULL, image BLOB NOT NULL,
            detections TEXT NOT NULL, settings TEXT NOT NULL, saved INTEGER NOT NULL DEFAULT 0
        )''')
        conn.execute('CREATE INDEX IF NOT EXISTS records_saved_date ON records(saved, created_at)')

    columns = 'id,created_at,filename,width,height,detections,settings,saved'

    def select_record(conn, record_id):
        row = conn.execute(f'SELECT {columns} FROM records WHERE id=?', (record_id,)).fetchone()
        if row is None:
            raise HTTPException(404, 'Запись не найдена.')
        return row

    @app.get('/')
    def index():
        return FileResponse(BASE / 'static' / 'index.html')

    @app.get('/api/status')
    def status():
        return detector.status()

    @app.post('/api/analyze')
    def analyze(file: UploadFile = File(...)):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, 'Максимальный размер файла — 15 МиБ.')
        try:
            image, encoded = decode_image(data)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            objects = validate_detections(detector.detect(image), *image.size)
        except ModelUnavailable as exc:
            log.warning('Model unavailable', exc_info=True)
            raise HTTPException(503, str(exc)) from exc
        except Exception as exc:
            log.exception('Inference failed')
            raise HTTPException(500, 'Ошибка обработки моделью. Проверьте журнал сервера.') from exc
        record_id = uuid.uuid4().hex
        now = datetime.now(timezone.utc)
        filename = (file.filename or 'photo').replace('\\', '/').split('/')[-1][:255]
        with db() as conn:
            conn.execute('DELETE FROM records WHERE saved=0 AND created_at<?',
                         ((now-timedelta(days=1)).isoformat(),))
            conn.execute('INSERT INTO records VALUES (?,?,?,?,?,?,?,?,0)',
                         (record_id, now.isoformat(), filename, *image.size, encoded,
                          json.dumps(objects), json.dumps(detector.status())))
            return public_record(select_record(conn, record_id))

    @app.post('/api/records/{record_id}/save')
    def save(record_id: str):
        with db() as conn:
            select_record(conn, record_id)
            conn.execute('UPDATE records SET saved=1 WHERE id=?', (record_id,))
            return public_record(select_record(conn, record_id))

    @app.get('/api/records')
    def history():
        with db() as conn:
            rows = conn.execute(f'SELECT {columns} FROM records WHERE saved=1 ORDER BY created_at DESC')
            return [public_record(row) for row in rows]

    @app.get('/api/records/{record_id}')
    def record(record_id: str):
        with db() as conn:
            return public_record(select_record(conn, record_id))

    @app.get('/api/records/{record_id}/image')
    def picture(record_id: str):
        with db() as conn:
            row = conn.execute('SELECT image FROM records WHERE id=?', (record_id,)).fetchone()
            if row is None:
                raise HTTPException(404, 'Фото не найдено.')
            return Response(row['image'], media_type='image/jpeg')

    @app.get('/api/export/{fmt}')
    def export(fmt: str, record_id: str | None = None):
        with db() as conn:
            if record_id:
                row = select_record(conn, record_id)
                if not row['saved']:
                    raise HTTPException(400, 'Сначала сохраните запись.')
                records = [public_record(row)]
            else:
                records = [public_record(r) for r in conn.execute(
                    f'SELECT {columns} FROM records WHERE saved=1 ORDER BY created_at DESC')]
        if fmt == 'json':
            content = json.dumps(records, ensure_ascii=False, indent=2)
            mime = 'application/json'
        elif fmt == 'csv':
            out = io.StringIO(newline='')
            writer = csv.writer(out)
            writer.writerow(['id','created_at','filename',*CLASSES,'total','detections_json'])
            for r in records:
                # Prevent spreadsheet formula evaluation in user-controlled filenames.
                name = r['filename']
                if name.lstrip().startswith(('=', '+', '-', '@')) or name.startswith(('\t','\r','\n')):
                    name = "'" + name
                writer.writerow([r['id'],r['created_at'],name,*(r['counts'][c] for c in CLASSES),
                                 r['total'],json.dumps(r['detections'],ensure_ascii=False)])
            content = '\ufeff' + out.getvalue()
            mime = 'text/csv; charset=utf-8'
        else:
            raise HTTPException(400, 'Выберите CSV или JSON.')
        return Response(content, media_type=mime,
                        headers={'Content-Disposition': f'attachment; filename="fruitscan.{fmt}"'})

    app.mount('/static', StaticFiles(directory=BASE / 'static'), name='static')
    return app

app = create_app()
