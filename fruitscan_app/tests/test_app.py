import csv
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from fruitscan_app.detector import Detector
from fruitscan_app.main import create_app

class TestDetector:
    __test__ = False
    def status(self):
        return {'available': True, 'loaded': True, 'confidence': .25, 'device': 'cpu'}
    def detect(self, image):
        assert image.mode == 'RGB'
        return [{'class_id': 0, 'class_name': 'apple', 'confidence': .9, 'bbox': [1,2,20,25]},
                {'class_id': 2, 'class_name': 'pear', 'confidence': .8, 'bbox': [22,3,40,30]}]

class EmptyDetector(TestDetector):
    def detect(self, image):
        return []

def photo(fmt='PNG'):
    b = io.BytesIO()
    Image.new('RGB',(48,32),'white').save(b,format=fmt)
    return b.getvalue()

def analyze(client, fmt='PNG', filename='example.png'):
    return client.post('/api/analyze',files={'file': (filename,photo(fmt),f'image/{fmt.lower()}')})

def test_save_history_after_restart_and_exports(tmp_path):
    path = tmp_path/'test.sqlite3'
    with TestClient(create_app(path,TestDetector())) as client:
        response = analyze(client)
        assert response.status_code == 200
        r = response.json()
        assert r['counts'] == {'apple':1,'banana':0,'pear':1,'orange':0}
        assert r['total'] == 2 and r['saved'] is False
        assert client.get('/api/records').json() == []
        assert client.get('/api/export/csv',params={'record_id':r['id']}).status_code==400
        assert client.post(f"/api/records/{r['id']}/save").json()['saved']
        assert client.post(f"/api/records/{r['id']}/save").status_code==200
    with TestClient(create_app(path,TestDetector())) as client:
        records = client.get('/api/records').json()
        assert len(records)==1 and records[0]['id']==r['id']
        picture = client.get(r['image_url'])
        assert picture.status_code==200 and picture.headers['content-type']=='image/jpeg'
        assert Image.open(io.BytesIO(picture.content)).size==(48,32)
        data = client.get('/api/export/json',params={'record_id':r['id']}).json()
        assert data[0]['detections'][1]['class_name']=='pear'
        content = client.get('/api/export/csv').content.decode('utf-8-sig')
        rows = list(csv.DictReader(io.StringIO(content)))
        assert rows[0]['apple']=='1' and rows[0]['pear']=='1' and rows[0]['total']=='2'

def test_empty_jpeg(tmp_path):
    with TestClient(create_app(tmp_path/'db',EmptyDetector())) as client:
        r = analyze(client,'JPEG','empty.jpg').json()
        assert r['total']==0 and all(v==0 for v in r['counts'].values())
        assert client.post(f"/api/records/{r['id']}/save").status_code==200

def test_bad_file_and_unknown_record(tmp_path):
    with TestClient(create_app(tmp_path/'db',TestDetector())) as client:
        assert client.post('/api/analyze',files={'file':('bad.jpg',b'not an image','image/jpeg')}).status_code==400
        assert client.post('/api/analyze',files={'file':('bad.gif',photo('GIF'),'image/gif')}).status_code==400
        assert client.get('/api/records/missing').status_code==404
        assert client.get('/api/export/xml').status_code==400

def test_missing_weights_does_not_fake_detection(tmp_path):
    settings = tmp_path/'settings.json'
    settings.write_text(json.dumps({'weights':'missing.pt','confidence':.25,'imgsz':640,'device':'cpu'}))
    with TestClient(create_app(tmp_path/'db',Detector(settings))) as client:
        assert client.get('/api/status').json()['available'] is False
        assert analyze(client).status_code==503
        assert client.get('/api/records').json()==[]

def test_static_files(tmp_path):
    with TestClient(create_app(tmp_path/'db',TestDetector())) as client:
        assert 'FruitScan' in client.get('/').text
        assert client.get('/static/style.css').status_code==200
        assert client.get('/static/app.js').status_code==200
