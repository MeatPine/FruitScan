"""FruitScan: local evaluation, threshold selection and frozen batch predictions.
Run in the GPU training folder. No changes to images, labels or weights.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import tempfile
from collections import Counter

import numpy as np
from PIL import Image, ImageOps

NAMES = ('apple', 'banana', 'pear', 'orange')
EXT = {'.jpg', '.jpeg', '.png'}
MATCH_IOU = 0.50
MIN_CONF = 0.001


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def pictures(folder):
    paths = sorted(p for p in Path(folder).rglob('*') if p.is_file() and p.suffix.lower() in EXT)
    if not paths:
        raise ValueError(f'No images in {folder}')
    return paths


def read_image(path):
    # Match the app's EXIF/RGB/JPEG normalization.
    with Image.open(path) as src:
        rgb = ImageOps.exif_transpose(src).convert('RGB')
    buf = io.BytesIO()
    rgb.save(buf, format='JPEG', quality=95)
    buf.seek(0)
    with Image.open(buf) as src:
        return src.copy()


def read_labels(path, width, height):
    rows = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        c, x, y, w, h = line.split()
        c = int(c)
        x, y, w, h = map(float, (x, y, w, h))
        if c not in range(4) or not np.isfinite([x,y,w,h]).all() or w <= 0 or h <= 0:
            raise ValueError(f'Invalid label {path}: {line}')
        rows.append((c, (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height))
    return np.array(rows, dtype=float).reshape(-1,5)


def ious(box, boxes):
    inter = np.maximum(0, np.minimum(box[2:], boxes[:,2:])-np.maximum(box[:2], boxes[:,:2])).prod(axis=1)
    area = np.maximum(0, box[2:]-box[:2]).prod()
    areas = np.maximum(0, boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    return inter / np.maximum(area + areas - inter, 1e-12)


def match(gt, pred):
    # Each GT box can match at most one prediction of the same class.
    # Greedy confidence-ordered matching; nested threshold sets share matches.
    pred = pred[np.argsort(-pred[:,1], kind='stable')]
    used = set()
    hit = np.zeros(len(pred), dtype=bool)
    for k, row in enumerate(pred):
        ix = np.array([i for i in np.flatnonzero(gt[:,0] == row[0]) if i not in used], dtype=int)
        if len(ix):
            vals = ious(row[2:], gt[ix,1:])
            j = int(np.argmax(vals))
            if vals[j] >= MATCH_IOU:
                hit[k] = True
                used.add(int(ix[j]))
    return pred, hit


def score(records, conf):
    if not records:
        raise ValueError('Empty evaluation set')
    tp, fp, fn, err = (np.zeros(4,dtype=np.int64) for _ in range(4))
    negative = false_scene = false_objects = 0
    rows = []
    for name, gt, pred, hit in records:
        gtcount = np.bincount(gt[:,0].astype(int), minlength=4)
        keep = pred[:,1] >= conf
        classes = pred[keep,0].astype(int)
        predcount = np.bincount(classes,minlength=4)
        hits = np.bincount(classes[hit[keep]],minlength=4)
        tp += hits; fp += predcount-hits; fn += gtcount-hits
        err += np.abs(predcount-gtcount)
        if not len(gt):
            negative += 1
            false_scene += int(len(classes)>0)
            false_objects += len(classes)
        rows.append(dict(filename=name, **{f'{n}_true':int(gtcount[i]) for i,n in enumerate(NAMES)},
                         **{f'{n}_pred':int(predcount[i]) for i,n in enumerate(NAMES)}))
    per = {}
    for i,n in enumerate(NAMES):
        p = float(tp[i]/max(1,tp[i]+fp[i])); r = float(tp[i]/max(1,tp[i]+fn[i]))
        per[n] = dict(tp=int(tp[i]),fp=int(fp[i]),fn=int(fn[i]),precision=p,recall=r,
                      f1=2*p*r/(p+r) if p+r else 0.,mae=float(err[i]/len(records)))
    return dict(images=len(records), confidence=float(conf), match_iou=MATCH_IOU,
                per_class=per, macro_f1=float(np.mean([v['f1'] for v in per.values()])),
                mae=float(np.mean(err)/len(records)), negative_images=negative,
                false_positive_images=false_scene, false_positive_objects_on_negative=false_objects,
                negative_false_positive_rate=false_scene/negative if negative else None), rows


def load_model(path):
    from ultralytics import YOLO
    model=YOLO(str(path))
    if model.task!='detect' or tuple(model.names[i] for i in range(len(model.names)))!=NAMES:
        raise ValueError(f'Expected four-class detection weights, got {model.names}')
    return model


def predict(model, image, config, confidence):
    r=model.predict(source=image, imgsz=config['imgsz'], conf=confidence,
                    iou=config['nms_iou'], max_det=config['max_det'], device=config['device'],
                    verbose=False)[0]
    return np.column_stack((r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                            r.boxes.xyxy.cpu().numpy())).astype(float)


def ap_metrics(model, data, paths, config, work, name):
    import yaml
    list_file=work/f'{name}_images.txt'
    list_file.write_text('\n'.join(p.resolve().as_posix() for p in paths)+'\n',encoding='utf-8')
    datafile=work/f'{name}.yaml'
    datafile.write_text(yaml.safe_dump(dict(path=data.resolve().as_posix(),train=str(list_file.resolve()),
                                              val=str(list_file.resolve()),names=list(NAMES))),encoding='utf-8')
    m=model.val(data=str(datafile), imgsz=config['imgsz'], batch=8, device=config['device'],
                conf=MIN_CONF, iou=config['nms_iou'], max_det=config['max_det'], workers=0,
                plots=False, rect=False, project=str(work), name=name, verbose=False)
    return dict(mAP50=float(m.box.map50), mAP50_95=float(m.box.map))


def evaluate(a):
    import torch, ultralytics
    data=Path(a.data).resolve(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    model=load_model(a.model)
    config=dict(weights='models/best.pt',confidence=None,nms_iou=a.nms_iou,imgsz=a.imgsz,max_det=300,device=a.device)
    paths=pictures(data/'images'/'val')
    reviewed=set()
    if (data/'sources.csv').is_file():
        with (data/'sources.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['split']=='val' and r.get('annotation','').startswith('manually_reviewed'):
                    reviewed.add(r['filename'])
    records=[]; start=time.perf_counter()
    for i,p in enumerate(paths,1):
        im=read_image(p)
        lb=data/'labels'/'val'/p.relative_to(data/'images'/'val').with_suffix('.txt')
        gt=read_labels(lb,*im.size)
        pred,hit=match(gt,predict(model,im,config,MIN_CONF))
        records.append((p.name,gt,pred,hit))
        if i%50==0 or i==len(paths): print(f'Predictions: {i}/{len(paths)}',flush=True)
    elapsed=time.perf_counter()-start
    sweep=[]
    if a.conf is None:
        for c in np.arange(.05,.81,.025):
            met,_=score(records,float(round(c,3)))
            sweep.append({k:met[k] for k in ('confidence','macro_f1','mae','negative_false_positive_rate')})
        # Prefer better macro F1, then lower counting error, then higher confidence.
        best=max(sweep,key=lambda m:(m['macro_f1'],-m['mae'],m['confidence']))
        conf=best['confidence']
        with (out/'threshold_sweep.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep)
    else: conf=a.conf
    config['confidence']=conf
    summary,rows=score(records,conf)
    with (out/'per_image_counts.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sub=[r for r in records if r[0] in reviewed]
    if reviewed and len(sub)!=len(reviewed): raise ValueError('Reviewed manifest mismatch')
    subsummary=score(sub,conf)[0] if sub else None
    if not a.skip_ap:
        with tempfile.TemporaryDirectory(prefix='fruitscan_eval_') as tmp:
            work=Path(tmp)
            summary.update(ap_metrics(model,data,paths,config,work,'full'))
            if sub:
                subsummary.update(ap_metrics(model,data,[p for p in paths if p.name in reviewed],config,work,'reviewed'))
    output=dict(model=str(Path(a.model)),weights_sha256=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(),
                ultralytics=ultralytics.__version__,torch=torch.__version__,
                device=a.device,gpu=torch.cuda.get_device_name(int(a.device)) if a.device.isdigit() and torch.cuda.is_available() else None,
                mean_processing_ms=1000*elapsed/len(records),settings=config,development_val=summary,
                reviewed_val=subsummary,threshold_selected_on='development_val' if a.conf is None else 'fixed externally',
                notes='Reviewed val is a subset of development val, not an independent test. AP uses Ultralytics validation loader; fixed-threshold metrics use app JPEG normalization. Matching is confidence-ordered at IoU 0.50. No organizer data used.')
    write_json(out/'metrics.json',output)
    write_json(out/'settings.json',dict(config,device='cpu'))
    print(json.dumps(output,indent=2,ensure_ascii=False),flush=True)


def batch(a):
    config=json.loads(Path(a.settings).read_text(encoding='utf-8-sig'))
    if a.device is not None: config['device']=a.device
    model=load_model(a.model); root=Path(a.images); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    results=[]
    for p in pictures(root):
        im=read_image(p); pred=predict(model,im,config,config['confidence'])
        boxes=[dict(class_id=int(r[0])+1,class_name=NAMES[int(r[0])],confidence=float(r[1]),bbox=r[2:].tolist()) for r in pred]
        results.append(dict(filename=p.relative_to(root).as_posix(),width=im.width,height=im.height,
                            counts={n:sum(b['class_name']==n for b in boxes) for n in NAMES},detections=boxes))
    write_json(out/'predictions.json',results)
    print(f'Saved {len(results)} images. Class IDs 1–4, XYXY pixels. Check organizer submission format.')


def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest='command',required=True)
    e=s.add_parser('evaluate'); e.add_argument('--model',required=True); e.add_argument('--data',default='data_final'); e.add_argument('--out',required=True)
    e.add_argument('--imgsz',type=int,default=800); e.add_argument('--device',default='0'); e.add_argument('--nms-iou',type=float,default=.5); e.add_argument('--conf',type=float); e.add_argument('--skip-ap',action='store_true')
    b=s.add_parser('predict'); b.add_argument('--model',required=True); b.add_argument('--images',required=True); b.add_argument('--settings',required=True); b.add_argument('--out',required=True); b.add_argument('--device')
    a=p.parse_args()
    if a.command=='evaluate':
        if a.conf is not None and not MIN_CONF<=a.conf<=1: p.error('conf must be between 0.001 and 1')
        evaluate(a)
    else: batch(a)

if __name__=='__main__': main()
