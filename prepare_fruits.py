"""Run from FruitScan: python prepare_fruits.py
Public development data only. Review labels before training.
"""
import argparse
import csv
import hashlib
import math
import random
import shutil
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'datasets'
NAMES = ['apple', 'banana', 'pear', 'orange']
IDS = dict(zip(NAMES, range(4)))
BASE = 'https://storage.googleapis.com/openimages/'


def fetch(url, dest):
    if dest.exists() and dest.stat().st_size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=40) as response, temp.open('wb') as out:
                shutil.copyfileobj(response, out)
            temp.replace(dest)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise


def box(cls, x1, y1, x2, y2):
    if not all(map(math.isfinite, (x1,y1,x2,y2))):
        raise ValueError('Nonfinite box')
    x1,y1,x2,y2 = [min(1.,max(0.,x)) for x in (x1,y1,x2,y2)]
    if x2 <= x1 or y2 <= y1:
        raise ValueError('Empty box')
    return (cls, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)


def openimages(limit):
    cache = ROOT / 'openimages'
    names = cache / 'classes.csv'
    fetch(BASE+'v7/oidv7-class-descriptions-boxable.csv', names)
    with names.open(encoding='utf-8-sig', newline='') as f:
        mids = {mid: IDS[name.lower().replace(' (fruit)','')] for mid,name,*_ in csv.reader(f)
                if name.lower().replace(' (fruit)','') in IDS}
    if set(mids.values()) != set(range(4)):
        raise RuntimeError(f'Unexpected Open Images class mapping: {mids}')
    result=[]
    for source in ('validation','test'):
        ann=cache/f'{source}.csv'
        print(f'Open Images: reading {source} annotations', flush=True)
        fetch(BASE+f'v5/{source}-annotations-bbox.csv',ann)
        rows=defaultdict(list); blocked=set()
        with ann.open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['LabelName'] not in mids: continue
                iid=r['ImageID']
                if r.get('IsDepiction')=='1': continue
                if r.get('IsGroupOf')=='1':
                    blocked.add(iid); continue
                try:
                    rows[iid].append(box(mids[r['LabelName']],*[float(r[k]) for k in ('XMin','YMin','XMax','YMax')]))
                except ValueError:
                    blocked.add(iid)
        candidates=sorted(i for i,b in rows.items() if i not in blocked and any(x[0]==2 for x in b))
        random.Random(42).shuffle(candidates)
        print(f'{source}: {len(candidates)} pear candidates',flush=True)
        # Download in small batches to avoid pulling the entire dataset.
        def get(i):
            p=cache/source/f'{i}.jpg'
            try:
                fetch(f'https://s3.amazonaws.com/open-images-dataset/{source}/{i}.jpg',p)
                return (p,rows[i], 'train' if source=='test' else 'val', f'openimages_{source}')
            except Exception as e:
                print(f'Skipped {i}: {e}',flush=True)
        target=limit//4 if source=='validation' else limit-len(result)
        got=[]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0,len(candidates),8):
                if len(got)>=target: break
                got.extend(x for x in pool.map(get,candidates[start:start+8]) if x is not None)
                print(f'{source}: {min(len(got),target)}/{target}',flush=True)
        result.extend(got[:target])
    return result


def kaggle():
    for xml in sorted((ROOT/'kaggle').rglob('*.xml')):
        try:
            r=ET.parse(xml).getroot()
            p=xml.with_suffix('.jpg')
            if not p.exists(): p=xml.parent/Path(r.findtext('filename')).name
            if not p.is_file(): raise ValueError('Image missing')
            w,h=float(r.findtext('size/width')),float(r.findtext('size/height'))
            labels=[]
            for obj in r.findall('object'):
                name=obj.findtext('name').strip().lower()
                if name not in IDS: continue
                a,b,c,d=[float(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
                labels.append(box(IDS[name],a/w,b/h,c/w,d/h))
            if labels:
                yield p,labels,'val' if 'test_zip' in xml.parts else 'train','kaggle'
        except Exception as e: print(f'Skipped {xml.name}: {e}')


def fruitdet():
    for name in NAMES:
        folder=ROOT/'fruitdet'/'data'/name
        for split in ('train','val','test'):
            lp=folder/'labels'/split
            cls=lp/'classes.txt'
            if not cls.exists(): continue
            mapping=cls.read_text(encoding='utf-8-sig').splitlines()
            for p in sorted((folder/'images'/split).glob('*.jpg')):
                try:
                    labels=[]
                    for line in (lp/(p.stem+'.txt')).read_text().splitlines():
                        if not line.strip(): continue
                        c,x,y,w,h=line.split()
                        name2=mapping[int(c)].strip().lower()
                        if name2 in IDS:
                            x,y,w,h=map(float,(x,y,w,h))
                            labels.append(box(IDS[name2],x-w/2,y-h/2,x+w/2,y+h/2))
                    if labels: yield p,labels,'train' if split=='train' else 'val','fruitdet'
                except Exception as e: print(f'Skipped {p.name}: {e}')


def build(records):
    out=ROOT/'prepared'
    if out.exists():
        raise SystemExit('datasets/prepared already exists. Rename it before rebuilding to protect reviewed labels.')
    for split in ('train','val'):
        for kind in ('images','labels'): (out/kind/split).mkdir(parents=True,exist_ok=True)
    seen=set(); counts=Counter(); imgs=Counter(); manifest=[]
    # Keep exact duplicates in only one split; prefer validation.
    for p,labels,split,source in sorted(records,key=lambda r:r[2]!='val'):
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen: continue
        seen.add(digest)
        filename=f'{source}_{p.stem}_{digest[:12]}.jpg'
        shutil.copyfile(p,out/'images'/split/filename)
        (out/'labels'/split/(Path(filename).stem+'.txt')).write_text('\n'.join(f'{c} {x:.7f} {y:.7f} {w:.7f} {h:.7f}' for c,x,y,w,h in labels)+'\n')
        imgs[split]+=1
        counts.update((split,NAMES[b[0]]) for b in labels)
        manifest.append((filename,split,source,str(p.relative_to(ROOT)),digest))
    (out/'data.yaml').write_text('train: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES)))
    with (out/'sources.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['filename','split','source','original','sha256']); w.writerows(manifest)
    for split in ('train','val'):
        print(f'{split}: {imgs[split]} images; '+', '.join(f'{n}={counts[split,n]}' for n in NAMES))
    if any(not counts[s,n] for s in ('train','val') for n in NAMES): print('WARNING: missing class in train/val. Do not start training yet.')
    print('Public development data only; inspect all labels, near-duplicates and missing objects. Not a qualifying self-annotated dataset yet.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--pear-images',type=int,default=120); args=parser.parse_args()
    records=list(kaggle())+list(fruitdet())
    print(f'Local positive candidates: {len(records)}',flush=True)
    records+=openimages(args.pear_images)
    build(records)
