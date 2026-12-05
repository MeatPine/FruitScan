"""FruitScan: transfer reviewed annotations and merge without moving validation into training.
On reviewer PC: python finalize_fruits.py export
On GPU PC: python finalize_fruits.py merge [--negatives negatives]
Then: python finalize_fruits.py train --model runs/extended/weights/best.pt
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ['apple', 'banana', 'pear', 'orange']
SPLITS = ('train','val')
FIELDS = ['filename','split','source','original','sha256','annotation']
EXT = {'.jpg','.jpeg','.png'}

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write_csv(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows({k:r.get(k,'') for k in FIELDS} for r in rows)
def labels(text):
    cs=[]
    for line in text.splitlines():
        if not line.strip(): continue
        c,x,y,w,h=line.split(); c=int(c); x,y,w,h=map(float,(x,y,w,h))
        if c not in range(4) or not all(map(math.isfinite,(x,y,w,h))) or w<=0 or h<=0 or min(x-w/2,y-h/2)<-1e-5 or max(x+w/2,y+h/2)>1+1e-5: raise ValueError('Bad label: '+line)
        cs.append(c)
    return cs

def location(root,r):
    name,s=r['filename'],r['split']
    if s not in SPLITS or Path(name).name!=name or Path(name).suffix.lower() not in EXT: raise ValueError('Invalid manifest entry: '+str(r))
    return root/'images'/s/name,root/'labels'/s/(Path(name).stem+'.txt')

def base_records(root):
    out={}
    for r in read_csv(root/'sources.csv'):
        im,lb=location(root,r)
        h=sha(im)
        if h!=r['sha256'] or h in out: raise ValueError('Invalid/duplicate base image '+str(im))
        text=lb.read_text(encoding='utf-8-sig'); labels(text)
        out[h]=(r,im,text)
    return out

def export():
    reviewed=ROOT/'datasets'/'reviewed'; base=base_records(ROOT/'training_pack'/'data')
    report=json.loads((reviewed/'review_report.json').read_text(encoding='utf-8'))
    if report['numeric_requirements_missing']: raise ValueError('Review minimums not met')
    state=json.loads((reviewed/'review_state.json').read_text(encoding='utf-8'))
    rows=read_csv(reviewed/'sources.csv'); seen=set(); counts=Counter()
    patch=ROOT/'FruitScan_review_patch.zip'
    with zipfile.ZipFile(patch.with_suffix('.tmp'),'w',compression=zipfile.ZIP_DEFLATED) as z:
        for r in rows:
            im,lb=location(reviewed,r); h=sha(im); text=lb.read_text(encoding='utf-8-sig'); cs=labels(text)
            if h!=r['sha256'] or h in seen: raise ValueError('Invalid/duplicate reviewed image '+str(im))
            seen.add(h); counts[r['split']]+=1
            if h in base and base[h][0]['split']!=r['split']: raise ValueError('Split conflict '+h)
            z.writestr('labels/'+h+'.txt',text)
            if h not in base: z.write(im,'images/'+h+im.suffix.lower())
        if any(counts[s]!=report['images'][s]['total'] for s in SPLITS): raise ValueError('Report count mismatch')
        z.writestr('reviewed_manifest.json',json.dumps(rows,ensure_ascii=False))
        z.writestr('skipped.json',json.dumps([h for h,r in state.items() if r['status']=='skipped']))
        z.write(reviewed/'review_report.json','review_report.json')
        z.write(reviewed/'sources.csv','reviewed_sources.csv')
        z.write(Path(__file__),'finalize_fruits.py')
    patch.with_suffix('.tmp').replace(patch)
    print('Reviewed:',dict(counts),'Patch:',patch,'MiB:',round(patch.stat().st_size/2**20,2))

def merge(extra=None):
    base=base_records(ROOT/'data'); out=ROOT/'data_final'
    if out.exists(): raise ValueError('data_final already exists; rename it before rebuilding')
    with zipfile.ZipFile(ROOT/'FruitScan_review_patch.zip') as z:
        reviewed=json.loads(z.read('reviewed_manifest.json')); skipped=set(json.loads(z.read('skipped.json')))
        rmap={r['sha256']:r for r in reviewed}
        if len(rmap)!=len(reviewed): raise ValueError('Duplicate reviewed hashes')
        plan=[]; occupied=set(); stats=Counter(); objects=Counter()
        def add(r,image,text,kind):
            h=r['sha256']; s=r['split']; cs=labels(text)
            if s not in SPLITS or h in occupied: raise ValueError('Duplicate/split error '+h)
            occupied.add(h); stats[s,kind]+=1; stats[s,'total']+=1; stats[s,'negative' if not cs else 'positive']+=1
            objects.update((s,c) for c in cs); plan.append((r,image,text))
        for h,(r,im,text) in base.items():
            if h in rmap:
                rr=rmap[h]
                if r['split']!=rr['split']: raise ValueError('Split conflict '+h)
                add(dict(r,annotation=rr['annotation']),im,z.read('labels/'+h+'.txt').decode(),'reviewed_replaced')
            elif h in skipped and r['split']=='train': stats['train','skipped_removed']+=1
            else: add(dict(r,annotation='public_original'),im,text,'public_original')
        for h,r in rmap.items():
            if h in base: continue
            member='images/'+h+Path(r['filename']).suffix.lower(); data=z.read(member)
            if hashlib.sha256(data).hexdigest()!=h: raise ValueError('Patch image checksum mismatch '+h)
            add(r,data,z.read('labels/'+h+'.txt').decode(),'reviewed_added')
        if extra:
            from PIL import Image
            extra=Path(extra); manifest=read_csv(extra/'sources.csv'); lookup={}
            for r in manifest:
                key=(r['split'],r['filename'])
                if key in lookup or not r.get('source','').strip(): raise ValueError('Duplicate/missing source '+str(key))
                lookup[key]=r['source']
            found=set()
            for s in SPLITS:
                for im in sorted((extra/s).glob('*')):
                    if not im.is_file() or im.suffix.lower() not in EXT: continue
                    key=(s,im.name); found.add(key)
                    if key not in lookup: raise ValueError('Missing provenance '+str(key))
                    with Image.open(im) as pic: pic.verify()
                    h=sha(im)
                    if h in occupied or h in base or h in skipped:
                        print('Skipping duplicate/excluded extra:',im); continue
                    add(dict(filename=im.name,split=s,source=lookup[key],original=im.name,sha256=h,annotation='human_verified_negative_by_partner'),im,'','partner_negative')
            if found!=set(lookup): raise ValueError('Extra source manifest does not match images')
        tmp=ROOT/'data_final_building'
        if tmp.exists(): raise ValueError('Remove or rename incomplete data_final_building first')
        for s in SPLITS:
            for k in ('images','labels'): (tmp/k/s).mkdir(parents=True,exist_ok=True)
        rows=[]
        for r,im,text in plan:
            s=r['split']; suffix=Path(r['filename']).suffix.lower(); name=r['sha256']+suffix
            dest=tmp/'images'/s/name
            if isinstance(im,bytes): dest.write_bytes(im)
            else: shutil.copy2(im,dest)
            (tmp/'labels'/s/(Path(name).stem+'.txt')).write_text(text,encoding='utf-8'); rows.append(dict(r,filename=name))
        write_csv(tmp/'sources.csv',rows)
        (tmp/'data.yaml').write_text('path: '+json.dumps(out.as_posix())+'\ntrain: images/train\nval: images/val\nnames:\n  0: apple\n  1: banana\n  2: pear\n  3: orange\n',encoding='utf-8')
        z.extract('review_report.json',tmp); z.extract('reviewed_sources.csv',tmp)
        report={s:{**{k:v for (ss,k),v in stats.items() if ss==s},'objects':{n:objects[s,c] for c,n in enumerate(NAMES)}} for s in SPLITS}
        (tmp/'merge_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); tmp.rename(out)
        print(json.dumps(report,indent=2)); print('Final data:',out)

def train(args):
    import torch
    from ultralytics import YOLO
    if not torch.cuda.is_available(): raise ValueError('CUDA not available')
    if not (ROOT/'data_final'/'data.yaml').is_file(): raise ValueError('Run merge first')
    model=YOLO(args.model)
    model.train(data=str(ROOT/'data_final'/'data.yaml'),epochs=args.epochs,batch=args.batch,imgsz=args.imgsz,device=0,workers=4,seed=42,deterministic=True,optimizer='AdamW',lr0=0.0003,warmup_epochs=1,patience=10,close_mosaic=5,save_period=5,plots=True,project=str(ROOT/'runs'),name='reviewed_final',exist_ok=False)
    print('Best weights:',Path(model.trainer.save_dir)/'weights'/'best.pt')

def main():
    p=argparse.ArgumentParser(); subs=p.add_subparsers(dest='cmd',required=True)
    subs.add_parser('export'); m=subs.add_parser('merge'); m.add_argument('--negatives'); t=subs.add_parser('train'); t.add_argument('--model',default='runs/extended/weights/best.pt'); t.add_argument('--epochs',type=int,default=30); t.add_argument('--batch',type=int,default=8); t.add_argument('--imgsz',type=int,default=800)
    a=p.parse_args()
    if a.cmd=='export': export()
    elif a.cmd=='merge': merge(a.negatives)
    else: train(a)
if __name__=='__main__': main()
