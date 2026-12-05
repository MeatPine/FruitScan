"""Local annotation review for FruitScan. Run from repository: python review_fruits.py.
No automatic approvals. Public source annotations are proposals, not self-shot data.
"""
import csv, hashlib, json, random, shutil, math
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'training_pack'/'data'
OUT=ROOT/'datasets'/'reviewed'
STATE=OUT/'review_state.json'
NAMES=['apple','banana','pear','orange']
RU=['Яблоко','Банан','Груша','Апельсин']
COL=['#ff5252','#eac43d','#6dd866','#ff952b']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def read_boxes(p):
    out=[]
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            c,x,y,w,h=line.split(); c=int(c); x,y,w,h=map(float,(x,y,w,h))
            if c in range(4): out.append([c,max(0,x-w/2),max(0,y-h/2),min(1,x+w/2),min(1,y+h/2)])
    return out

def candidates():
    rng=random.Random(42); groups={}; seen=set()
    with (DATA/'sources.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            split=r['split']; im=DATA/'images'/split/r['filename']; lb=DATA/'labels'/split/(im.stem+'.txt')
            if not im.is_file() or not lb.is_file(): continue
            boxes=read_boxes(lb)
            if not boxes: continue
            digest=r['sha256']; seen.add(digest)
            row=dict(key=digest, image=str(im.relative_to(ROOT)), split=split, source=r['source'], original=r['original'], boxes=boxes, kind='positive')
            # Assign mixed images to one primary class, prioritizing rare pears.
            primary=next(c for c in (2,1,0,3) if any(b[0]==c for b in boxes))
            groups.setdefault((split,primary),[]).append(row)
    neg=ROOT/'datasets'/'fruitdet'/'data'
    for cls in ('avocado','blackberry','carrot','lemon','kiwi','grape','tomato'):
        for im in sorted((neg/cls/'images').rglob('*')):
            if im.suffix.lower() not in ('.jpg','.jpeg','.png') or not im.is_file(): continue
            digest=sha(im)
            if digest in seen: continue
            seen.add(digest)
            split='train' if im.parent.name=='train' else 'val'
            groups.setdefault((split,4),[]).append(dict(key=digest,image=str(im.relative_to(ROOT)),split=split,source='fruitdet_negative_candidate',original=str(im.relative_to(ROOT)),boxes=[],kind='negative'))
    # Optional additional independently sourced images: split must be assigned by user before review.
    for split in ('train','val'):
        for im in sorted((ROOT/'datasets'/'review_extra'/split).rglob('*')):
            if not im.is_file() or im.suffix.lower() not in ('.jpg','.jpeg','.png'): continue
            digest=sha(im)
            if digest in seen: continue
            seen.add(digest)
            groups.setdefault((split,4),[]).append(dict(key=digest,image=str(im.relative_to(ROOT)),split=split,source='extra_user_supplied',original=str(im.relative_to(ROOT)),boxes=[],kind='negative'))
    ordered=[]; reserve=[]
    for split in ('train','val'):
        for c in range(5):
            rows=groups.get((split,c),[]); rng.shuffle(rows)
            quota=(30 if split=='train' else 10)
            ordered.extend(rows[:quota]); reserve.extend(rows[quota:])
    return ordered+reserve

def summary(records):
    images=Counter(); objects=Counter()
    for r in records:
        if r.get('status')!='accepted': continue
        s=r['split']; images[s,'total']+=1; images[s,'positive' if r['boxes'] else 'negative']+=1
        objects.update((s,int(b[0])) for b in r['boxes'])
    return images,objects

def requirements(records):
    i,o=summary(records); issues=[]
    for s,tot,pos,neg,n in [('train',150,120,30,40),('val',50,40,10,15)]:
        for k,m in [('total',tot),('positive',pos),('negative',neg)]:
            if i[s,k]<m: issues.append(f'{s} {k}: {i[s,k]}/{m}')
        for c in range(4):
            if o[s,c]<n: issues.append(f'{s} {NAMES[c]}: {o[s,c]}/{n}')
    for c in range(4):
        if o['train',c]+o['val',c]<60: issues.append(f'all {NAMES[c]}: {o["train",c]+o["val",c]}/60')
    return issues

class Review:
    def __init__(self,root,rows):
        self.root=root; self.rows=rows; self.state=json.loads(STATE.read_text(encoding='utf-8')) if STATE.exists() else {}
        self.idx=0; self.boxes=[]; self.selected=None; self.start=None; self.temp=None; self.img=None
        root.title('FruitScan — проверка разметки'); root.geometry('1150x820'); root.minsize(800,600)
        top=ttk.Frame(root,padding=8); top.pack(fill='x'); self.info=ttk.Label(top,text=''); self.info.pack(anchor='w'); self.stats=ttk.Label(top,text='',wraplength=1050); self.stats.pack(anchor='w')
        self.canvas=tk.Canvas(root,bg='#20252a',highlightthickness=0); self.canvas.pack(fill='both',expand=True,padx=8)
        self.canvas.bind('<ButtonPress-1>',self.press); self.canvas.bind('<B1-Motion>',self.drag); self.canvas.bind('<ButtonRelease-1>',self.release); self.canvas.bind('<Button-3>',self.select); self.canvas.bind('<Configure>',lambda e:self.draw())
        bar=ttk.Frame(root,padding=8); bar.pack(fill='x'); self.cls=tk.IntVar(value=0)
        for c,n in enumerate(RU): ttk.Radiobutton(bar,text=f'{c+1}: {n}',variable=self.cls,value=c).pack(side='left',padx=4)
        ttk.Button(bar,text='Удалить выбранную',command=self.delete).pack(side='left',padx=5); ttk.Button(bar,text='Сменить класс',command=self.change).pack(side='left',padx=5); ttk.Button(bar,text='Очистить все',command=self.clear).pack(side='left',padx=5)
        bottom=ttk.Frame(root,padding=8); bottom.pack(fill='x'); ttk.Button(bottom,text='← Назад',command=lambda:self.go(-1)).pack(side='left'); ttk.Button(bottom,text='Пропустить (S)',command=self.skip).pack(side='left',padx=4); ttk.Button(bottom,text='Подтвердить (Enter)',command=self.accept).pack(side='left',padx=4); ttk.Button(bottom,text='Следующая непроверенная',command=self.pending).pack(side='left',padx=4)
        self.filter=tk.StringVar(value='all'); cb=ttk.Combobox(bottom,textvariable=self.filter,values=['all','train positive','train negative','val positive','val negative'],state='readonly',width=16); cb.pack(side='left',padx=4); cb.bind('<<ComboboxSelected>>',lambda e:self.pending())
        ttk.Button(bottom,text='Экспорт / отчёт',command=self.export).pack(side='right')
        ttk.Label(root,text='ЛКМ: нарисовать рамку • ПКМ: выбрать рамку • 1–4: класс • Delete: удалить • Enter: подтвердить ВСЮ сцену • S: пропустить',wraplength=1100).pack(pady=(0,8))
        root.bind('<Return>',lambda e:self.accept()); root.bind('<Delete>',lambda e:self.delete()); root.bind('<KeyPress-s>',lambda e:self.skip()); root.bind('<Left>',lambda e:self.go(-1))
        for c in range(4): root.bind(str(c+1),lambda e,c=c:self.cls.set(c))
        self.pending()
    def matches(self,r): return self.filter.get()=='all' or self.filter.get()==r['split']+' '+r['kind']
    def pending(self):
        for i,r in enumerate(self.rows):
            if self.matches(r) and r['key'] not in self.state: self.load(i); return
        messagebox.showinfo('Проверка','Непроверенных кадров в выбранной категории больше нет. Выберите другую категорию или экспорт.'); self.load(self.idx)
    def go(self,delta):
        for i in range(self.idx+delta,len(self.rows) if delta>0 else -1,delta):
            if self.matches(self.rows[i]): self.load(i); return
    def load(self,i):
        self.idx=i; r=self.rows[i]; self.selected=None; self.boxes=[b[:] for b in self.state.get(r['key'],r)['boxes']]
        try:
            with Image.open(ROOT/r['image']) as im: self.img=im.convert('RGB')
        except Exception as e:
            messagebox.showerror('Ошибка чтения',str(e)); self.img=None
        self.draw(); self.update_info()
    def update_info(self):
        r=self.rows[self.idx]; status=self.state.get(r['key'],{}).get('status','pending'); self.info.config(text=f'{self.idx+1}/{len(self.rows)} | {r["split"]} | {r["kind"]} | {r["source"]} | {status} | {Path(r["image"]).name}')
        i,o=summary(self.state.values()); self.stats.config(text='   |   '.join(f'{s}: {i[s,"total"]} фото ({i[s,"positive"]} + / {i[s,"negative"]} −), объекты '+', '.join(f'{NAMES[c]}={o[s,c]}' for c in range(4)) for s in ('train','val')))
    def draw(self):
        self.canvas.delete('all')
        if self.img is None: return
        cw,ch=max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height()); w,h=self.img.size; ratio=min(cw/w,ch/h); self.w=max(1,int(w*ratio)); self.h=max(1,int(h*ratio)); self.ox=(cw-self.w)/2; self.oy=(ch-self.h)/2
        self.photo=ImageTk.PhotoImage(self.img.resize((self.w,self.h),Image.Resampling.LANCZOS)); self.canvas.create_image(self.ox,self.oy,image=self.photo,anchor='nw')
        for j,(c,x1,y1,x2,y2) in enumerate(self.boxes):
            a,b,d,e=self.ox+x1*self.w,self.oy+y1*self.h,self.ox+x2*self.w,self.oy+y2*self.h
            self.canvas.create_rectangle(a,b,d,e,outline=COL[c],width=4 if j==self.selected else 2); self.canvas.create_text(a+3,b+3,text=NAMES[c],anchor='nw',fill=COL[c],font=('Arial',12,'bold'))
    def point(self,e): return (min(1,max(0,(e.x-self.ox)/self.w)),min(1,max(0,(e.y-self.oy)/self.h)))
    def press(self,e):
        if self.img is None: return
        self.start=self.point(e); self.temp=self.canvas.create_rectangle(e.x,e.y,e.x,e.y,outline=COL[self.cls.get()],width=2)
    def drag(self,e):
        if self.start is not None and self.temp is not None:
            x,y=self.start; self.canvas.coords(self.temp,self.ox+x*self.w,self.oy+y*self.h,e.x,e.y)
    def release(self,e):
        if self.start is None: return
        x,y=self.start; a,b=self.point(e); self.start=None; self.temp=None
        if abs(a-x)*self.w>4 and abs(b-y)*self.h>4:
            self.boxes.append([self.cls.get(),min(x,a),min(y,b),max(x,a),max(y,b)]); self.selected=len(self.boxes)-1
        self.draw()
    def select(self,e):
        if self.img is None: return
        x,y=self.point(e); hits=[( (b[3]-b[1])*(b[4]-b[2]),j) for j,b in enumerate(self.boxes) if b[1]<=x<=b[3] and b[2]<=y<=b[4]]; self.selected=min(hits)[1] if hits else None; self.draw()
    def delete(self):
        if self.selected is not None: self.boxes.pop(self.selected); self.selected=None; self.draw()
    def change(self):
        if self.selected is not None: self.boxes[self.selected][0]=self.cls.get(); self.draw()
    def clear(self):
        if messagebox.askyesno('Удаление','Удалить все рамки этого кадра?'): self.boxes=[]; self.selected=None; self.draw()
    def persist(self,status):
        r=self.rows[self.idx]; self.state[r['key']]=dict(r,boxes=[b[:] for b in self.boxes],status=status); OUT.mkdir(parents=True,exist_ok=True); tmp=STATE.with_suffix('.tmp'); tmp.write_text(json.dumps(self.state,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(STATE); self.pending()
    def accept(self):
        if self.img is None: return
        if not self.boxes and not messagebox.askyesno('Отрицательный кадр','На фото точно нет ни одного целого целевого фрукта?'): return
        self.persist('accepted')
    def skip(self): self.persist('skipped')
    def export(self):
        accepted=[r for r in self.state.values() if r['status']=='accepted']; issues=requirements(accepted)
        if not accepted: messagebox.showinfo('Экспорт','Нет подтверждённых фотографий.'); return
        # Rebuild only export folders, never original data or state.
        for kind in ('images','labels'):
            target=OUT/kind
            if target.exists(): shutil.rmtree(target)
            for s in ('train','val'): (target/s).mkdir(parents=True)
        with (OUT/'sources.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['filename','split','source','original','sha256','annotation']); writer.writeheader()
            for r in accepted:
                im=ROOT/r['image']; name=r['key'][:24]+im.suffix.lower(); s=r['split']; shutil.copy2(im,OUT/'images'/s/name)
                lines=[]
                for c,x1,y1,x2,y2 in r['boxes']: lines.append(f'{c} {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}')
                (OUT/'labels'/s/(Path(name).stem+'.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
                writer.writerow(dict(filename=name,split=s,source=r['source'],original=r['original'],sha256=r['key'],annotation='manually_reviewed_existing_or_added_boxes'))
        (OUT/'data.yaml').write_text('train: images/train\nval: images/val\nnames:\n  0: apple\n  1: banana\n  2: pear\n  3: orange\n',encoding='utf-8')
        i,o=summary(accepted); report={'images':{s:{k:i[s,k] for k in ('total','positive','negative')} for s in ('train','val')},'objects':{s:{NAMES[c]:o[s,c] for c in range(4)} for s in ('train','val')},'numeric_requirements_missing':issues,'note':'Public source review; not a claim of own photography. Scene/near-duplicate review and source permissions remain human responsibilities.'}
        (OUT/'review_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)
        messagebox.showinfo('Экспорт',f'Сохранено {len(accepted)} фото в datasets/reviewed.\n'+ ('Не хватает:\n'+'\n'.join(issues) if issues else 'Числовые минимумы выполнены. Проверьте происхождение и похожие сцены.'))

def main():
    if not (DATA/'sources.csv').exists(): raise SystemExit('Missing training_pack/data/sources.csv. Run pack_training.py first.')
    rows=candidates(); print('Review candidates:',len(rows),flush=True)
    if not rows: raise SystemExit('No images found.')
    root=tk.Tk(); Review(root,rows); root.mainloop()

if __name__=='__main__': main()
