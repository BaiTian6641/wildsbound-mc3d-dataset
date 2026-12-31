#!/usr/bin/env python3
"""Wildsbound | Python 3.9+ standard library. Only ask calls an API on localhost.
make DIRECTORY [--each 12 --seed 314] writes questions + separate answer key.
ask QUESTIONS PREDICTIONS --model LOCAL_NAME [--limit N] tests a local Ollama.
score KEY PREDICTIONS compares JSONL rows by id, missing answers count as wrong.
audit MARKDOWN expands v2.0 §3.2 and §3.1 additions. No asset edits.
seams JSON checks 3 N×N scalar grids under four rotations. See --help.
"""
import argparse
import collections
import json
import math
from pathlib import Path
import random
import re
import sys
import statistics

AXES = "右手系，+X 东、+Y 上、+Z 南。正面由北向南看，屏幕右为 −X。旋转遵循右手定则。"
TASKS = ["mirror","pivot","hierarchy","views","occlusion","contact","uv","ambiguity"]
def pack(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(',',':'))

def rot(v, axis, k):
    x,y,z = v
    for _ in range(k % 4):
        x,y,z = {'x':(x,-z,y), 'y':(z,y,-x), 'z':(-y,x,z)}[axis]
    return [x,y,z]

def plus(a,b):
    return [x+y for x,y in zip(a,b)]

def diff(a,b):
    return [x-y for x,y in zip(a,b)]

def sample(name,r):
    num = r.randint
    p = [num(-8,8),num(2,20),num(-8,8)]
    d = [num(1,10)*r.choice([-1,1]) for _ in range(3)]
    axis = r.choice('xyz')
    k = r.choice([-1,1,2])
    if name == "mirror":
        a = num(-4,5)
        lo = num(a+1,a+9)
        hi = lo+num(1,9)
        return f"翼片在 X 的闭区间 [{lo},{hi}]，枢轴 {p}。关于 x={a} 镜像，返回 [新下界,新上界,新轴x,新轴y,新轴z]。", [2*a-hi,2*a-lo,2*a-p[0],*p[1:]]
    if name == "pivot":
        return f"道具尖端 {plus(p,d)} 绕过 {p} 且指向 +{axis.upper()} 的轴旋转 {90*k} 度。返回新世界坐标 [x,y,z]。", plus(p,rot(d,axis,k))
    if name == "hierarchy":
        b = r.choice([v for v in 'xyz' if v!=axis])
        j = r.choice([1,-1])
        q = [num(-5,7) for _ in range(3)]
        return f"腕部挂点局部坐标 {d}。先绕腕局部原点 +{b.upper()} 转 {90*j} 度，再平移 {q} 到肩坐标系。再绕肩原点 +{axis.upper()} 转 {90*k} 度，最后平移 {p} 到世界。返回挂点世界坐标 [x,y,z]。", plus(p,rot(plus(q,rot(d,b,j)),axis,k))
    if name == "views":
        a = plus(p,d)
        # Use a single identifiable feature; no ambiguous point matching.
        return f"同一耳尖的正视投影 (−x,y)={[-a[0],a[1]]}，从东侧看 (−z,y)={[-a[2],a[1]]}。绕世界原点 +Y 旋转 {90*k} 度后，返回俯视投影 [−x,z]。", (lambda v:[-v[0],v[2]])(rot(a,'y',k))
    if name == "occlusion":
        z = r.sample(range(-24,25),6)
        side = r.choice(['北','南'])
        # disjoint intervals, independent order
        zz=sorted(z)
        pairs=[zz[i:i+2] for i in range(0,6,2)]
        r.shuffle(pairs)
        nearest= min(range(3), key=lambda x:(1 if side=='北' else -1)*pairs[x][0])
        return f"三块不透明装甲都覆盖投影点 {p[:2]}。沿同一 Z 射线，编号 0、1、2 的 Z 范围依次为 {pairs}。从{side}侧看，先见哪块？返回编号整数。",nearest
    if name == "contact":
        h = num(1,12)
        v = num(1,9)
        shift = num(-4,4)
        return f"脚掌初始世界点 {p}。下一帧根骨移动 {[h,shift,-v]}，腿部姿态额外让脚掌在世界系移动 {d}。无旋转时，要让脚掌在支撑期保持原位，还需补偿多少世界位移？返回 [dx,dy,dz]。",diff([0,0,0],plus([h,shift,-v],d))
    if name == "uv":
        w,h = r.sample(range(2,15),2)
        u,v = num(0,32),num(0,32)
        a = r.choice([0,90,180,270])
        ww,hh = (w,h) if a%180==0 else (h,w)
        return f"一块面宽 {w}、高 {h}，密度 1 texel/单位，UV 在 64×64 图集上按像素坐标记，起点 [{u},{v}]。UV 旋转 {a} 度，写出旋转前需分配的矩形 [u0,v0,u1,v1]，右下边界不包含。",[u,v,u+ww,v+hh]
    if name == 'ambiguity':
        w,h = num(2,14),num(2,12)
        z = num(2,13)
        mask = r.choice([0,1,2,3])
        info = ["",f"，另知体积为 {w*h*z}",f"，顶视宽深为 {w}×{z}","，另有相同尺寸的背面轮廓"][mask]
        return f"已知是轴对齐实心长方体，正交正视宽高 {w}×{h}{info}。深度可唯一确定时返回整数深度，否则返回字符串 \"unknown\"。", z if mask in (1,2) else 'unknown'
    raise ValueError(name)

def build(each,seed):
    if not 1<=each<=256: raise ValueError("choose --each from 1 to 256")
    r=random.Random(seed)
    pairs=[]
    for task in TASKS:
        seen=set()
        for _ in range(each):
            while True:
                prompt,answer=sample(task,r)
                if prompt not in seen: break
            seen.add(prompt)
            pairs.append((task,prompt,answer))
    r.shuffle(pairs)
    q=[]; k=[]
    for j,(task,prompt,answer) in enumerate(pairs,1):
        ident=f"S{seed}-{j:05d}"
        q.append(dict(id=ident,prompt=AXES+prompt+' 只回一行 JSON，字段 id 与 answer。'))
        k.append(dict(id=ident,task=task,answer=answer))
    return q,k

def read_rows(file):
    rows=[]
    seen=set()
    for i,line in enumerate(Path(file).read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        if not isinstance(row,dict) or not isinstance(row.get('id'),str) or 'answer' not in row:
            raise ValueError(f"{file} line {i}: expected id (string), answer")
        if row['id'] in seen: raise ValueError(f"duplicate id {row['id']}")
        seen.add(row['id']);rows.append(row)
    return rows

def equal(x,y):
    if isinstance(x,list):
        return isinstance(y,list) and len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    if type(x)==int: return type(y) in (int,float) and y==x
    return x==y

def score(key,pred):
    if not key: raise ValueError("empty key")
    p={row['id']:row['answer'] for row in pred}
    extra=set(p)-{row['id'] for row in key}
    if extra: raise ValueError(f"unknown prediction ids {sorted(extra)[:6]}")
    by=collections.defaultdict(lambda: dict(correct=0,total=0,missing=0))
    misses=[]
    for row in key:
        b=by[row['task']]
        b['total']+=1
        i=row['id']
        if i not in p: b['missing']+=1
        if i in p and equal(row['answer'],p[i]): b['correct']+=1
        else: misses.append(i)
    return dict(correct=len(key)-len(misses),total=len(key),accuracy=round(1-len(misses)/len(key),5),by_task=dict(sorted(by.items())),wrong_ids=misses)

def audit(src):
    def expand(id_):
        m=re.fullmatch(r'([a-z0-9_]+)\{([a-z_,]+)\}',id_)
        return [m[1]+s for s in m[2].split(',')] if m else [id_]
    def ids(line):
        return [i for name in re.findall(r'`([a-z][a-z0-9_,{}]+)`',line) for i in expand(name) if '_' in i]
    s=Path(src).read_text(encoding='utf-8')
    table=s.split('### 3.2',1)[1].split('### 3.3',1)[0]
    cats=[ids(row.split(' | ')[1]) for row in table.splitlines() if row.startswith('| **') and ' | ' in row]
    if len(cats)!=3: raise ValueError('expected three categories in §3.2')
    extra=ids(next(line for line in s.splitlines() if '新增清退' in line))
    base=sum(cats,[])
    allids=base+extra
    return dict(scope="text only, not the release manifest",section_32_counts=list(map(len,cats)),section_32_unique=len(set(base)),section_31_additions=extra,union_unique=len(set(allids)),duplicates=[i for i,c in collections.Counter(allids).items() if c>1],ids=sorted(set(allids)))

def turn(a):
    return [list(x) for x in zip(*a[::-1])]

def seams(grids):
    if not isinstance(grids,list) or len(grids)!=3: raise ValueError('need three grids')
    n=len(grids[0])
    if n<2 or any(len(g)!=n or any(len(row)!=n or any(type(v) not in (int,float) or not 0<=v<=255 for v in row) for row in g) for g in grids):
        raise ValueError('need square N×N luminance grids with values 0..255')
    rim = lambda g:[v for y,row in enumerate(g) for x,v in enumerate(row) if min(x,y,n-1-x,n-1-y)==0]
    variants=[]
    for num,grid in enumerate(grids):
        for angle in [0,90,180,270]:
            variants.append((f"{num}@{angle}",grid))
            grid=turn(grid)
    results=[]
    for a,ga in variants:
        for b,gb in variants:
            for axis,one,two in [('east',[r[-1] for r in ga],[r[0] for r in gb]),('south',ga[-1],gb[0])]:
                error=[abs(x-y) for x,y in zip(one,two)]
                results.append(dict(a=a,b=b,edge=axis,mean_abs=round(sum(error)/n,5),peak=max(error)))
    return dict(metric="edge difference only; inspect visually with interior gradients",unrotated_rims_equal=all(rim(g)==rim(grids[0]) for g in grids),unique_grids=len({pack(g) for _,g in variants}),checks=len(results),nonzero=sum(r['peak']!=0 for r in results),worst=sorted(results,key=lambda t:-t['mean_abs'])[:6])

def test():
    assert rot([8,0,0],'z',1)==[0,8,0]
    assert rot([1,2,3],'y',1)==[3,2,-1]
    assert rot([1,2,3],'x',-1)==[1,3,-2]
    assert plus([3,10,0],rot([8,0,0],'z',1))==[3,18,0]
    assert plus([3,10,0],rot(plus([4,0,0],rot([4,0,0],'y',1)),'z',1))==[3,14,-4]
    for axis in 'xyz':
        assert rot(rot([3,-2,1],axis,1),axis,-1)==[3,-2,1]
    q,k=build(12,314)
    assert len(q)==96 and len({row['prompt'] for row in q})==96
    assert not any('answer' in row for row in q)
    assert score(k,k)['correct']==96 and score(k,k[:-1])['correct']==95
    assert not equal([1],[True]) and not equal([1],[1,2])
    grids=[[[0,1,0],[2,k,2],[0,1,0]] for k in range(3)]
    out=seams(grids)
    assert out['checks']==288 and out['nonzero']==144 and out['unrotated_rims_equal']
    assert seams([[[1,1],[1,1]]]*3)['nonzero']==0
    return dict(result='ok',tasks=len(TASKS),cases=len(k),edge_checks=288)

def ask(args):
    # Only send id and prompt to a local Ollama endpoint. Never read an answer key.
    from http.client import HTTPConnection
    import time
    items=[json.loads(line) for line in args.questions.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not items or any(set(i)!={'id','prompt'} or not all(isinstance(v,str) for v in i.values()) for i in items):
        raise ValueError('use questions.jsonl, id and prompt only')
    if len({i['id'] for i in items})!=len(items): raise ValueError('duplicate question ids')
    if args.limit is not None:
        if args.limit<1: raise ValueError('limit must be positive')
        items=items[:args.limit]
    if args.model.endswith(('-cloud',':cloud')): raise ValueError('specify a locally installed model')
    fmt_errors=0
    times=[]
    with args.out.open('x',encoding='utf-8') as f:
        for i in items:
            conn=HTTPConnection('127.0.0.1',11434,timeout=300)
            request=dict(model=args.model,messages=[dict(role='user',content=pack(i))],
                         stream=False,format="json",options=dict(temperature=0))
            begin=time.monotonic()
            try:
                conn.request('POST','/api/chat',body=pack(request).encode(),headers={'Content-Type':'application/json'})
                response=conn.getresponse()
                body=response.read()
                if response.status!=200: raise ValueError(f'Ollama HTTP {response.status} {body[:180]!r}')
                result=json.loads(body)
            finally: conn.close()
            ms=round(1000*(time.monotonic()-begin))
            times.append(ms)
            try:
                ans=json.loads(result['message']['content'])
                valid=isinstance(ans,dict) and ans.get('id')==i['id'] and 'answer' in ans
                if valid: pack(ans['answer'])
            except (ValueError,KeyError,TypeError): valid=False
            fmt_errors+=int(not valid)
            row=dict(id=i['id'],answer=ans['answer'] if valid else None,valid_envelope=valid,ms=ms,
                     in_tokens=result.get('prompt_eval_count'),out_tokens=result.get('eval_count'),model=args.model)
            f.write(pack(row)+'\n'); f.flush()
    return dict(cases=len(items),envelope_errors=fmt_errors,median_ms=statistics.median(times),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1],file=str(args.out))

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cmds=parser.add_subparsers(dest="mode",required=True)
    g=cmds.add_parser('make',help='generate new questions and a private answer key')
    g.add_argument('directory',type=Path)
    g.add_argument('--each',type=int,default=12,help='per category, 1..256')
    g.add_argument('--seed',type=int,default=314)
    b=cmds.add_parser('ask',help='call a local Ollama on 127.0.0.1:11434, temperature 0, JSON mode')
    b.add_argument('questions',type=Path); b.add_argument('out',type=Path)
    b.add_argument('--model',required=True); b.add_argument('--limit',type=int)
    s=cmds.add_parser('score',help='score id/answer JSONL, missing rows count as wrong')
    s.add_argument('key');s.add_argument('predictions')
    a=cmds.add_parser('audit',help='recount Wildsbound v2.0 markdown')
    a.add_argument('source')
    t=cmds.add_parser('seams',help='measure rotated edge discontinuity for three grids')
    t.add_argument('grids',type=Path,help='JSON array with three N by N arrays of scalar brightness 0..255, in row order')
    cmds.add_parser('selftest',help='verify geometry identities and scoring')
    args=parser.parse_args()
    if args.mode=='make':
        q,k=build(args.each,args.seed)
        args.directory.mkdir(exist_ok=False,parents=True)
        for fn,data in [('questions.jsonl',q),('key.jsonl',k)]:
            (args.directory/fn).write_text(''.join(pack(t)+'\n' for t in data),encoding='utf-8')
        out=dict(directory=str(args.directory),questions=len(q),only_show_model='questions.jsonl')
    elif args.mode=='ask': out=ask(args)
    elif args.mode=='score': out=score(read_rows(args.key),read_rows(args.predictions))
    elif args.mode=='audit': out=audit(args.source)
    elif args.mode=='seams': out=seams(json.loads(args.grids.read_text(encoding='utf-8-sig')))
    else: out=test()
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':
    try: main()
    except (ValueError,OSError,IndexError,KeyError,StopIteration,TypeError) as e:
        sys.exit("Input error: "+str(e))
