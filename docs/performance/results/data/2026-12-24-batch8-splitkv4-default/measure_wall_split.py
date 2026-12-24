#!/usr/bin/env python3
import json,os,statistics,subprocess,sys,time
from pathlib import Path
binary=sys.argv[1];model=sys.argv[2];out=Path(sys.argv[3]);rounds=int(sys.argv[4]);steps=int(sys.argv[5])
def run_one(split):
    env=os.environ.copy()
    if split is None: env.pop('TLLM_ATTN_SPLITKV',None)
    else: env['TLLM_ATTN_SPLITKV']=str(split)
    cmd=[binary,model,'8',str(steps)]
    t0=time.time();p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
    if p.returncode!=0: raise RuntimeError(f'fail {cmd} {p.stderr[-1000:]}')
    walls=[];sc=[];final=None
    for line in p.stdout.splitlines():
        parts=line.strip().split(',')
        if len(parts)==3 and parts[0].isdigit(): walls.append(float(parts[1]));sc.append(parts[2])
        elif len(parts)==2 and parts[0]=='final_checksum': final=parts[1]
    if len(walls)!=steps or final is None: raise RuntimeError(p.stdout[-1000:])
    return {'p50':statistics.median(walls),'mean':statistics.mean(walls),'min':min(walls),'max':max(walls),'final':final,'process_wall_s':time.time()-t0}
with out.open('w') as fh:
    for rd in range(rounds):
        order=[('s8',None),('s4',4)] if rd%2==0 else [('s4',4),('s8',None)]
        for variant,split in order:
            rec=run_one(split);rec.update({'round':rd,'variant':variant,'order':','.join(x[0] for x in order)})
            fh.write(json.dumps(rec,sort_keys=True)+'\n');fh.flush()
