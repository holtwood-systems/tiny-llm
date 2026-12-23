#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path

def run_one(binary, model, prompt, max_tokens, warmup, iters, split, out):
    env=os.environ.copy()
    env['TLLM_ATTN_SPLITKV']=str(split)
    cmd=[binary,model,'--prompt',prompt,'--max-tokens',str(max_tokens),'--warmup',str(warmup),'--iters',str(iters),'--json']
    t0=time.time(); p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True); elapsed=time.time()-t0
    if p.returncode: raise RuntimeError(p.stderr[-2000:])
    rec=json.loads(p.stdout.strip())
    rec['split']=split; rec['process_wall_s']=elapsed
    out.write(json.dumps(rec,sort_keys=True)+'\n'); out.flush()

def main():
    binary,model,outpath,workload=sys.argv[1:5]
    prompt='hello '*448 if workload=='long' else '你好'
    splits=[1,4,8,16]
    with open(outpath,'w') as out:
        for round_idx in range(2):
            order=splits if round_idx%2==0 else list(reversed(splits))
            for split in order:
                run_one(binary,model,prompt,64,2,8,split,out)
                print('done',workload,round_idx,split,flush=True)
if __name__=='__main__': main()
