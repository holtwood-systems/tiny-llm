#!/usr/bin/env python3
import re,subprocess,sys,hashlib

def funcs(obj):
    out=subprocess.check_output(['cuobjdump','-sass',obj],text=True,stderr=subprocess.DEVNULL)
    res={}; cur=None; lines=[]
    def flush():
        nonlocal cur,lines
        if cur is not None: res[cur]=lines
        cur=None;lines=[]
    for line in out.splitlines():
        if '\t\tFunction : ' in line:
            flush();cur=line.split('Function : ',1)[1].strip();continue
        if cur is None:continue
        m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s+(.+?)\s*;\s*(?:/\*.*)?$',line)
        if m:
            ins=' '.join(m.group(1).split())+';'
            lines.append(ins)
    flush()
    return res

a=funcs(sys.argv[1]);b=funcs(sys.argv[2])
common=sorted(set(a)&set(b))
missing_a=sorted(set(b)-set(a));missing_b=sorted(set(a)-set(b))
mis=[]
for f in common:
    if a[f]!=b[f]:mis.append(f)
print('base_functions',len(a),'new_functions',len(b),'common',len(common),'missing_in_base',len(missing_a),'missing_in_new',len(missing_b),'mismatch',len(mis))
print('all_common_equal',not mis)
if mis:
    for f in mis[:20]:
        ha=hashlib.sha256('\n'.join(a[f]).encode()).hexdigest()[:16]
        hb=hashlib.sha256('\n'.join(b[f]).encode()).hexdigest()[:16]
        print('MISMATCH',f,len(a[f]),len(b[f]),ha,hb)
if missing_a:
    print('new_only:')
    for f in missing_a[:30]: print(f,len(b[f]))
if missing_b:
    print('base_only:')
    for f in missing_b[:30]: print(f,len(a[f]))
for needle in ['fp16_matmul_smallm_transposed_kernelILi8','fp16_matmul_smallm_laneinput_transposed_kernelILi8']:
    print('matches',needle)
    for f in sorted(set(a)|set(b)):
        if needle in f:
            print(f,'base',len(a.get(f,[])),'new',len(b.get(f,[])),'equal',a.get(f)==b.get(f))
