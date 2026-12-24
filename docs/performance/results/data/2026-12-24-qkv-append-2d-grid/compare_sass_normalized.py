#!/usr/bin/env python3
import re,subprocess,sys,hashlib

def norm_name(name):
    return re.sub(r'_GLOBAL__N__[0-9a-f]+_', '_GLOBAL__N___', name)

def funcs(obj):
    out=subprocess.check_output(['cuobjdump','-sass',obj],text=True,stderr=subprocess.DEVNULL)
    res={}; cur=None; lines=[]
    def flush():
        nonlocal cur,lines
        if cur is not None: res[norm_name(cur)]=lines
        cur=None;lines=[]
    for line in out.splitlines():
        if '\t\tFunction : ' in line:
            flush();cur=line.split('Function : ',1)[1].strip();continue
        if cur is None:continue
        m=re.match(r'\s*/\*[0-9a-fA-F]+\*/\s+(.+?)\s*;\s*(?:/\*.*)?$',line)
        if m: lines.append(' '.join(m.group(1).split())+';')
    flush()
    return res

a=funcs(sys.argv[1]);b=funcs(sys.argv[2])
common=sorted(set(a)&set(b))
missing_a=sorted(set(b)-set(a));missing_b=sorted(set(a)-set(b))
mis=[f for f in common if a[f]!=b[f]]
print('base_functions',len(a),'new_functions',len(b),'common',len(common),'missing_in_base',len(missing_a),'missing_in_new',len(missing_b),'mismatch',len(mis))
print('all_common_equal',not mis)
for f in mis[:20]:
 print('MISMATCH',f,len(a[f]),len(b[f]))
for f in missing_a[:20]: print('new_only',f,len(b[f]))
for f in missing_b[:20]: print('base_only',f,len(a[f]))
