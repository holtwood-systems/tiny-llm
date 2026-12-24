#!/usr/bin/env python3
import json,sys,statistics
path=sys.argv[1]
rows=[json.loads(x) for x in open(path)]
print('checksums',sorted({r['final_checksum'] for r in rows}))
by={}
for r in rows:by.setdefault(r['round'],{})[r['variant']]=r
d=[]
for rd in sorted(by):
    pair=by[rd]
    if 'base' not in pair or 'fused' not in pair:continue
    b=pair['base'];f=pair['fused']
    bp=b['wall_ms']['p50'];fp=f['wall_ms']['p50']
    delta=(fp-bp)/bp*100
    d.append(delta)
    print(rd,'order',b['round_order'],'base',bp,'fused',fp,'delta%',delta,'means',b['wall_ms']['mean'],f['wall_ms']['mean'])
print('deltas '+','.join(f'{x:.3f}%' for x in d))
print('median',statistics.median(d),'mean',statistics.mean(d),'minmax',min(d),max(d),'negative',sum(x<0 for x in d),'of',len(d))
