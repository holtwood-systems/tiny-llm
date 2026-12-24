#!/usr/bin/env python3
import csv,gzip,statistics,collections
base='/tmp/lmhead-measure/attrib'
def load(path):
    with gzip.open(path,'rt') as f:return list(csv.DictReader(f))
def category(name):
    if 'fp16_matmul_smallm_laneinput_transposed' in name:return 'LM head laneinput'
    if 'fp16_matmul_smallm_transposed' in name:return 'LM head standard'
    if 'pack_input_lane_permuted' in name:return 'LM head input pack'
    if 'pairinput_permuted_residual' in name:return 'down pairinput residual'
    if 'laneinput_permuted_residual' in name:return 'down laneinput residual'
    if 'smallm_permuted_residual' in name:return 'down standard residual'
    if 'gateup_silu_laneinput_permuted' in name:return 'gate/up laneinput epilogue'
    if 'gateup_silu_permuted' in name:return 'gate/up standard epilogue'
    if 'attention_decode_paged_splitkv_batch' in name:return 'attention batch splitkv'
    if 'smallm_laneinput_permuted_kernel' in name:return 'oproj laneinput'
    if 'smallm_fused_laneinput_permuted' in name:return 'QKV laneinput'
    if 'add_rmsnorm_inplace_dualwrite' in name:return 'FFN RMSNorm dualwrite'
    if 'rmsnorm_dualwrite' in name:return 'attention RMSNorm dualwrite'
    return 'other'
def summarize(rows):
    steps=sorted({int(r['step']) for r in rows})
    agg={};counts={}
    for st in steps:
        c=collections.Counter();d=collections.Counter()
        for r in rows:
            if int(r['step'])!=st:continue
            cat=category(r['kernel'])
            c[cat]+=1;d[cat]+=int(r['dur_ns'])/1000.0
        agg[st]=d;counts[st]=c
    cats=sorted({cat for d in agg.values() for cat in d})
    med={cat:statistics.median(agg[st].get(cat,0.0) for st in steps) for cat in cats}
    medcount={cat:statistics.median(counts[st].get(cat,0) for st in steps) for cat in cats}
    total=statistics.median(sum(agg[st].values()) for st in steps)
    ktotal=statistics.median(sum(counts[st].values()) for st in steps)
    return med,medcount,total,ktotal
for b in [8,4]:
    print(f'B={b}')
    res={}
    for variant in ['base','fused']:
        rows=load(f'{base}/attrib-paged-b{b}-{variant}.csv.gz')
        res[variant]=summarize(rows)
    cats=sorted(set(res['base'][0])|set(res['fused'][0]),key=lambda c:-(max(res['base'][0].get(c,0),res['fused'][0].get(c,0))))
    print('category,base_us,fused_us,delta_us,base_count,fused_count')
    for cat in cats:
        bv=res['base'][0].get(cat,0);fv=res['fused'][0].get(cat,0)
        bc=res['base'][1].get(cat,0);fc=res['fused'][1].get(cat,0)
        if bv or fv or bc or fc:
            print(f'{cat},{bv:.3f},{fv:.3f},{fv-bv:+.3f},{bc:g},{fc:g}')
    bt=res['base'][2];ft=res['fused'][2]
    print(f'TOTAL_DEVICE_SUM,{bt:.3f},{ft:.3f},{ft-bt:+.3f},{(ft-bt)/bt*100:+.2f}%')
    print(f'KERNEL_COUNT,{res["base"][3]:g},{res["fused"][3]:g}')
