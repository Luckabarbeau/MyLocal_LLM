"""Dependency-free SVG plots for the read-only Model B specialization study."""

import argparse
import json
import math
from pathlib import Path

from scripts.plot_model_b_kv import COLORS, text, write


def read(path):
    return json.loads(path.read_text())


def color(v, lo, hi):
    if v is None:
        return '#dee2ea'
    t = min(1, max(0, (v-lo)/(hi-lo)))
    # Light yellow to dark blue, shared scale across all 20 layers.
    rgb = [round(a+(b-a)*t) for a,b in zip((250,231,154),(28,75,151))]
    return '#%02x%02x%02x' % tuple(rgb)


def heatmaps(path, title, records, key, bounds):
    body = []
    for record in records:
        layer = record['layer']
        x, y = 61 + (layer % 5)*146, 76 + (layer // 5)*133
        cell = 6.5
        if key == 'weight':
            matrix = record['weight_cosine']
        else:
            matrix = [[None]*16 for _ in range(16)]
            for i in range(16):
                matrix[i][i] = 1.
            for pair in record['sibling_pairs']:
                i,j = pair['heads']
                data = pair['subspaces'][key]
                matrix[i][j] = matrix[j][i] = data['overlap'] if data else None
        phase = record['sparse_phase']
        body.append(text(x, y-8, f'L{layer:02d}' + (f' · phase {phase}' if phase>=0 else ' · no sparse')))
        for i,row in enumerate(matrix):
            for j,v in enumerate(row):
                label = 'not compared' if v is None else f'{v:.6f}'
                body.append(f'<rect x="{x+j*cell}" y="{y+i*cell}" width="{cell}" height="{cell}" fill="{color(v,*bounds)}"><title>L{layer} heads {i},{j}: {label}</title></rect>')
        for i in (0,4,8,12,16):
            z = i*cell
            body.append(f'<path d="M{x+z} {y}v104 M{x} {y+z}h104" stroke="#8994a7" stroke-width="0.45"/>')
    lo,hi=bounds
    for i in range(100):
        body.append(f'<rect x="{135+5*i}" y="{620}" width="5" height="12" fill="{color(lo+(hi-lo)*i/99,lo,hi)}"/>')
    body += [text(133,650,f'{lo:g}',anchor='middle'),text(635,650,f'{hi:g}',anchor='middle'),
             text(390,650,'Heads 0–15 on both axes; hover for values',anchor='middle')]
    write(path,title,body,height=680)


def trend(path, title, xlabel, x, series, *, linear_from_zero=True, borders=None):
    body=[]
    values=[v for _,y in series for v in y if v is not None]
    ymax=max(values)*1.05
    if not ymax:
        ymax=1
    ymin=0 if linear_from_zero else min(values)*.98
    xmin,xmax=min(x),max(x)
    px=lambda v: 72+667*(v-xmin)/max(1e-9,xmax-xmin)
    py=lambda v: 310-240*(v-ymin)/(ymax-ymin)
    if borders:
        left,right=map(px,borders)
        body.append(f'<rect x="{left}" y="70" width="{right-left}" height="240" fill="#ecf1fa"/>')
        body.append(text((left+right)/2,60,'Q1 sparse in shaded layers',anchor='middle'))
    for i in range(6):
        y=ymin+(ymax-ymin)*i/5
        body += [f'<path d="M72 {py(y)}H739" stroke="#d8dce9"/>',text(66,py(y)+5,f'{y:.3g}',anchor='end')]
    for xv in (range(20) if borders else [xmin+i*(xmax-xmin)/4 for i in range(5)]):
        body.append(text(px(xv),330,f'{xv:.2g}',anchor='middle'))
    body.append(text(405,355,xlabel,anchor='middle'))
    for i,(label,curve) in enumerate(series):
        col=COLORS[i%len(COLORS)]
        points=[(px(a),py(b),a,b) for a,b in zip(x,curve) if b is not None and math.isfinite(b)]
        coords=' '.join(f'{a:.2f},{b:.2f}' for a,b,_,_ in points)
        body.append(f'<polyline points="{coords}" fill="none" stroke="{col}" stroke-width="2"/>')
        for a,b,u,v in points:
            body.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="{col}"><title>{label}: x={u:g}, y={v:.5g}</title></circle>')
        a,b=85+345*(i%2),388+22*(i//2)
        body += [f'<circle cx="{a}" cy="{b-4}" r="4" fill="{col}"/>',text(a+10,b,label)]
    write(path,title,body,height=420+max(0,(len(series)-2)//2)*22)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    args=parser.parse_args()
    root=args.study
    out=root/'plots'
    out.mkdir(exist_ok=False)
    summary=read(root/'aggregate.json')
    lineage=[r for r in summary if r['checkpoint']['role'] in
             ('initial','continuation','production_previous','production_latest')]
    lineage.sort(key=lambda r:r['checkpoint']['added_supervised_tokens'])
    latest=next(r for r in summary if r['checkpoint']['role']=='production_latest')
    step=latest['checkpoint']['step']
    data=read(root/latest['file'])
    x=[r['checkpoint']['added_supervised_tokens']/1e9 for r in lineage]
    for kind in 'KV':
        recs=[r for r in data['records'] if r['projection']==kind]
        heatmaps(out/f'{kind.lower()}-weight-cosine-all-layers.svg', f'{kind}: all-head weight cosine · step {step}',recs,'weight',(-.15,1.))
        for rank in ('8','16','32','full'):
            heatmaps(out/f'{kind.lower()}-sibling-overlap-{rank}.svg',
                     f'{kind}: sibling feature-space overlap ({rank}) · gray = different group',recs,rank,(.94,1.))
        patterns=[('Sparse Q1','sparse_history'),('Extended Q0','extended_local'),('Q1 when local','short_local_q1'),
                  ('Ordinary local, groups 1–3','short_local_groups_1_to_3')]
        trend(out/f'{kind.lower()}-drift-vs-tokens.svg',f'{kind}: median head drift from migration (%)',
              'Additional supervised tokens (billions)',x,[(label,[100*r['projection'][kind]['by_pattern'][key]['weight_relative_change']['median'] for r in lineage]) for label,key in patterns])
        types=[('Sparse / extended','extended_local__sparse_history'),('Sparse / short','short_local__sparse_history'),
               ('Extended / short','extended_local__short_local'),('Short / short, groups 1–3','short__short_groups_1_to_3')]
        trend(out/f'{kind.lower()}-siblings-vs-tokens.svg',f'{kind}: median normalized sibling divergence (%)',
              'Additional supervised tokens (billions)',x,[(label,[100*r['projection'][kind]['by_pair_type'][key]['divergence']['median'] for r in lineage]) for label,key in types])
        trend(out/f'{kind.lower()}-by-layer.svg',f'{kind}: head drift from migration by layer (%) · step {step}',
              'Zero-based transformer layer',list(range(20)),[(f'Q{h}',[100*r['heads'][h]['weight']['relative_change'] for r in recs]) for h in range(4)],borders=(1.5,17.5))
    trend(out/'collective-rank-vs-tokens.svg','Collective singular-value entropy rank (median across layer/groups)',
          'Additional supervised tokens (billions)',x,[(f'{k}, {label}',[r['projection'][k]['collective'][name]['current']['effective_rank']['median'] for r in lineage])
          for k in 'KV' for label,name in [('all groups','all'),('group 0','group0')]],linear_from_zero=False)
    trend(out/'sparse-momentum-vs-tokens.svg','Sparse Q1 share of former-group Muon momentum norms (%)',
          'Additional supervised tokens (billions)',x,[(kind,[100*m if (m:=r['projection'][kind]['by_pattern']['sparse_history']['momentum_share'].get('median')) is not None else None for r in lineage]) for kind in 'KV'])


if __name__=='__main__':
    main()
