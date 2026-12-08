import numpy as np
from park_geom import *
import montecarlo as M
SCX=(SLOT['x0']+SLOT['x1'])/2
def run(Rc,psi,L2,y0):
    segs=[('arc',1,-Rc,-psi),('line',1,L2)]
    r0=simulate(0.0,y0,0.0,segs,ds=0.01)
    P=corners(*r0['end'][:2],np.radians(r0['end'][2])); xs=SCX-(P[:,0].min()+P[:,0].max())/2
    return simulate(xs,y0,0.0,segs,ds=0.01)
for sh in [0.0,0.0657]:
    y0=LANE_Y+sh; rows=[]
    for Rc in [0.77,0.85,0.90,0.95]:
        for psi in range(40,91,5):
            for L2 in np.arange(0,0.41,0.02):
                r=run(Rc,psi,L2,y0)
                if r['margin']>0.02 and not r['out'] and not r['hit']: rows.append((r['margin'],Rc,psi,round(L2,2)))
    rows.sort(reverse=True)
    print(f'shift {sh:.3f}: 성공조합 {len(rows)} 최고여유 {rows[0] if rows else None}')
    out=[]
    for m,Rc,psi,L2 in rows[:8]:
        b=M.mc('F',Rc,psi,L2,y0,N=600); x2=M.mc('F',Rc,psi,L2,y0,N=600,err=dict(y=0.06,th=4.0,x=0.04,R=(0.90,1.16),yaw_end=4.0,stop=0.04))
        out.append((b['p_full'],x2['p_full'],b['p_box_hit'],x2['p_box_hit'],b['p_lane_out'],x2['p_lane_out'],Rc,psi,L2,round(m,3)))
    out.sort(key=lambda t:-(t[0]+t[1]))
    for o in out[:3]: print('  기본 %.2f x2 %.2f | 상자 %.3f/%.3f 이탈 %.3f/%.3f | Rc %.2f psi %d L2 %.2f 여유 %.3f'%o)
    # current car plan r_plan 0.90 any psi
    cur=[r for r in rows if r[1]==0.90]
    print('  Rc0.90 조합수',len(cur), cur[:2])
