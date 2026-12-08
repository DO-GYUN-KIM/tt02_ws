import numpy as np, sys, glob, os, math
from lib import *
from vote_eval import run_pass
import shift_sim as SS
names=sorted(set(os.path.basename(f)[:-4] for f in glob.glob(E+'/*.npz')))
res=[]
for n in names:
    p=pose(n)
    if p is None: continue
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; x,y,h,ok=at(p,ft)
    for P in passes(p,ft):
        if P['branch'] is None: continue
        V,L=run_pass(z,ft,x,y,h,P)
        if not V.locked: print(n,'no lock'); continue
        xl=L[np.argmin(abs(L[:,0]-V.t_lock)),1]
        res.append((n,P['branch'],V.choice,xl))
print(len(res),'passes')
for v in (0.25,0.4):
  for dy,dh in ((0,0),(0.05,0),(-0.05,0),(0,3),(0,-3),(0.08,-3),(-0.08,3)):
    out=[]
    for n,br,ch,xl in res:
        r=SS.run(lambda xq,ch=ch,xl=xl: ch if xq<=xl else 0, x0=7.4, v=v, fdd=dy, fdh=dh)
        gt=1 if br=='A' else 2
        side=(r['y_at_3_8']<0.678) if ch==1 else (r['y_at_3_8']>1.197)
        out.append((r['body_island'],r['wheel_outer'],side))
    o=np.array(out,float)
    print(f'v {v} frame err d {dy:+.2f} dh {dh:+d}deg: island min {o[:,0].min()*100:5.1f} cm  outer-line wheel min {o[:,1].min()*100:5.1f} cm  in chosen lane {int(o[:,2].sum())}/{len(o)}')
