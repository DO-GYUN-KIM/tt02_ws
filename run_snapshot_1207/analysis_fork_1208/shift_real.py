import numpy as np, sys
from lib import *
from vote_eval import run_pass, frames15
import shift_sim as SS
rows=[]
import glob,os
names=sorted(set(os.path.basename(f)[:-4] for f in glob.glob(E+'/*.npz')))
v=float(sys.argv[1]) if len(sys.argv)>1 else 0.25
for n in names:
    p=pose(n)
    if p is None: continue
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; x,y,h,ok=at(p,ft)
    for P in passes(p,ft):
        if P['branch'] is None: continue
        V,L=run_pass(z,ft,x,y,h,P)
        Lx=L[:,1]; Lc=L[:,3].astype(int)
        # 결정 as function of x (car moving -x): last decision recorded at position >= x
        def fn(xq, Lx=Lx, Lc=Lc):
            m=Lx>=xq
            if not m.any(): return 0
            i=np.where(m)[0][-1]; return int(Lc[i])
        gt=1 if P['branch']=='A' else 2
        r=SS.run(fn, x0=7.4, v=v)
        first=r['start']
        ok_side=(r['y_at_3_8']<0.678) if gt==1 else (r['y_at_3_8']>1.197)
        print(f"{n:28s} {P['branch']} start x {first[0] if first else float('nan'):.2f} ({'AB'[first[1]-1] if first else '-'}) body-island {r['body_island']*100:5.1f} cm wheel-outer {r['wheel_outer']*100:5.1f} cm y@3.8 {r['y_at_3_8']:.2f} {'OK' if ok_side and r['body_island']>0 else 'FAIL'}")
