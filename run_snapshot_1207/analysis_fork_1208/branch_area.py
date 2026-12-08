import numpy as np, glob, os
from lib import *
names=sorted(set(os.path.basename(f)[:-4] for f in glob.glob(E+'/*.npz')))
tot=[]
for n in names:
    p=pose(n)
    if p is None: continue
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; x,y,h,ok=at(p,ft); ug=make_ug(z['K'],z['D'])
    for P in passes(p,ft):
        br=P['branch']
        if br is None: continue
        ref={'A':(0.157,0.678),'B':(1.197,1.718)}[br]
        eL=[];eR=[];wd=[];both=0;N=0
        for k in range(P['k0'],P['k1']):
            if not ok[k] or not (2.95<x[k]<4.1): continue
            if k%3: continue
            N+=1
            m=get_mask(z,k); G,info=AE.fit_area_lines(m,ug,x_max=1.6)
            ys={}
            for sd in 'LR':
                pts=info['pts_'+sd]
                if pts is None: continue
                i=np.argmin(abs(pts[:,0]-0.8))
                if abs(pts[i,0]-0.8)>0.1: continue
                wx,wy=to_world(pts[i,0],pts[i,1],x[k],y[k],h[k])
                if wx<2.9: continue   # 합류 사선 구간 제외
                ys[sd]=wy
            if 'L' in ys: eL.append(ys['L']-ref[0])
            if 'R' in ys: eR.append(ys['R']-ref[1])
            if len(ys)==2: both+=1; wd.append(ys['R']-ys['L'])
        eL,eR=np.abs(eL),np.abs(eR)
        print(f"{n:28s} {br} frames {N:3d} both {both:3d}  |L err| med {np.median(eL)*100 if len(eL) else np.nan:4.1f} cm (<5cm {np.mean(eL<0.05)*100 if len(eL) else np.nan:3.0f}%)  |R err| med {np.median(eR)*100 if len(eR) else np.nan:4.1f} cm (<5cm {np.mean(eR<0.05)*100 if len(eR) else np.nan:3.0f}%)  width med {np.median(wd) if wd else np.nan:.2f}")
