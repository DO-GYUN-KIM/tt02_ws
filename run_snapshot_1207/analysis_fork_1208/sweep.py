import numpy as np, glob, os, itertools
from lib import *
from vote_eval import run_pass
names=sorted(set(os.path.basename(f)[:-4] for f in glob.glob(E+'/*.npz')))
data=[]
for n in names:
    p=pose(n)
    if p is None: continue
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; x,y,h,ok=at(p,ft)
    for P in passes(p,ft):
        if P['branch']: data.append((n,z,ft,x,y,h,P))
print(len(data),'passes')
for hl,nl,tau,sp in itertools.product([24,28,32,36,40],[2,3,4],[0.8,1.5,3.0],[1.0,2.0]):
    cfg=dict(h_lock=hl,n_lock=nl,tau=tau,size_pow=sp)
    wrong=0; xs=[]; un=0
    for n,z,ft,x,y,h,P in data:
        V,L=run_pass(z,ft,x,y,h,P,cfg)
        gt=1 if P['branch']=='A' else 2
        if not V.locked: un+=1; continue
        if V.choice!=gt: wrong+=1
        xs.append(L[np.argmin(abs(L[:,0]-V.t_lock)),1])
    xs=np.array(xs)
    print(f'h_lock {hl} n {nl} tau {tau} pow {sp}: wrong {wrong} unlocked {un} lock x min {xs.min():.2f} med {np.median(xs):.2f}')
