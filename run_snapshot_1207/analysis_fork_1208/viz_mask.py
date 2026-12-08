import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lib import *
n=sys.argv[1]; ks=[int(a) for a in sys.argv[2:]]
z=np.load(f'{E}/{n}.npz'); ft=z['ft']; p=pose(n); x,y,h,ok=at(p,ft); ug=make_ug(z['K'],z['D'])
mm=np.load('/mnt/user-data/uploads/TT-02 SECOND PROJECT/sim_1124/out/map_masks.npz'); res=0.005
r,c=np.nonzero(mm['yel']); YX,YY=(c+.5)*res,6-(r+.5)*res; r,c=np.nonzero(mm['wht']); WX,WY=(c+.5)*res,6-(r+.5)*res
fig,axs=plt.subplots(len(ks),1,figsize=(12,3.2*len(ks)))
for ax,k in zip(np.atleast_1d(axs),ks):
    ax.plot(YX,YY,'.',ms=.3,color='orange'); ax.plot(WX,WY,'.',ms=.3,color='gray')
    m=get_mask(z,k); v,u=np.nonzero(m); 
    X,Y=ug(u*2+1.,v*2+1.); f=np.isfinite(X)&(X<2.2); wx,wy=to_world(X[f],Y[f],x[k],y[k],h[k]); ax.plot(wx,wy,'.',ms=.5,color='green',alpha=.3)
    G,info=AE.fit_area_lines(m,ug,x_max=1.6)
    for s,col in (('L','b'),('R','r')):
        if info['pts_'+s] is not None:
            P=info['pts_'+s]; a,b=to_world(P[:,0],P[:,1],x[k],y[k],h[k]); ax.plot(a,b,col+'-',lw=2)
    ax.plot(x[k],y[k],'ko'); ax.set_xlim(1.5,8); ax.set_ylim(-0.1,2.0); ax.set_aspect('equal'); ax.set_title(f'{n} k{k} wd {info["wd"]:.2f}')
plt.tight_layout(); plt.savefig(f'/tmp/fk/viz_{n}.png',dpi=70)
