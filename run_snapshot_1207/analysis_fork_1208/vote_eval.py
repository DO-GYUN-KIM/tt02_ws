import numpy as np, sys, os, json, glob
from lib import *
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_mission_test/tt02_mission_test')
import importlib, fork_core as FC; importlib.reload(FC)
def frames15(ft):
    keep=[];tl=-1e9
    for k,t in enumerate(ft):
        if t-tl>=1/15-0.005: keep.append(k); tl=t
    return np.array(keep)
def run_pass(z,ft,x,y,h,P,cfg=None,arm_x=8.4,pre=6.0):
    d=z['dets']; ks=frames15(ft); V=FC.ForkVote(cfg)
    t0=ft[P['k0']]-pre; t1=ft[P['k1']]
    sel=ks[(ft[ks]>=t0)&(ft[ks]<=t1)]
    by={}
    dd=d[d[:,2]>=0.25]; ug=make_ug(z['K'],z['D']); GX,GY=ug((dd[:,3]+dd[:,5])/2,dd[:,6])
    GX=np.nan_to_num(GX,nan=99.0); GY=np.nan_to_num(GY,nan=0.0)
    for r,gx,gy in zip(dd,GX,GY): by.setdefault(int(r[0]),[]).append((r,gx,gy))
    log=[]
    for k in sel:
        if not V.armed and x[k]<=arm_x and np.cos(h[k])<-0.5 and y[k]<2.0: V.arm(ft[k])
        dets=[(r[1],r[2],gx,gy,r[3],r[4],r[5],r[6]) for r,gx,gy in by.get(k,[])]
        ch,lk=V.update(ft[k],dets)
        log.append((ft[k],x[k],y[k],ch,lk))
    return V,np.array(log)
if __name__=='__main__':
    names=sys.argv[1:] or [os.path.basename(f)[:-4] for f in sorted(glob.glob(E+'/*.npz'))]
    for n in names:
        p=pose(n)
        if p is None: continue
        z=np.load(f'{E}/{n}.npz'); ft=z['ft']; x,y,h,ok=at(p,ft)
        for P in passes(p,ft):
            if P['branch'] is None: continue
            V,L=run_pass(z,ft,x,y,h,P)
            st=V.state(); ch={0:'-',1:'A',2:'B'}[st['choice']]
            # position of lock
            xl=np.nan
            if V.t_lock is not None: xl=L[np.argmin(abs(L[:,0]-V.t_lock)),1]
            # x where decision became == branch and stayed
            gt=1 if P['branch']=='A' else 2
            good=L[:,3]==gt; xs=np.nan
            if good[-1]:
                i=len(good)-1
                while i>0 and good[i-1]: i-=1
                xs=L[i,1]
            print(f"{n:34s} drove {P['branch']} -> {ch} locked={st['locked']} why={st['why']:6s} x_lock={xl:.2f} x_stable={xs:.2f} nA={st['nA']} nB={st['nB']} SA={st['SA']:.1f} SB={st['SB']:.1f} check={st['check']}")
