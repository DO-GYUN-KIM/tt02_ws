import numpy as np, sys
from lib import *
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_mission_test/tt02_mission_test')
import fork_core as FC
from vote_eval import frames15
S=np.load('/tmp/fk/s07.npz')
def run(n):
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; d=z['dets']
    st=S[n+'|T/avoid/state']   # col0 = t, then data
    t=st[:,0]; mode=st[:,1]; s=st[:,2]; dd=st[:,3]
    segs=[]; on=None
    for i in range(len(t)):
        if mode[i]>=0.5 and on is None: on=i
        if mode[i]<0.5 and on is not None: segs.append((t[on],t[i-1],s[i-1],dd[i-1])); on=None
    if on is not None: segs.append((t[on],t[-1],s[-1],dd[-1]))
    p=pose(n)
    if p is not None: x,y,h,ok=at(p,ft)
    V=FC.ForkVote(); ks=frames15(ft); ug=make_ug(z['K'],z['D'])
    dd2=d[d[:,2]>=0.25]; GX,GY=ug((dd2[:,3]+dd2[:,5])/2,dd2[:,6]); by={}
    for r,gx,gy in zip(dd2,np.nan_to_num(GX,nan=99),np.nan_to_num(GY)): by.setdefault(int(r[0]),[]).append((r[1],r[2],gx,gy,*r[3:7]))
    arm_t=segs[0][0] if segs else None
    for k in ks:
        if arm_t is not None and ft[k]>=arm_t: V.arm(ft[k])
        V.update(ft[k],by.get(k,[]))
    T0=ft[0]
    print(n,'avoid segs:',['%.1f-%.1f s%.2f d%+.2f'%(a-T0,b-T0,c,e) for a,b,c,e in segs])
    stt=V.state()
    xl=''
    if V.t_lock is not None and p is not None:
        kk=np.argmin(abs(ft-V.t_lock)); xl='car x %.2f y %.2f ok%d'%(x[kk],y[kk],ok[kk])
    print('   vote',stt['choice'],'locked',stt['locked'],'why',stt['why'],'t_lock',None if V.t_lock is None else round(V.t_lock-T0,1),xl,'nA',stt['nA'],'nB',stt['nB'],'end t %.1f'%(ft[-1]-T0))
for n in sys.argv[1:]: run(n)
