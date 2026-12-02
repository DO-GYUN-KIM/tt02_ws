"""상태 격자(state lattice) 판 E: 격자 점 = (s, d, 기울기). 비용식은 plan_E와 같음. [시뮬 실험용]"""
import math, numpy as np
from numba import njit
import avoid_sim as A
from planE_nb import _interp

@njit(cache=True)
def ecost(sa,da,pa,sb,db,pb,n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR):
    L=sb-sa;J=0.0;ds=L/(n-1)
    for q in range(n):
        t=q/(n-1);t2=t*t;t3=t2*t
        S=sa+L*t
        D=(2*t3-3*t2+1)*da+(t3-2*t2+t)*L*pa+(-2*t3+3*t2)*db+(t3-t2)*L*pb
        dD=((6*t2-6*t)*da+(3*t2-4*t+1)*L*pa+(-6*t2+6*t)*db+(3*t2-2*t)*L*pb)/L
        ddD=((12*t-6)*da+(6*t-4)*L*pa+(-12*t+6)*db+(6*t-2)*L*pb)/(L*L)
        k=abs(ddD)/(1+dD*dD)**1.5
        if k>KL or abs(D)>DL: return np.inf
        psi=math.atan(dD);c=math.cos(psi);s_=math.sin(psi);clr=1e9
        for m in range(3):
            i=int(np.rint((S+co[m]*c-GS0)/RES));j=int(np.rint((D+co[m]*s_-GD0)/RES))
            i=min(max(i,0),NS-1);j=min(max(j,0),ND-1)
            v=edt[i,j]-CR
            if v<clr: clr=v
        if not soft and clr<MH: return np.inf
        vl=min(vmax,math.sqrt(ALAT/max(k,1e-6)))
        J+=wt*ds/vl+wc*ds*math.exp(-(clr-MH)/0.05)+wd*ds*D*D+wk*ds*k*k
        if soft: J+=wcoll*ds*max(MH-clr,0.0)
        if use_prev: J+=wcons*ds*(D-_interp(S,pS,pD))**2
    return J

@njit(cache=True)
def dp(s0,d0,p0,st,dset,pset,max_span,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR):
    nS=len(st);nD=len(dset);nH=len(pset)
    cost=np.full((nS,nD,nH),np.inf);pi=-np.ones((nS,nD,nH),np.int64);pa=-np.ones((nS,nD,nH),np.int64);ph=-np.ones((nS,nD,nH),np.int64)
    for i in range(nS):
        if st[i]-s0>max_span: break
        n=max(int((st[i]-s0)/0.05)+1,3)
        for b in range(nD):
            for g in range(nH):
                J=ecost(s0,d0,p0,st[i],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR)
                if J<cost[i,b,g]: cost[i,b,g]=J
    for i in range(nS):
        for a in range(nD):
            for h in range(nH):
                if not np.isfinite(cost[i,a,h]): continue
                for j in range(i+1,nS):
                    L=st[j]-st[i]
                    if L>max_span+1e-6: break
                    n=max(int(L/0.05)+1,3)
                    for b in range(nD):
                        for g in range(nH):
                            if b==a and g==h and pset[h]==0.0 and j!=i+1: continue
                            J=cost[i,a,h]+ecost(st[i],dset[a],pset[h],st[j],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR)
                            if J<cost[j,b,g]: cost[j,b,g]=J;pi[j,b,g]=i;pa[j,b,g]=a;ph[j,b,g]=h
    return cost,pi,pa,ph

def herm_dense(ks,kd,kp,s_to,step=0.05):
    Ss,Ds=[],[]
    for a in range(len(ks)-1):
        L=ks[a+1]-ks[a];n=max(int(L/step)+1,2);t=np.linspace(0,1,n)
        D=(2*t**3-3*t**2+1)*kd[a]+(t**3-2*t**2+t)*L*kp[a]+(-2*t**3+3*t**2)*kd[a+1]+(t**3-t**2)*L*kp[a+1]
        Ss.append(ks[a]+L*t[:-1]);Ds.append(D[:-1])
    Ss.append(np.arange(ks[-1],s_to+2.0,step));Ds.append(np.full(len(Ss[-1]),kd[-1]))
    return np.concatenate(Ss),np.concatenate(Ds)

def plan_SL(state,edt,vmax,prev,dset=A.DSET,ds_st=A.DS_ST,max_span=2.1,angles_deg=(-30,-15,0,15,30)):
    s0,d0,p0=state
    if s0>A.S_GOAL-0.4:
        return A.dense([s0,max(s0+0.9,A.S_GOAL)],[d0,0.0],s0,A.S_FINISH,p0)
    pset=np.tan(np.radians(np.array(angles_deg,float)))
    k0=math.floor(s0/ds_st)+1
    st=np.arange(k0*ds_st,A.S_GOAL+1e-6,ds_st)
    if st[-1]<A.S_GOAL-1e-6: st=np.append(st,A.S_GOAL)
    st=st[st>s0+0.25]
    up=prev is not None
    pS,pD=(np.ascontiguousarray(prev[0],float),np.ascontiguousarray(prev[1],float)) if up else (np.zeros(1),np.zeros(1))
    W=A.W
    cost,pi,pa,ph=dp(float(s0),float(d0),float(p0),st,np.asarray(dset,float),pset,max_span,edt,A.GS0,A.GD0,A.RES,A.NS,A.ND,pS,pD,up,vmax,A.KAPPA_LIM,A.D_LIM,A.M_HARD,A.SOFT,W['t'],W['c'],W['d'],W['cons'],W['k'],A.W_COLL,A.A_LAT,A.CIRC_OFF.astype(float),A.CIRC_R)
    nS=len(st);gb=int(np.argmin(np.abs(dset)));gh=int(np.argmin(np.abs(pset)))
    if not np.isfinite(cost[-1,gb,gh]): return None
    ks,kd,kp=[],[],[];i,a,h=nS-1,gb,gh
    while i>=0:
        ks.append(st[i]);kd.append(dset[a]);kp.append(pset[h]);i,a,h=pi[i,a,h],pa[i,a,h],ph[i,a,h]
    return herm_dense([s0]+ks[::-1],[d0]+kd[::-1],[p0]+kp[::-1],A.S_FINISH)
