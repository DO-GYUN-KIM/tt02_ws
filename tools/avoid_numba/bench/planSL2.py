"""상태 격자 빠른 판: (1) 곡선 끝점 곡률 먼저 검사해 불가능한 연결을 바로 버림, (2) 도착 점별로 나눠 여러 코어 병렬.
planSL과 같은 답(같은 비용식, 같은 동점 순서)을 목표. [시뮬 실험용]"""
import math, numpy as np
from numba import njit, prange
import avoid_sim as A
from planSL import ecost, herm_dense

@njit(cache=True)
def end_ok(da,pa,db,pb,L,KL):
    # t=1 끝점 곡률 (t=0은 ecost 첫 표본에서 이미 바로 걸러짐)
    dD=pb; ddD=((6.0)*da+(2.0)*L*pa+(-6.0)*db+(4.0)*L*pb)/(L*L)
    if abs(ddD)/(1+dD*dD)**1.5>KL: return False
    dD=pa; ddD=((-6.0)*da+(-4.0)*L*pa+(6.0)*db+(-2.0)*L*pb)/(L*L)
    return abs(ddD)/(1+dD*dD)**1.5<=KL

@njit(cache=True,parallel=True)
def dp(s0,d0,p0,st,dset,pset,max_span,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR):
    nS=len(st);nD=len(dset);nH=len(pset);nT=nD*nH
    cost=np.full((nS,nD,nH),np.inf);pi=-np.ones((nS,nD,nH),np.int64);pa=-np.ones((nS,nD,nH),np.int64);ph=-np.ones((nS,nD,nH),np.int64)
    for i in range(nS):
        if st[i]-s0>max_span: break
        n=max(int((st[i]-s0)/0.05)+1,3)
        for q in prange(nT):
            b=q//nH;g=q%nH
            if not end_ok(d0,p0,dset[b],pset[g],st[i]-s0,KL): continue
            J=ecost(s0,d0,p0,st[i],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR)
            if J<cost[i,b,g]: cost[i,b,g]=J
    for j in range(nS):
        for q in prange(nT):
            b=q//nH;g=q%nH
            best=cost[j,b,g];bi=pi[j,b,g];ba=pa[j,b,g];bh=ph[j,b,g]
            for i in range(j):
                L=st[j]-st[i]
                if L>max_span+1e-6: continue
                n=max(int(L/0.05)+1,3)
                for a in range(nD):
                    for h in range(nH):
                        c0=cost[i,a,h]
                        if not np.isfinite(c0): continue
                        if b==a and g==h and pset[h]==0.0 and j!=i+1: continue
                        if not end_ok(dset[a],pset[h],dset[b],pset[g],L,KL): continue
                        J=c0+ecost(st[i],dset[a],pset[h],st[j],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR)
                        if J<best: best=J;bi=i;ba=a;bh=h
            cost[j,b,g]=best;pi[j,b,g]=bi;pa[j,b,g]=ba;ph[j,b,g]=bh
    return cost,pi,pa,ph

def plan_SL2(state,edt,vmax,prev,dset=A.DSET,ds_st=A.DS_ST,max_span=2.1,angles_deg=(-20,0,20)):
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
