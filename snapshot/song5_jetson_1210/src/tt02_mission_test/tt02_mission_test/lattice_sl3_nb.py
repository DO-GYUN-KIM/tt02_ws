"""방향 3개 상태 격자(SL3) numba 판. 격자 점 = (s, d, 기울기). 비용식은 E와 같음.
원본: 회피 연구 스레드 tools/avoid_numba/bench/planSL.py(ecost, herm_dense) + planSL2.py(end_ok, 병렬 dp), 커밋 86abd89.
12-02 도균 요청으로 회피 노드에 넣음 (planner_impl: sl3). avoid_sim 없이 단독 import 되게 필요한 부분만 옮김. 계산 내용은 그대로."""
import numpy as np
import math
from numba import njit, prange
from .lattice_dp_nb import _interp


@njit(cache=True)
def ecost(sa,da,pa,sb,db,pb,n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,KR,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR,GD_TGT=0.0):
    L=sb-sa;J=0.0;ds=L/(n-1)
    for q in range(n):
        t=q/(n-1);t2=t*t;t3=t2*t
        S=sa+L*t
        D=(2*t3-3*t2+1)*da+(t3-2*t2+t)*L*pa+(-2*t3+3*t2)*db+(t3-t2)*L*pb
        dD=((6*t2-6*t)*da+(3*t2-4*t+1)*L*pa+(-6*t2+6*t)*db+(3*t2-2*t)*L*pb)/L
        ddD=((12*t-6)*da+(6*t-4)*L*pa+(-12*t+6)*db+(6*t-2)*L*pb)/(L*L)
        ks=ddD/(1+dD*dD)**1.5;k=abs(ks)   # + 왼쪽. 12-03: 좌 KL / 우 KR
        if ks>KL or -ks>KR or abs(D)>DL: return np.inf
        psi=math.atan(dD);c=math.cos(psi);s_=math.sin(psi);clr=1e9
        for m in range(3):
            i=int(np.rint((S+co[m]*c-GS0)/RES));j=int(np.rint((D+co[m]*s_-GD0)/RES))
            i=min(max(i,0),NS-1);j=min(max(j,0),ND-1)
            v=edt[i,j]-CR
            if v<clr: clr=v
        if not soft and clr<MH: return np.inf
        vl=min(vmax,math.sqrt(ALAT/max(k,1e-6)))
        J+=wt*ds/vl+wc*ds*math.exp(-(clr-MH)/0.05)+wd*ds*(D-GD_TGT)**2+wk*ds*k*k
        if soft: J+=wcoll*ds*max(MH-clr,0.0)
        if use_prev: J+=wcons*ds*(D-_interp(S,pS,pD))**2
    return J

@njit(cache=True)
def end_ok(da,pa,db,pb,L,KL,KR):
    # t=1 끝점 곡률 (t=0은 ecost 첫 표본에서 이미 바로 걸러짐)
    dD=pb; ddD=((6.0)*da+(2.0)*L*pa+(-6.0)*db+(4.0)*L*pb)/(L*L)
    ks=ddD/(1+dD*dD)**1.5
    if ks>KL or -ks>KR: return False
    dD=pa; ddD=((-6.0)*da+(-4.0)*L*pa+(6.0)*db+(-2.0)*L*pb)/(L*L)
    ks=ddD/(1+dD*dD)**1.5
    return ks<=KL and -ks<=KR

@njit(cache=True,parallel=True)
def dp(s0,d0,p0,st,dset,pset,max_span,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,KR,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR,GD_TGT=0.0):
    nS=len(st);nD=len(dset);nH=len(pset);nT=nD*nH
    cost=np.full((nS,nD,nH),np.inf);pi=-np.ones((nS,nD,nH),np.int64);pa=-np.ones((nS,nD,nH),np.int64);ph=-np.ones((nS,nD,nH),np.int64)
    for i in range(nS):
        if st[i]-s0>max_span: break
        n=max(int((st[i]-s0)/0.05)+1,3)
        for q in prange(nT):
            b=q//nH;g=q%nH
            if not end_ok(d0,p0,dset[b],pset[g],st[i]-s0,KL,KR): continue
            J=ecost(s0,d0,p0,st[i],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,KR,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR,GD_TGT)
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
                        if not end_ok(dset[a],pset[h],dset[b],pset[g],L,KL,KR): continue
                        J=c0+ecost(st[i],dset[a],pset[h],st[j],dset[b],pset[g],n,edt,GS0,GD0,RES,NS,ND,pS,pD,use_prev,vmax,KL,KR,DL,MH,soft,wt,wc,wd,wcons,wk,wcoll,ALAT,co,CR,GD_TGT)
                        if J<best: best=J;bi=i;ba=a;bh=h
            cost[j,b,g]=best;pi[j,b,g]=bi;pa[j,b,g]=ba;ph[j,b,g]=bh
    return cost,pi,pa,ph

def herm_dense(ks,kd,kp,s_to,step=0.05):
    Ss,Ds=[],[]
    for a in range(len(ks)-1):
        L=ks[a+1]-ks[a];n=max(int(L/step)+1,2);t=np.linspace(0,1,n)
        D=(2*t**3-3*t**2+1)*kd[a]+(t**3-2*t**2+t)*L*kp[a]+(-2*t**3+3*t**2)*kd[a+1]+(t**3-t**2)*L*kp[a+1]
        Ss.append(ks[a]+L*t[:-1]);Ds.append(D[:-1])
    Ss.append(np.arange(ks[-1],s_to+2.0,step));Ds.append(np.full(len(Ss[-1]),kd[-1]))
    return np.concatenate(Ss),np.concatenate(Ds)

