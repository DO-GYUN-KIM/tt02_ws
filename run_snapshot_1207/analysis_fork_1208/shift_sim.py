"""갈림길 차선 옮기기 시뮬: 가운데 차선에서 회피 계획기(AvoidPlanner, avoid.yaml 값)로 goal_d=±0.52 경로를 만들고
뒷축 pure pursuit + 조향 지연으로 따라감. 도면 좌표 (진행 -x). 섬 육각형·바깥 노란 선과 차체 여유."""
import sys, math, numpy as np
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_mission_test')
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_common')
from tt02_mission_test.avoid_core import AvoidPlanner, DEFAULT_CFG
from tt02_common.vehicle import load_yaml
VEH=load_yaml('/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_bringup/config/vehicle.yaml')
YM=0.9375   # 가운데 차선 중심 y
ISL=np.array([(4.30,0.94),(4.04,1.197),(2.78,1.197),(2.53,0.94),(2.78,0.678),(4.04,0.678)])
def seg_dist(P,A,B):
    AB=B-A; t=np.clip(((P-A)@AB)/(AB@AB),0,1); return np.hypot(*(A+t[:,None]*AB-P).T)
def inside(P,poly):
    x,y=P[:,0],P[:,1]; ins=np.zeros(len(P),bool); n=len(poly)
    for i in range(n):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%n]
        c=((y1>y)!=(y2>y))&(x<(x2-x1)*(y-y1)/(y2-y1+1e-12)+x1); ins^=c
    return ins
def body_pts(x,y,h,front=0.3225,rear=-0.053,half=0.095):
    xs=np.linspace(rear,front,8); B=np.r_[np.c_[xs,np.full(8,half)],np.c_[xs,np.full(8,-half)],np.c_[np.full(4,front),np.linspace(-half,half,4)]]
    c,s=math.cos(h),math.sin(h); return np.c_[x+c*B[:,0]-s*B[:,1], y+s*B[:,0]+c*B[:,1]]
def wheel_pts(x,y,h,wb=0.257,half=0.095):
    c,s=math.cos(h),math.sin(h); W=np.array([(0,half),(0,-half),(wb,half),(wb,-half)])
    return np.c_[x+c*W[:,0]-s*W[:,1], y+s*W[:,0]+c*W[:,1]]
def island_clear(P):
    d=np.min([seg_dist(P,ISL[i],ISL[(i+1)%6]) for i in range(6)],0); d[inside(P,ISL)]*=-1; return d.min()
def run(x_dec_fn, x0=7.0, y0=YM, v=0.25, lag=0.18, rate=1.2, goal_len=1.6, dt=0.05, cfg_over=None, h0=math.pi, fdd=0.0, fdh=0.0):
    """x_dec_fn(x) -> 0 모름 / 1 A / 2 B (그 위치의 투표 결정). 결정이 처음 나온 곳에서 옮기기 시작.
    회피 좌표: s = 앞(-x), d = 왼쪽(-y), th = h - pi (왼쪽 +)."""
    cfg=dict(DEFAULT_CFG); cfg.update(dict(kappa_frac=1.0,planner_impl='python',use_heading=False))
    if cfg_over: cfg.update(cfg_over)
    pl=AvoidPlanner(cfg,VEH)
    x,y,h=x0,y0,h0; delta=0.0; started=None; path=None; goal=None; t=0.0; tl=-1; s0=x0
    log=[]
    def line(dg, s_from):
        return pl.dense([s_from, s_from+3.0],[dg,dg], s_from+3.0)
    while x>2.6 and t<30:
        s=s0-x; d=-(y-YM); th=math.remainder(h-math.pi,2*math.pi)
        if started is not None:   # 회피 좌표 오차: 시작 때 옆 fdd [m], 방향 fdh [deg] 틀어짐
            ss=s-(s0-started[0]); b=math.radians(fdh); d=d+fdd+ss*math.sin(-b); th=th+b
        k=x_dec_fn(x)
        if started is None and k:
            started=(x,k); pl.reset()
            S=s0-4.13; Dd=-(0.93-YM); pl.add_points(np.array([S,S+0.01,S-0.01]),np.array([Dd,Dd,Dd]))
            goal=s+goal_len
        if started is not None:
            kk=k or started[1]
            pl.c['goal_d']=0.52 if kk==1 else -0.52
            if s<goal-0.05:
                if t-tl>=0.1-1e-9:
                    np_=pl.plan((s,d,math.tan(th)),goal,v,path)
                    if np_ is None: np_=pl.plan((s,d,math.tan(th)),goal,v,path,soft=True)
                    path=np_ or path; tl=t
                P=path if path is not None else line(pl.c['goal_d'],s)
            else:
                P=line(pl.c['goal_d'],s); cam=True     # 옮기기 끝 -> 카메라 차선 추종 (회피 좌표 오차 없음)
        else:
            P=line(0.0,s)
        if started is not None and s>=goal-0.05:
            s_t=s0-x; d_t=-(y-YM); th_t=math.remainder(h-math.pi,2*math.pi); cmd=pl.pursuit(P,(s_t,d_t,th_t),v)
        else:
            cmd=pl.pursuit(P,(s,d,th),v)
        tgt=delta+(cmd-delta)*min(1,dt/lag); delta+=max(-rate*dt,min(rate*dt,tgt-delta))
        x+=v*dt*math.cos(h); y+=v*dt*math.sin(h); h+=v*dt*math.tan(delta)/VEH.wb; t+=dt
        log.append((t,x,y,h,delta))
    L=np.array(log)
    near=L[L[:,1]<4.6]
    cl=min(island_clear(body_pts(*r[1:4])) for r in near)
    wl=min(island_clear(wheel_pts(*r[1:4])) for r in near)
    wo=min(min(wheel_pts(*r[1:4])[:,1].min()-0.157, 1.718-wheel_pts(*r[1:4])[:,1].max()) for r in L)
    y43=np.interp(4.3,L[::-1,1],L[::-1,2]); y38=np.interp(3.8,L[::-1,1],L[::-1,2])
    return dict(start=started, body_island=cl, wheel_island=wl, wheel_outer=wo, y_at_4_3=y43, y_at_3_8=y38, log=L)
if __name__=='__main__':
    for xd in [7.0,6.5,6.2,6.0,5.8,5.6,5.4,5.2]:
        for k in (1,2):
            r=run(lambda x,xd=xd,k=k: k if x<=xd else 0)
            print('decide at x %.1f %s: body-island %.3f wheel-island %.3f wheel-outer %.3f y@4.3 %.2f y@3.8 %.2f'%(xd,'AB'[k-1],r['body_island'],r['wheel_island'],r['wheel_outer'],r['y_at_4_3'],r['y_at_3_8']))
