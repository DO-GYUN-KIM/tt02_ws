import numpy as np, math, os
D='/tmp/fk/data'; E='/tmp/fk/ext'
SIGN=np.array([4.134,0.934])
NAMES=['slow_down','no_speed_limit','parking','fork_a','fork_b','light_stop','light_go','road_slow','road_crosswalk','road_a','road_b','box','cone']
def pose_obs(name):
    f=f'{D}/{name}_obs.npz'
    if not os.path.exists(f): return None
    F=np.load(f,allow_pickle=True)['frames']; ok=F[:,5]>0
    F=F[ok]; return dict(t=F[:,0],x=F[:,1],y=F[:,2],h=np.unwrap(F[:,3]))
def pose_npy(name):
    f=f'{D}/{name}_pose.npy'
    if not os.path.exists(f): return None
    P=np.load(f); ok=P[:,6]==1; P=P[ok]
    return dict(t=P[:,0],x=P[:,1],y=P[:,2],h=np.unwrap(P[:,3]))
def pose(name):
    return pose_obs(name) or pose_npy(name)
def at(p,t):
    i=np.searchsorted(p['t'],t); i=np.clip(i,1,len(p['t'])-1)
    gap=np.minimum(abs(p['t'][i]-t),abs(p['t'][i-1]-t))
    x=np.interp(t,p['t'],p['x']); y=np.interp(t,p['t'],p['y']); h=np.interp(t,p['t'],p['h'])
    ok=(gap<0.3)&(t>=p['t'][0])&(t<=p['t'][-1])
    return x,y,h,ok
def passes(p,ft):
    x,y,h,ok=at(p,ft)
    inz=ok&(x>1.8)&(x<7.6)&(y<2.0)&(y>-0.2)&(np.cos(h)<-0.5)
    idx=np.where(inz)[0]
    if not len(idx): return []
    segs=np.split(idx,np.where(np.diff(ft[idx])>2.0)[0]+1)
    out=[]
    for s in segs:
        m=(x[s]>2.9)&(x[s]<3.9)
        br=None
        if m.sum()>=3: br='A' if np.median(y[s][m])<0.93 else 'B'
        out.append(dict(k0=s[0],k1=s[-1],branch=br,xmin=x[s].min(),xmax=x[s].max()))
    return out
import sys, cv2
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_lane_follow/tt02_lane_follow')
import area_edges as AE
class Veh: cam_x=0.30; cam_y=0.0; cam_h=0.218; cam_pitch_deg=20.7; cam_yaw_deg=0.0
def ground_xy(K,u,v,veh=Veh):
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]; p=math.radians(veh.cam_pitch_deg)
    xo=(u-cx)/fx; yo=(v-cy)/fy; fwd=math.cos(p)-yo*math.sin(p); down=math.sin(p)+yo*math.cos(p)
    t=np.where(down>1e-3,veh.cam_h/np.maximum(down,1e-3),np.nan)
    return veh.cam_x+t*fwd, veh.cam_y+t*(-xo)
def make_ug(K,Dd):
    def ug(u,v):
        q=cv2.undistortPoints(np.c_[u,v].astype(np.float32).reshape(-1,1,2),K,Dd,P=K).reshape(-1,2)
        return ground_xy(K,q[:,0].astype(float),q[:,1].astype(float))
    return ug
def get_mask(z,j):
    H,W=z['mshape']; m=np.unpackbits(z['masks'][j])[:H*W].reshape(H,W)
    full=np.zeros((240,320),np.uint8); full[90:]=m; return full
def to_world(X,Y,x,y,h):
    c,s=math.cos(h),math.sin(h); return x+c*X-s*Y, y+s*X+c*Y
