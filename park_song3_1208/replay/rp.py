import sys, math, numpy as np, cv2, pickle, types
sys.path.insert(0,'/tmp/s3src/run_snapshot_1207/tt02_ws_song3_src/tt02_lane_follow')
from mcap.stream_reader import StreamReader
from mcap.records import Schema, Channel, Message
from mcap_ros2.decoder import DecoderFactory
from ultralytics import YOLO
from tt02_lane_follow.park_vision import ground_xy
from tt02_lane_follow.perline import PerLineEstimator
from tt02_lane_follow.plfast import FastLC
f, tag, t_lo, t_hi = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
veh = types.SimpleNamespace(cam_x=0.30, cam_y=0.0, cam_h=0.218, cam_pitch_deg=20.7, cam_yaw_deg=0.0)
L=0.257
df=DecoderFactory(); sch={}; ch={}; dec={}
want={'/camera/image_raw/compressed','/camera/camera_info','/lane_follow/steer_rad','/lane_follow/debug','/lane/area_width'}
K=D=None; frames=[]; steer=[]; dbg=[]; aw=[]; t0=None
try:
  for r in StreamReader(open(f,'rb')).records:
    if isinstance(r,Schema): sch[r.id]=r
    elif isinstance(r,Channel): ch[r.id]=r
    elif isinstance(r,Message):
        c=ch[r.channel_id]
        if c.topic not in want: continue
        t=r.log_time*1e-9
        if t0 is None: t0=t
        t-=t0
        if t>t_hi: break
        if c.id not in dec: dec[c.id]=df.decoder_for(c.message_encoding, sch[c.schema_id])
        m=dec[c.id](r.data)
        if c.topic=='/camera/camera_info' and K is None: K=np.array(m.k).reshape(3,3); D=np.array(m.d)
        elif c.topic=='/lane_follow/steer_rad': steer.append((t,m.data))
        elif c.topic=='/lane_follow/debug': dbg.append([t]+list(m.data))
        elif c.topic=='/lane/area_width': aw.append((t,m.data))
        elif c.topic=='/camera/image_raw/compressed' and t>=t_lo: frames.append((t,bytes(m.data)))
except Exception as e: print('stop',e)
steer=np.array(steer); dbg=np.array(dbg); aw=np.array(aw)
model=YOLO(sys.argv[5])
names=model.names; want_c=[k for k,v in names.items() if v in ('lane_yellow','lane_white_dashed')]
print(names, want_c)
est=PerLineEstimator(FastLC)
out=[]; tprev=None; P_all=[]
for t,b in frames:
    img=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    r=model.predict(img[:, :, ::-1][:, :, ::-1], conf=0.3, verbose=False, retina_masks=True)[0]
    u=v=np.zeros(0)
    if r.masks is not None:
        cl=r.boxes.cls.cpu().numpy().astype(int); mk=r.masks.data.cpu().numpy()
        sel=np.isin(cl,want_c)
        if sel.any():
            M=(mk[sel].max(0)>0.5); M[:180]=False
            M2=np.zeros_like(M); M2[1::2,1::2]=M[1::2,1::2]
            v,u=np.nonzero(M2)
    if len(u)>300:
        idx=np.linspace(0,len(u)-1,300).astype(int); u,v=u[idx],v[idx]
    if len(u):
        q=cv2.undistortPoints(np.c_[u,v].astype(np.float32).reshape(-1,1,2),K,D,P=K).reshape(-1,2)
        X,Y=ground_xy(K,veh,q[:,0].astype(float),q[:,1].astype(float))
    else: X=Y=np.zeros(0)
    ok=np.isfinite(X)&(X-0.30<=1.30)&(np.abs(Y)<=0.60)
    pts=np.c_[X[ok],Y[ok]]
    if tprev is not None:
        dt=t-tprev
        k=np.searchsorted(dbg[:,0],t)-1; vv=dbg[max(k,0),8] if len(dbg) else 0.3
        if not np.isfinite(vv) or vv<=0: vv=0.0
        ks=np.searchsorted(steer[:,0],t)-1; d=steer[max(ks,0),1]
        ds=vv*dt; dth=ds*math.tan(d)/L
        est.propagate(ds*math.cos(dth/2), ds*math.sin(dth/2), dth)
    tprev=t
    lp,mode=est.update(pts,t)
    k=np.searchsorted(dbg[:,0],t)-1; ka=np.searchsorted(aw[:,0],t)-1
    yr=Y[ok][(X[ok]>0.75)&(X[ok]<1.05)]
    P_all.append((t,pts));
    out.append((t,lp[0],lp[1],mode,dbg[k,1],dbg[k,2],aw[ka,1], yr.max() if len(yr) else np.nan, yr.min() if len(yr) else np.nan, len(pts)))
pickle.dump((out,P_all),open(tag+'_rp.pkl','wb'))
for o in out[::6]:
    print(f'{o[0]:7.2f} LINE e0 {o[1]:+.3f} psi {math.degrees(o[2]):+6.1f} {o[3]!s:>8} | AREA e0 {o[4]:+.3f} psi {math.degrees(o[5]):+6.1f} W {o[6]:.2f} | lineY max {o[7]:+.2f} min {o[8]:+.2f} n {o[9]}')
