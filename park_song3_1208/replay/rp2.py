import sys, math, pickle, numpy as np
sys.path.insert(0,'/home/user/tt02_ws/run_snapshot_1207/tt02_ws_song3_src/tt02_lane_follow')
from tt02_lane_follow.park_lane import left_line_lane
from tt02_lane_follow.perline import PerLineEstimator
from tt02_lane_follow.plfast import FastLC
import types
from mcap.stream_reader import StreamReader
from mcap.records import Schema, Channel, Message
from mcap_ros2.decoder import DecoderFactory
tag,f=sys.argv[1],sys.argv[2]
out,P=pickle.load(open(f'{tag}_rp.pkl','rb'))
# motion: steer + v from bag
df=DecoderFactory(); sch={}; ch={}; dec={}; t0=None; st=[]; dbg=[]
tmax=P[-1][0]
try:
  for r in StreamReader(open(f,'rb')).records:
    if isinstance(r,Schema): sch[r.id]=r
    elif isinstance(r,Channel): ch[r.id]=r
    elif isinstance(r,Message):
        c=ch[r.channel_id]
        if c.topic not in ('/lane_follow/steer_rad','/lane_follow/debug'): continue
        t=r.log_time*1e-9
        if t0 is None: t0=t
        t-=t0
        if t>tmax: break
        if c.id not in dec: dec[c.id]=df.decoder_for(c.message_encoding, sch[c.schema_id])
        m=dec[c.id](r.data)
        (st if c.topic.endswith('steer_rad') else dbg).append((t,m.data if np.isscalar(m.data) else m.data[7]))
except Exception as e: pass
st=np.array(st); dbg=np.array(dbg)
est=PerLineEstimator(FastLC); prev=None; tp=None; rows=[]
for (t,pts),o in zip(P,out):
    if tp is not None:
        dt=t-tp; v=dbg[max(np.searchsorted(dbg[:,0],t)-1,0),1]; v=v if np.isfinite(v) and v>0 else 0
        d=st[max(np.searchsorted(st[:,0],t)-1,0),1]; ds=v*dt; dth=ds*math.tan(d)/0.257
        est.propagate(ds*math.cos(dth/2), ds*math.sin(dth/2), dth)
        if prev is not None:   # 지난 곡선도 차 움직임만큼 옮김 (근사: 옆으로만)
            a,b,c=prev; prev=[a - ds*math.sin(math.atan(b)) - 0*dth, b - dth, c]
    tp=t
    q,coef,info=left_line_lane(pts[:,0],pts[:,1],prev)
    if coef is not None: prev=coef
    lp,mode=est.update(q if q is not None else np.zeros((0,2)),t)
    X,Y=pts[:,0],pts[:,1]; m=(X>0.55)&(X<0.95)&(Y>0.05)&(Y<0.45)
    if m.sum()>8: bb,aa=np.polyfit(X[m],Y[m],1); truth=(aa-0.26, math.degrees(math.atan(bb)))
    else: truth=(np.nan,np.nan)
    rows.append((t,truth[0],truth[1],lp[0],math.degrees(lp[1]),mode,o[1],math.degrees(o[2])))
R=rows
err=np.array([(r[3]-r[1], r[4]-r[2]) for r in R if np.isfinite(r[1])])
old=np.array([(r[6]-r[1], r[7]-r[2]) for r in R if np.isfinite(r[1])])
import json; json.dump(R,open(tag+"_R.json","w"),default=float)
print(tag,"프레임",len(R),'새방식 가운데오차 중앙 %.3f 최대 %.3f | 방향오차 중앙 %.1f 최대 %.1f'%(np.median(np.abs(err[:,0])),np.abs(err[:,0]).max(),np.median(np.abs(err[:,1])),np.abs(err[:,1]).max()))
print(tag,'선모델+perline 그대로: 가운데오차 중앙 %.3f 최대 %.3f | 방향 중앙 %.1f 최대 %.1f'%(np.median(np.abs(old[:,0])),np.abs(old[:,0]).max(),np.median(np.abs(old[:,1])),np.abs(old[:,1]).max()))
for r in R[::8]: print(f'{r[0]:7.2f} 왼선기준 {r[1]:+.3f} {r[2]:+5.1f} | 새 {r[3]:+.3f} {r[4]:+5.1f} {r[5]:>9} | 그대로 {r[6]:+.3f} {r[7]:+5.1f}')
