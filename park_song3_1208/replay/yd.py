import sys, numpy as np, cv2, pickle
from mcap.stream_reader import StreamReader
from mcap.records import Schema, Channel, Message
from mcap_ros2.decoder import DecoderFactory
from ultralytics import YOLO
f,tag,lo,hi=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); W=sys.argv[5:]
df=DecoderFactory(); sch={}; ch={}; dec={}; t0=None; fr=[]; dbg=[]
try:
  for r in StreamReader(open(f,'rb')).records:
    if isinstance(r,Schema): sch[r.id]=r
    elif isinstance(r,Channel): ch[r.id]=r
    elif isinstance(r,Message):
        c=ch[r.channel_id]
        if c.topic not in ('/camera/image_raw/compressed','/lane_follow/debug'): continue
        t=r.log_time*1e-9
        if t0 is None: t0=t
        t-=t0
        if t>hi: break
        if c.id not in dec: dec[c.id]=df.decoder_for(c.message_encoding, sch[c.schema_id])
        m=dec[c.id](r.data)
        if c.topic=='/lane_follow/debug': dbg.append((t,m.data[7]))
        elif t>=lo: fr.append((t,bytes(m.data)))
except Exception as e: print('stop',e)
res={}
for w in W:
    mdl=YOLO(w); nm=mdl.names; pid=[k for k,v in nm.items() if v=='parking'][0]
    rows=[]
    for t,b in fr:
        img=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
        r=mdl.predict(img,conf=0.10,verbose=False)[0]
        cl=r.boxes.cls.cpu().numpy().astype(int); cf=r.boxes.conf.cpu().numpy(); xy=r.boxes.xyxy.cpu().numpy()
        k=np.where(cl==pid)[0]
        if len(k): j=k[np.argmax(cf[k])]; rows.append((t,cf[j],*xy[j]))
        else: rows.append((t,0.0,np.nan,np.nan,np.nan,np.nan))
    res[w]=np.array(rows)
pickle.dump((res,np.array(dbg)),open(tag+'_yd.pkl','wb')); print('done',len(fr))
