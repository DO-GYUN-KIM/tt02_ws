import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lane_sim import *
import numpy as np
R125=[('S',2.0),('L',1.25,90),('S',1.5),('R',1.25,90),('S',2.0)]
tracks={'R1.25':R125,'R1.0':'corner_R1.0','S자':'scurve_R1.0'}
dists={'외란없음':{},'µs비대칭':dict(left_gain=1.127,right_gain=0.873)}
vars_={'지금 k_head0.3':{},'k_head0.15':dict(k_head=0.15),'k_head0.0':dict(k_head=0.0),
 '방향30%':dict(head_blend=0.3),'k_head0.15+방향30%':dict(k_head=0.15,head_blend=0.3),'pure pursuit':dict(mode='pure_pursuit')}
for vn,vk in vars_.items():
  row=[]
  for tn,tr in tracks.items():
    c2=[];c4=[];med=[];fin=0;n=0
    for dn,dk in dists.items():
      for seed in range(4):
        r=Sim(tr,Params(view_y=0.8,seed=seed,**vk,**dk)).run(); n+=1
        if r.stopped: c2.append(0);c4.append(0);continue
        fin+=1
        s=r.arr('s'); m=s>=1.0; ec=r.arr('e_centre')[m]; ec=ec[~np.isnan(ec)]
        c2.append(np.mean(np.abs(ec)<=0.02)*100); c4.append(np.mean(np.abs(ec)<=0.04)*100); med.append(np.mean(np.abs(ec))*100)
    row.append(f"{tn}: ±2cm {np.mean(c2):5.1f}% ±4cm {np.mean(c4):5.1f}% 평균 {np.mean(med) if med else float('nan'):4.1f}cm 완주 {fin}/{n}")
  print(vn,' | '.join(row))
