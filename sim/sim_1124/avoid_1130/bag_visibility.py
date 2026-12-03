import numpy as np, math, sys, json
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, koreanize_matplotlib
from vis import load
out={}
fig,axs=plt.subplots(len(sys.argv[1:]),1,figsize=(8,2.4*len(sys.argv[1:])),squeeze=False)
for k_,run in enumerate(sys.argv[1:]):
    P,T=load(run)
    insec=np.where((T[:,2]<1.9)&(T[:,1]>4.6)&(T[:,1]<8.9))[0]
    i0,i1=insec[0],insec[-1]
    rows=[]
    for i in range(i0,i1+1):
        m=P[:,2]==i; Pi=P[m]
        # map filter: inside 3-lane section band; ahead of car along -x
        keep=(Pi[:,1]>0.22)&(Pi[:,1]<1.66)&(Pi[:,0]>4.3)&(Pi[:,0]<T[i,1]-0.05)
        Q=Pi[keep]
        if len(Q)==0: rows.append((T[i,0],T[i,1],0,[] )); continue
        ij=np.floor(Q[:,:2]/0.04).astype(int); ij-=ij.min(0)
        g=np.zeros(ij.max(0)+1,bool); g[ij[:,0],ij[:,1]]=True
        lab,n=ndimage.label(ndimage.binary_dilation(g,iterations=1))
        cl=[]
        for L in range(1,n+1):
            sel=lab[ij[:,0],ij[:,1]]==L
            if sel.sum()>=3: cl.append((float(Q[sel,3].min()), float(Q[sel,0].mean()), float(Q[sel,1].mean())))
        rows.append((T[i,0],T[i,1],len(cl),cl))
    t0=rows[0][0]
    tt=np.array([r[0]-t0 for r in rows]); xs=np.array([r[1] for r in rows]); nv=np.array([r[2] for r in rows])
    far=np.array([max([c[0] for c in r[3]],default=np.nan) for r in rows])
    # entry: first scan where car x < 8.6 in section
    e=np.where(xs<8.6)[0][0]
    out[run]=dict(n_visible_at_entry=int(nv[e]),ranges_at_entry=sorted(round(c[0],2) for c in rows[e][3]),
                  max_visible=int(nv.max()),median_visible=float(np.median(nv)),dur_s=float(tt[-1]))
    print(run,out[run])
    ax=axs[k_,0]; ax.plot(xs,nv,c='#257de0',label='앞에 보이는 물체 수'); ax.set_xlim(9,4.4); ax.set_ylabel('물체 수')
    ax2=ax.twinx(); ax2.plot(xs,far,c='#f47230',lw=1,label='가장 먼 물체 거리 [m]'); ax2.set_ylabel('거리 [m]')
    ax.set_title(f'{run}: 3차선 구간 안에서 차 위치(맵 x)별 LiDAR에 보인 앞쪽 물체',fontsize=9); ax.set_xlabel('차 위치 x [m] (오른쪽→왼쪽 진행)')
    ax.legend(loc='upper left',fontsize=7); ax2.legend(loc='upper right',fontsize=7)
fig.tight_layout(); fig.savefig('vis_count.png',dpi=120)
json.dump(out,open('vis_summary.json','w'),indent=1)
