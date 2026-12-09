import numpy as np, cv2
from scipy.ndimage import distance_transform_edt
D='/tmp/simroot/sim_1124/rl_1203/simdata/out/'
m=np.load(D+'map_masks.npz'); R=float(m['res']); Y=m['yel'].astype(np.uint8)
T=np.load(D+'track_B.npz'); H,W=Y.shape
xy=T['xy']; ix=(xy[:,0]/R).astype(int); iy=(H-1-(xy[:,1]/R)).astype(int)
cl=np.ones_like(Y); cl[iy,ix]=0
dist=distance_transform_edt(cl)*R
Yd=cv2.dilate(Y,np.ones((5,5),np.uint8))
yy,xx=np.mgrid[0:H,0:W]; Xw=(xx+.5)*R; Yw=(H-yy-.5)*R
extra=((Yw<2.0)&(Xw>1.8)&(Xw<8.7))|((Xw>6.1)&(Xw<7.75)&(Yw>3.3)&(Yw<4.65))
free=((1-Yd)&((dist<0.9)|extra)).astype(np.uint8)
n,lab=cv2.connectedComponents(free,connectivity=4)
ids=np.unique(lab[iy,ix]); ids=ids[ids>0]
road=np.isin(lab,ids)
road=cv2.dilate(road.astype(np.uint8),np.ones((5,5),np.uint8))&(1-Y)   # back to the line edge
print('area m2',road.sum()*R*R)
np.savez_compressed('road.npz',road=road.astype(np.uint8),res=R)
img=np.dstack([road*200,road*200,road*200]).astype(np.uint8); img[Y>0]=(0,200,255)
cv2.imwrite('road.png',img[::3,::3])
