import numpy as np, sys
from lib import *
def cone_tl(n, conf=0.4):
    z=np.load(f'{E}/{n}.npz'); ft=z['ft']; d=z['dets']; p=pose(n); x,y,h,ok=at(p,ft)
    K,Dd=z['K'],z['D']; ug=make_ug(K,Dd)
    c=d[(d[:,1]==12)&(d[:,2]>=conf)]
    X,Y=ug((c[:,3]+c[:,5])/2,c[:,6]); 
    return z,ft,x,y,h,ok,c,X,Y
if __name__=='__main__':
    n=sys.argv[1]
    z,ft,x,y,h,ok,c,X,Y=cone_tl(n)
    for P in passes(pose(n),ft):
        print(P['branch'])
        for k in range(P['k0'],min(P['k1']+150,len(ft)),6):
            m=(c[:,0]==k)&np.isfinite(X)
            if not m.any(): continue
            Xs=np.sort(X[m]); near=(X[m]<1.2)&(np.abs(Y[m])<0.6)
            print('  x%.2f y%.2f hd%4.0f ncone %2d minX %.2f near(<1.2,|Y|<.6) %d'%(x[k],y[k],np.degrees(h[k])%360,m.sum(),Xs[0],near.sum()))
