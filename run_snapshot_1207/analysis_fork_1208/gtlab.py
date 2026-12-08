import numpy as np, os
from lib import *
B07=['avoid_run_1207_171731','avoid_run_1207_172335','avoid_run_1207_174225','avoid_run_1207_174415_fast15','avoid_run_1207_174618','avoid_run_1207_174742','avoid_run_1207_174945','avoid_run_1207_175046_fast','lane_run_1207_142824','lane_run_1207_142957','lane_run_1207_142655']
A03=['lane_run_1203_185210_avoid','lane_run_1203_185317_avoid','lane_run_1203_185441_avoid','lane_run_1203_185550_avoid','lane_run_1203_184629_avoid','manual_1203_183518']
B03=['manual_1203_183845','manual_1203_141201']
PASSBAGS=['man_1201_142925_lo','man_1201_143111_lo','man_1201_143324_lo','man_1201_143714_lo2','man_1201_143914_lo3','run_hi_1_143217','run_hi_2_143313','run_hi_3_143603','run_lo_1_142502','run_lo_2_142730','run_lo_3_143031']
def labels(n):
    z=np.load(f'{E}/{n}.npz'); d=z['dets']; ft=z['ft']
    gt=np.zeros(len(d),int)
    if n in B07 or n in B03: gt[:]=2
    elif n in A03: gt[:]=1
    elif n in PASSBAGS:
        p=pose(n)
        if p is None: return d,gt
        for P in passes(p,ft):
            if P['branch'] is None: continue
            t0=ft[P['k0']]-8; t1=ft[P['k1']]
            k=d[:,0].astype(int); m=(ft[k]>=t0)&(ft[k]<=t1)
            gt[m]=1 if P['branch']=='A' else 2
    return d,gt
