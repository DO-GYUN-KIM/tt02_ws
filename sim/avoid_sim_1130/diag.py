import pickle, pandas as pd, numpy as np, sys
from multiprocessing import Pool
import avoid_sim as A
L,F=pickle.load(open('/tmp/claude-0/L200.pkl','rb'))
d=pd.read_csv('/tmp/claude-0/r200_final.csv')
b=d[(d.planner=='E')&(d.vmax==0.6)&(d['mode']=='lidar')&(d.fallback=='proceed')]
fail=b[(b.n_coll>0)&(b.feasible)].layout.tolist()
VAR={'base':{},'no_noise':{'noise':0},'no_delay':{'delay':False},'perfect':{'noise':0,'delay':False},
     'margin5':{'m':0.05},'perfect_oracle':{'noise':0,'delay':False,'oracle':True},'oracle':{'oracle':True}}
def job(a):
    li,vn=a; v=VAR[vn]; A.DIAG.clear(); A.DIAG.update({k:x for k,x in v.items() if k in('noise','delay')})
    A.M_HARD=v.get('m',0.02)
    r=A.run(L[li],'E',0.6,oracle=v.get('oracle',False),seed=li)
    return dict(layout=li,var=vn,n_coll=r['n_coll'],n_soft=r['n_soft'],min_clr=r['min_clr'])
if __name__=='__main__':
    jobs=[(li,vn) for li in fail for vn in VAR]
    with Pool(4) as p: R=p.map(job,jobs)
    R=pd.DataFrame(R); R.to_csv('/tmp/claude-0/diag.csv',index=False)
    print(len(fail)); print(R.groupby('var').agg(clean=('n_coll',lambda s:(s==0).sum()),coll=('n_coll','mean'),soft=('n_soft',lambda s:(s>0).mean())))
