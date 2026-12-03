"""민감도 분석: 실측 안 한 값을 하나씩 바꿔 E 성능 변화. python sens.py out.csv"""
import pickle, sys, csv
from multiprocessing import Pool
import avoid_sim as A
L, F = pickle.load(open('/tmp/claude-0/L200.pkl', 'rb'))
LAY = [(i, B) for i, B in enumerate(L) if len(B) in (5, 6)] + [(-2, A.bag_layout('hi_2')), (-3, A.bag_layout('hi_3'))]
VAR = [('기준', {}, 0.6)] + \
      [(f'조향지연 {x}s', {'delay_s': x}, 0.6) for x in (0.04, 0.15, 0.25)] + \
      [(f'조향속도 {x}rad/s', {'rate': x}, 0.6) for x in (2.5, 10.0)] + \
      [(f'위치오차 x{x}', {'noise': x}, 0.6) for x in (0, 2, 3)] + \
      [(f'실제 최소반경 {x}m', {'R_true': x}, 0.6) for x in (0.70, 0.80, 0.85)] + \
      [(f'상자 {x}m', {'box': x}, 0.6) for x in (0.25, 0.35, 0.40)] + \
      [(f'속도 {v}m/s', {}, v) for v in (0.8, 1.2, 1.5)]
def job(a):
    (li, B), (name, d, v) = a
    A.DIAG.clear(); A.DIAG.update(d); A.BOX = d.get('box', 0.30)
    r = A.run(B, 'E', v, seed=abs(li))
    return dict(var=name, layout=li, n_box=len(B), n_coll=r['n_coll'], n_line=r['n_line'], result=r['result'], score=r['score'], t=r['t'], min_clr=r['min_clr'])
if __name__ == '__main__':
    jobs = [(l, v) for v in VAR for l in LAY]
    with Pool(4) as p, open(sys.argv[1], 'w', newline='', encoding='utf-8') as f:
        w = None
        for r in p.imap_unordered(job, jobs, chunksize=2):
            if w is None:
                w = csv.DictWriter(f, list(r)); w.writeheader()
            w.writerow(r); f.flush()
    print('done', len(jobs))
