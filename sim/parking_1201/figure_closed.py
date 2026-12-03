import sys, math, numpy as np, matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager as fm, pyplot as plt
from matplotlib.patches import Polygon
fm.fontManager.addfont('/root/.fonts/NanumGothic.ttf'); plt.rcParams['font.family'] = 'NanumGothic'
sys.path.insert(0, 'ros2/tt02_park')
import sim_closed as S, park_geom as G
from figure import base
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
for ax, e, title in [(axs[0], S.BASE, '기본 오차: 만점 99%'), (axs[1], S.X2, '오차 2배: 만점 91% (열린 루프 71%)')]:
    base(ax, '폐루프 전진 주차 — ' + title)
    rng = np.random.default_rng(3)
    for i in range(40):
        r = S.run(rng, e, cfg=dict(r_plan=0.9), trace=True)
        p = np.array(r['path']); ok = r['pen'] == 0 and not r['hit'] and not r['out']
        col = 'c' if ok else 'r'
        ax.plot(p[:, 0], p[:, 1], color=col, lw=.5, alpha=.6)
        ax.add_patch(Polygon(G.corners(*p[-1]), fill=False, ec=col, lw=.6))
fig.text(0.5, 0.01, '하늘색 = 만점, 빨강 = 선 침범·충돌. 각 40회. 코드 = park_core.py (ROS 노드와 같은 파일)', ha='center', fontsize=9)
plt.tight_layout(rect=(0, 0.04, 1, 1)); plt.savefig('주차_폐루프_1201.png', dpi=130)
