# 폐루프 주차 시뮬: park_core.py (ROS 노드와 같은 코드)를 그대로 돌려 만점 확률을 구함
import sys, math, json, numpy as np
sys.path.insert(0, 'ros2/tt02_park')
from tt02_park.park_core import ParkController
import park_geom as G
from montecarlo import penalty
BOX = [((n['x0'] + n['x1']) / 2, (G.SLOT['y0'] + G.SLOT['y1']) / 2) for n in G.NEIGH]
LINE_X = 5.63

def run(rng, e, cfg=None, use_cam=True, use_lidar=True, shrink=0.0, dt=0.05, trace=False, left_shift=0.0, shift_from=None):
    R_scale = rng.uniform(*e['R'])
    box_half_true = 0.15 + rng.normal(0, e['box_size'])
    x, y, yaw = 4.6, G.LANE_Y + rng.normal(0, e['y']), math.radians(rng.normal(0, e['th']))
    # odom 드리프트: 이동거리에 비례하는 위치·방향 오차 (odom = 참값을 조금 비튼 것)
    drift_yaw_rate = math.radians(rng.normal(0, e['odom_yaw_per_m'])); drift_scale = 1 + rng.normal(0, e['odom_scale'])
    ox, oy, oyaw = x, y, yaw      # odom 자세 (처음엔 참값과 같다고 둠)
    ctl = ParkController(cfg); ctl.activate()
    kap = 0.0; v = 0.30; seen_line = False; t = 0.0; out = hit = False; path = []
    stop_true = max(0.0, rng.normal(ctl.c['stop_dist'], e['stop']))
    lidar_t = 0.0; stopping = None
    lane_bias = rng.normal(0, e['lane_lat'])   # 차선 추종의 좌우 치우침 (런마다 일정)
    def to_odom(px, py):   # 참 좌표의 점을 odom 좌표로 (차 기준 상대 위치는 같게)
        dx, dy = px - x, py - y; c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = dx * c + dy * s, -dx * s + dy * c          # 차 기준
        c2, s2 = math.cos(oyaw), math.sin(oyaw)
        return ox + lx * c2 - ly * s2, oy + lx * s2 + ly * c2
    while t < 20:
        t += dt
        # --- 센서 ---
        d_line = LINE_X - x
        if use_cam and not seen_line and d_line < 0.80:
            seen_line = True
            ctl.est.on_white_line((ox, oy, oyaw), d_line / math.cos(yaw) + rng.normal(0, e['cam']),
                                  lateral_offset=(y - G.LANE_Y) + rng.normal(0, e['lane_lat']),
                                  lane_heading_rel=-yaw + math.radians(rng.normal(0, e['lane_head'])))
        elif not use_cam and ctl.est.lane_yaw is None and d_line < 0.80:
            ly = oyaw - yaw + math.radians(rng.normal(0, e['lane_head']))
            ctl.est.set_lane(ox + (y - G.LANE_Y + rng.normal(0, e['lane_lat'])) * math.sin(ly),
                             oy - (y - G.LANE_Y) * math.cos(ly), ly)    # 카메라 없이도 차로 방향은 차선 추종에서 앎
        lidar_t += dt
        if use_lidar and lidar_t >= 0.1 and ctl.est.lane_yaw is not None:
            lidar_t = 0.0
            pts = []
            for bx, by in BOX:
                if math.hypot(bx - x, by - y) < 2.5:
                    fx, fy = bx + rng.normal(0, e['lidar']), by + box_half_true + rng.normal(0, e['lidar'])  # 차로 쪽 면
                    pts.append(to_odom(fx, fy))
            ctl.est.on_lidar(pts)
        # --- 제어 ---
        if stopping is None:
            o = ctl.step((ox, oy, oyaw))
            if o['kappa'] is None:   # SEARCH 중엔 차선 추종이 조향: 차로 가운데 오차를 줄이는 간단한 P 제어 (측정 잡음 포함)
                tgt = left_shift if (shift_from is None or x >= shift_from) else 0.0   # 표지판 본 뒤 차로 안에서 왼쪽으로
                lat = (y - G.LANE_Y - tgt) + lane_bias + rng.normal(0, e['lane_lat'])
                k_cmd = -2.5 * lat - 1.2 * yaw
            else:
                k_cmd = o['kappa']
            v_cmd = 0.30 if o['v'] is None else o['v']
            if o['state'] in ('STOP', 'ABORT'):
                stopping = stop_true; state = o['state']
        else:
            v_cmd = v
        # --- 차 (참값) ---
        kmax_true = 1.0 / (ctl.c['r_min'] * R_scale)
        k_tgt = max(-kmax_true, min(kmax_true, k_cmd / R_scale))
        kap += (k_tgt - kap) * min(1.0, dt / e['steer_tau'])
        if stopping is not None:
            h = min(v * dt, stopping); stopping -= h
        else:
            v += (v_cmd - v) * min(1.0, dt / 0.15); h = v * dt
        yaw += kap * h; x += h * math.cos(yaw); y += h * math.sin(yaw)
        oyaw += (kap * h) + drift_yaw_rate * h; hs = h * drift_scale
        ox += hs * math.cos(oyaw); oy += hs * math.sin(oyaw)
        P = G.corners(x, y, yaw)
        if P[:, 1].max() > G.LANE_TOP or P[:, 0].max() > G.LANE_END_X: out = True
        if P[:, 1].min() < G.SLOT['y1'] + 0.02 and G.box_hit(P, box_half_true): hit = True
        if trace: path.append((x, y, yaw))
        if stopping is not None and stopping <= 1e-9: break
    n = penalty(x, y, yaw, shrink)
    return dict(pen=n, out=out, hit=hit, abort=stopping is None,
                end=(x, y, math.degrees(yaw)), path=path)

BASE = dict(y=0.03, th=2.0, R=(0.95, 1.08), box_size=0.01, odom_yaw_per_m=1.0, odom_scale=0.01,
            cam=0.03, lane_lat=0.02, lane_head=1.0, lidar=0.015, stop=0.015, steer_tau=0.08)
X2 = dict(BASE, y=0.06, th=4.0, R=(0.90, 1.15), box_size=0.02, odom_yaw_per_m=2.0, odom_scale=0.02, cam=0.06,
          lane_lat=0.04, lane_head=2.0, lidar=0.03, stop=0.03, steer_tau=0.15)

def mc(N, e, **kw):
    rng = np.random.default_rng(1201)
    rs = [run(rng, e, **kw) for _ in range(N)]
    pen = np.array([r['pen'] for r in rs]); bad = np.array([r['out'] or r['hit'] or r['abort'] for r in rs])
    full = (pen == 0) & ~bad
    score = np.where(bad, np.nan, 10 - 3 * pen)
    return dict(p_full=round(float(full.mean()), 3), mean_score=round(float(np.nanmean(score)), 2) if (~bad).any() else None,
                p_out=round(float(np.mean([r['out'] for r in rs])), 3), p_hit=round(float(np.mean([r['hit'] for r in rs])), 3),
                p_abort=round(float(np.mean([r['abort'] for r in rs])), 3))

if __name__ == '__main__':
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    rows = []
    for rp in [0.80, 0.85, 0.90, 1.00]:
        m = mc(300, BASE, cfg=dict(r_plan=rp)); m.update(case='기본 오차', r_plan=rp); print(m); rows.append(m)
    json.dump(rows, open('closed_rplan.json', 'w'), ensure_ascii=False, indent=1)

def table(N=600):
    rows = []
    cases = [('기본 오차', BASE, {}), ('오차 2배', X2, {}), ('실제 선 5 cm 굵기', BASE, dict(shrink=0.015)),
             ('카메라만 (LiDAR 실패)', BASE, dict(use_lidar=False)), ('LiDAR만 (카메라 실패)', BASE, dict(use_cam=False))]
    for loop in [True, False]:
        for name, e, kw in cases:
            m = mc(N, e, cfg=dict(r_plan=0.9, closed_loop=loop), **kw)
            m.update(case=name, loop='폐루프' if loop else '열린 루프'); rows.append(m); print(m)
    json.dump(rows, open('closed_table.json', 'w'), ensure_ascii=False, indent=1)
