"""12-04 v2 수정값 공용 (원본 파일은 안 바꿈). 다른 v2 스크립트가 import 한다.
ITH_V2 : lane_eval_1130/human_1201/out/register_v2.json (run 마다 lo_1 로 맞춘 모자이크로 다시 정합) 의 역변환 (기록 lo_1 -> 도면)
rear_traj_v2 : heading 오프셋을 직선 구간(|곡률|<0.3 1/m)에서만 추정 (LiDAR 0.283 m 앞 미끄럼각 치우침 제거)"""
import json, math, pathlib, numpy as np
P = pathlib.Path(r"D:/도균/2026-2 공부/모빌리티응용설계2/TT-02 SECOND PROJECT")
def _inv(th, tx, ty):
    c, s = math.cos(-th), math.sin(-th); return -th, -(c * tx - s * ty), -(s * tx + c * ty)
REG_V2 = json.load(open(P / "lane_eval_1130/human_1201/out/register_v2.json"))["rigid"]
ITH_V2 = _inv(*REG_V2[:3])
RUN2LO1 = json.load(open(P / "lane_eval_1130/human_1201/out/run_to_lo1_v2.json"))
LIDAR_X = 0.283


def heading_offset_v2(x, y, yaw, kmax=0.3, mv_th=0.005):
    """yaw: 레이저 yaw (unwrap). 반환: 오프셋 [rad]. 직선(|dyaw/ds|<kmax)·움직임 프레임만."""
    from scipy.ndimage import gaussian_filter1d as gf
    hx = np.gradient(x); hy = np.gradient(y); ds = np.hypot(hx, hy); mv = ds > mv_th
    k = np.abs(gf(np.gradient(yaw), 2) / np.maximum(ds, 1e-4))
    m = mv & (k < kmax)
    return float(np.angle(np.mean(np.exp(1j * (np.arctan2(hy, hx) - yaw))[m])))


def rear_traj_v2(t, x, y, yaw, LX=LIDAR_X):
    yaw = np.unwrap(yaw); off = heading_offset_v2(x, y, yaw); h = yaw + off
    return h, x - LX * np.cos(h), y - LX * np.sin(h)
