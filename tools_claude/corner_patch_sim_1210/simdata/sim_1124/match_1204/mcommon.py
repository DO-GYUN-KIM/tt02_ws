"""match_1204 공용: v2 위치(도면 좌표 뒷축), 도면 선 점(노랑+흰 점선), 카메라 시야(차 lane_points 와 같은 기하).
원본 공용 파일은 읽기만 한다. 임시 손보정(SHIFT_1203, calib_grid -0.12/+0.02)은 쓰지 않음(v2 와 이중 보정)."""
import sys, math, json, pathlib
import numpy as np
from scipy.spatial import cKDTree

P = pathlib.Path(r"D:/도균/2026-2 공부/모빌리티응용설계2/TT-02 SECOND PROJECT")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(P / "sim_1124/rl_1203/align_1204"))
import fix_v2 as V  # noqa  (ITH_V2, heading_offset_v2)

LX = 0.283; WB = 0.257
MAPM = P / "sim_1124/rl_1203/simdata/out/map_masks.npz"
TRACK_B = P / "sim_1124/rl_1203/simdata/out/track_B.npz"


def tf(Pt, th, tx, ty):
    c, s = math.cos(th), math.sin(th)
    return np.c_[c * Pt[:, 0] - s * Pt[:, 1] + tx, s * Pt[:, 0] + c * Pt[:, 1] + ty]


def pose_v2(bag):
    """corner_hva fuse(lo_1) -> 도면(ITH_V2), heading 직선 구간 오프셋 -> 뒷축. 반환 dict(t, x, y, h, inl, v)"""
    import os
    fr = HERE / "out" / f"realign_{bag}_fuse.npy"
    f = fr if (os.environ.get("POSE_REALIGN") and fr.exists()) else P / f"corner_hva_1203/{bag}_fuse.npy"   # 19절: 벽 지도 재정합 위치 (선택)
    if not f.exists() and f != fr: f = HERE / "loc" / f"{bag}_fuse.npy"                 # 저녁 bag 은 loc_run.py 사본 계산
    if not f.exists(): f = P / f"corner_classic_1203/lat_1204/{bag}_fuse.npy"  # 184353·184500: 코너 분석 스레드 위치 (읽기만)
    F = np.load(f)
    D = tf(F[:, 1:3], *V.ITH_V2)
    yaw = np.unwrap(F[:, 3] + V.ITH_V2[0])
    hd = yaw + V.heading_offset_v2(D[:, 0], D[:, 1], yaw)
    rx, ry = D[:, 0] - LX * np.cos(hd), D[:, 1] - LX * np.sin(hd)
    v = np.r_[0, np.hypot(np.diff(rx), np.diff(ry)) / np.maximum(np.diff(F[:, 0]), 1e-3)]
    return dict(t=F[:, 0], x=rx, y=ry, h=hd, inl=F[:, 4], v=v)


def map_points(step=0.01):
    """도면 선 점 (world.Track 과 같은 좌표식). 반환 (yel N x 2, wht M x 2), step 격자로 줄임"""
    m = np.load(MAPM); R = float(m["res"])
    out = []
    for k in ("yel", "wht"):
        M = m[k]; H = M.shape[0]; iy, ix = np.nonzero(M)
        Pp = np.c_[(ix + 0.5) * R, (H - iy - 0.5) * R]
        key = np.unique(np.floor(Pp / step).astype(int), axis=0)
        out.append((key + 0.5) * step)
    return out


class Track:
    def __init__(self):
        T = np.load(TRACK_B)
        self.xy, self.th, self.k, self.s = T["xy"], T["th"], T["k"], T["s"]
        self.dL = np.where(np.isfinite(T["dL"]), T["dL"], 0.26); self.dR = np.where(np.isfinite(T["dR"]), T["dR"], 0.26)
        self.n = np.c_[-np.sin(self.th), np.cos(self.th)]
        self.tree = cKDTree(self.xy)

    def nearest(self, x, y):
        d, i = self.tree.query(np.c_[np.atleast_1d(x), np.atleast_1d(y)])
        e = ((np.c_[np.atleast_1d(x), np.atleast_1d(y)] - self.xy[i]) * self.n[i]).sum(1)
        return i, e, d


class CamGeom:
    """lane_points_node.ground 의 역 (차 기준 바닥 점 -> 원본(왜곡 보정 후) 픽셀). 12-03 값 h 0.218, pitch 20.7, x_cam 0.30"""
    def __init__(self, K, h=0.218, pitch_deg=20.7, x_cam=0.30, roi_row=180, x_max=1.30, y_max=0.60, w=640, hgt=480):
        self.K = np.asarray(K, float); self.h = h; self.p = math.radians(pitch_deg); self.x_cam = x_cam
        self.roi = roi_row; self.x_max = x_max; self.y_max = y_max; self.w = w; self.hgt = hgt

    def project(self, X, Y):
        Xc = np.asarray(X) - self.x_cam; Yc = np.asarray(Y)
        p = self.p; fwd = Xc; down = self.h
        z = fwd * math.cos(p) + down * math.sin(p)
        yo = (-fwd * math.sin(p) + down * math.cos(p))
        ok = z > 0.05
        zz = np.where(ok, z, 1.0)
        u = self.K[0, 2] + self.K[0, 0] * (-Yc) / zz; v = self.K[1, 2] + self.K[1, 1] * yo / zz
        return u, v, ok

    def visible(self, X, Y):
        u, v, ok = self.project(X, Y)
        # 원본(왜곡 전) ROI 180행은 왜곡 보정 후 거의 같은 행 [가정: 바닥 영역 왜곡 작음]
        return ok & (u >= 0) & (u < self.w) & (v >= self.roi) & (v < self.hgt) & ((np.asarray(X) - self.x_cam) <= self.x_max) & (np.abs(Y) <= self.y_max)


def to_car(Pw, x, y, h):
    Q = Pw - [x, y]; c, s = math.cos(h), math.sin(h)
    return np.c_[Q[:, 0] * c + Q[:, 1] * s, -Q[:, 0] * s + Q[:, 1] * c]


def capture_offset(d):
    """/lane/points header stamp -> 촬영 시각 보정. usb_cam stamp 가 launch 마다 어긋남:
    촬영 = 영상 수신 - 52.6 ms [latency_1203 기준]. 영상 수신 - stamp 의 중앙값으로 bag 별 상수."""
    it = d["img_t"]
    return float(np.median(it[:, 0] - it[:, 1]) - 0.0526)
