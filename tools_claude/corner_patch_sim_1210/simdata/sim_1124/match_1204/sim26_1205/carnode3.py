"""[26절 사본] 12-04 song3 코드로 부르기 (carnode.py 와 같은 방식).
'현재 차 방식'(Jetson song2 스냅샷) lane_follow 노드를 ROS 껍데기만 바꿔 그대로 부른다.
노드 파일(song2/src/...)은 한 줄도 고치지 않는다. rclpy·메시지는 stubs/ 의 가짜.

    nd = make_lane_follow(params, vehicle)        # params: lane_follow ros__parameters dict, vehicle: dict(vehicle.yaml 'vehicle' 묶음)
    d, v, dbg = step(nd, pts_xy, t_now, v_meas)   # 한 장면 (on_points 그대로). 반환 = 발행된 steer_rad, speed_mps, debug
"""
import sys, pathlib, math
import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent.parent   # match_1204 (stubs)
SONG2 = pathlib.Path(__file__).resolve().parent / "song3" / "song3_src"   # 12-04 song3 코드 (zip 사본, 안 고침)
for p in (HERE / "stubs", SONG2 / "tt02_lane_follow", SONG2 / "tt02_common"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "stubs26"))
import rclpy.node as RN                      # noqa: E402  (가짜)
if not hasattr(RN.Node, "add_on_set_parameters_callback"):
    RN.Node.add_on_set_parameters_callback = lambda self, cb: None   # 26절: song3 실행 중 파라미터 콜백 (sim 에서는 안 씀)
from sensor_msgs.msg import PointCloud2      # noqa: E402  (가짜)

G = pathlib.Path(__file__).resolve().parents[3] / "tt02_bags_1204/젯슨녹화파일"
VEH_SONG2 = yaml.safe_load(open(SONG2 / "tt02_bringup/config/vehicle.yaml", encoding="utf-8"))["/**"]["ros__parameters"]["vehicle"]
LT_SONG2 = yaml.safe_load(open(SONG2 / "tt02_lane_follow/config/lane_test.yaml", encoding="utf-8"))


def vehicle_1203():
    """12-03 bag 당시: lane_follow 최대 조향 = atan(0.257/0.72) 좌우 같음 [기록: bag steer_rad 끝값 ±0.3428 확인].
    lane_follow 는 표의 양 끝만 쓰므로 표는 끝값·0 만 둔다 (µs 는 lane_follow 가 안 씀)."""
    v = dict(VEH_SONG2); a = math.atan(0.257 / 0.72)
    v["steer_angle_rad"] = [-a, 0.0, a]; v["steer_us"] = [1335.0, 1602.0, 1860.0]
    return v


def bag_params(bag):
    """bag 옆 *_lane_test.yaml (그 시각 Jetson 설정 사본) + launch 인자. 반환 (lane_follow params, vehicle, 메모)"""
    for d in ("tt02_bags_1204_song3", "tt02_bags_1204"):
        f = G / d / f"{bag}_lane_test.yaml"
        if f.exists():
            break
    else:
        raise FileNotFoundError(bag)
    y = yaml.safe_load(open(f, encoding="utf-8"))
    lf = dict(y["lane_follow"]["ros__parameters"])
    note = []
    if "lat_offset" not in lf:
        lf["lat_offset"] = 0.0; note.append("lat_offset 없음 -> 0 (당시 코드에 옆 이동 없음 [추정])")
    lf["enable"] = True
    fv = f.parent / f"{bag}_vehicle.yaml"
    veh = yaml.safe_load(open(fv, encoding="utf-8"))["/**"]["ros__parameters"]["vehicle"] if fv.exists() else dict(VEH_SONG2)
    return lf, veh, note


def song2_params():
    lf = dict(LT_SONG2["lane_follow"]["ros__parameters"]); lf["enable"] = True
    return lf, dict(VEH_SONG2)


def make_lane_follow(params, vehicle):
    RN.PARAMS.clear()
    RN.PARAMS.update(params)
    for k, v in vehicle.items():
        RN.PARAMS["vehicle." + k] = v
    RN.CLOCK[0] = 0.0
    from tt02_lane_follow.lane_follow_node import LaneFollowNode
    nd = LaneFollowNode()
    return nd


def step(nd, pts, t_now, v_meas):
    RN.CLOCK[0] = float(t_now)
    nd.v_meas = float(v_meas); nd.t_enc = float(t_now)          # 기록 v_enc 를 그대로 (엔코더 노드 대신)
    n0 = {k: len(v) for k, v in nd.out.items()}
    nd.on_points(PointCloud2(np.asarray(pts, float).reshape(-1, 2), stamp=t_now - 0.1))
    new = {k: v[n0.get(k, 0):] for k, v in nd.out.items()}
    d = new["/lane_follow/steer_rad"][-1][1].data
    v = new["/lane_follow/speed_mps"][-1][1].data
    dbg = np.array(new["/lane_follow/debug"][-1][1].data, float)
    for k in nd.out:                                            # 메모리: 쌓인 발행 비움
        nd.out[k] = []
    return d, v, dbg
