"""패치 전/후 재생 결과 -> Foxglove 덧붙임 mcap (원본 bag 과 같은 시각). usage: make_fox.py tag out.mcap [park_on_rel] [bag_start]"""
import sys, math, pickle
import numpy as np, pandas as pd
from mcap_ros2.writer import Writer

tag, outp = sys.argv[1:3]
park_rel = float(sys.argv[3]); st = float(sys.argv[4])
SEP = "\n" + "=" * 80 + "\n"
HDR = "builtin_interfaces/Time stamp\nstring frame_id"
TIME = "int32 sec\nuint32 nanosec"
DUR = "int32 sec\nuint32 nanosec"
MARKER = ("int32 ARROW=0\nint32 LINE_STRIP=4\nint32 POINTS=8\nint32 TEXT_VIEW_FACING=9\nint32 ADD=0\n"
          "std_msgs/Header header\nstring ns\nint32 id\nint32 type\nint32 action\ngeometry_msgs/Pose pose\n"
          "geometry_msgs/Vector3 scale\nstd_msgs/ColorRGBA color\nbuiltin_interfaces/Duration lifetime\nbool frame_locked\n"
          "geometry_msgs/Point[] points\nstd_msgs/ColorRGBA[] colors\nstring texture_resource\nsensor_msgs/CompressedImage texture\n"
          "string uv_coords_placeholder_unused\nstring text\nstring mesh_resource\nsensor_msgs/MeshFile mesh_file\nbool mesh_use_embedded_materials")
# Jazzy Marker: uv_coordinates is UVCoordinate[]; write exact Jazzy definition instead
MARKER = ("int32 ARROW=0\nint32 CUBE=1\nint32 SPHERE=2\nint32 CYLINDER=3\nint32 LINE_STRIP=4\nint32 LINE_LIST=5\nint32 CUBE_LIST=6\n"
          "int32 SPHERE_LIST=7\nint32 POINTS=8\nint32 TEXT_VIEW_FACING=9\nint32 MESH_RESOURCE=10\nint32 TRIANGLE_LIST=11\n"
          "int32 ARROW_STRIP=12\nint32 ADD=0\nint32 MODIFY=0\nint32 DELETE=2\nint32 DELETEALL=3\n"
          "std_msgs/Header header\nstring ns\nint32 id\nint32 type\nint32 action\ngeometry_msgs/Pose pose\n"
          "geometry_msgs/Vector3 scale\nstd_msgs/ColorRGBA color\nbuiltin_interfaces/Duration lifetime\nbool frame_locked\n"
          "geometry_msgs/Point[] points\nstd_msgs/ColorRGBA[] colors\nstring texture_resource\nsensor_msgs/CompressedImage texture\n"
          "UVCoordinate[] uv_coordinates\nstring text\nstring mesh_resource\nMeshFile mesh_file\nbool mesh_use_embedded_materials")
DEPS = [("std_msgs/Header", HDR), ("builtin_interfaces/Time", TIME), ("geometry_msgs/Pose", "Point position\nQuaternion orientation"),
        ("geometry_msgs/Point", "float64 x\nfloat64 y\nfloat64 z"), ("geometry_msgs/Quaternion", "float64 x 0\nfloat64 y 0\nfloat64 z 0\nfloat64 w 1"),
        ("geometry_msgs/Vector3", "float64 x\nfloat64 y\nfloat64 z"), ("std_msgs/ColorRGBA", "float32 r\nfloat32 g\nfloat32 b\nfloat32 a"),
        ("builtin_interfaces/Duration", DUR), ("sensor_msgs/CompressedImage", "std_msgs/Header header\nstring format\nuint8[] data"),
        ("visualization_msgs/UVCoordinate", "float32 u\nfloat32 v"), ("visualization_msgs/MeshFile", "string filename\nuint8[] data")]
MARKER_DEF = MARKER + "".join(SEP + f"MSG: {n}\n{d}" for n, d in DEPS)

w = Writer(open(outp, "wb"))
s_f32 = w.register_msgdef("std_msgs/msg/Float32", "float32 data")
s_str = w.register_msgdef("std_msgs/msg/String", "string data")
s_mk = w.register_msgdef("visualization_msgs/msg/Marker", MARKER_DEF)

pre = pd.read_csv(f"/tmp/ev/out/{tag}_pre.csv"); post = pd.read_csv(f"/tmp/ev/out/{tag}_post.csv")
P0 = pickle.load(open(f"/tmp/ev/out/{tag}_pre_pts.pkl", "rb")); P1 = pickle.load(open(f"/tmp/ev/out/{tag}_post_pts.pkl", "rb"))
L = 0.257


def hdr(t):
    return {"stamp": {"sec": int(t), "nanosec": int((t % 1) * 1e9)}, "frame_id": "base_link"}


def col(r, g, b, a=1.0):
    return {"r": r, "g": g, "b": b, "a": a}


def marker(t, ns, typ, pts, c, scale, text=""):
    return {"header": hdr(t), "ns": ns, "id": 0, "type": typ, "action": 0,
            "pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
            "scale": {"x": scale, "y": scale, "z": scale}, "color": c, "lifetime": {"sec": 0, "nanosec": 300000000},
            "frame_locked": False, "points": [{"x": float(x), "y": float(y), "z": 0.0} for x, y in pts], "colors": [],
            "texture_resource": "", "texture": {"header": hdr(t), "format": "", "data": b""}, "uv_coordinates": [],
            "text": text, "mesh_resource": "", "mesh_file": {"filename": "", "data": b""}, "mesh_use_embedded_materials": False}


def arc(deg, n=25, s_max=1.2):
    k = math.tan(math.radians(deg)) / L
    s = np.linspace(0, s_max, n)
    if abs(k) < 1e-4:
        return np.c_[s, 0 * s]
    return np.c_[np.sin(k * s) / k, (1 - np.cos(k * s)) / k]


def word(d):
    return "직진" if abs(d) < 2 else (f"왼쪽 {d:+.1f}°" if d > 0 else f"오른쪽 {d:+.1f}°")


has_car = "rec" in pre and pre.rec.notna().any()
for i in range(len(pre)):
    t = P0[i][0]; ns = int(t * 1e9); rel = t - st
    a, b = float(pre.steer[i]), float(post.steer[i])
    w.write_message("/patch/steer_pre_deg", s_f32, {"data": a}, log_time=ns, publish_time=ns)
    w.write_message("/patch/steer_post_deg", s_f32, {"data": b}, log_time=ns, publish_time=ns)
    lines = [f"시각 {rel:5.2f} s", f"패치 전: {word(a)}", f"패치 후: {word(b)}"]
    if has_car and not math.isnan(pre.rec[i]):
        c = float(pre.rec[i]); lines.append(f"차 실제: {word(c)}")
        w.write_message("/patch/steer_car_deg", s_f32, {"data": c}, log_time=ns, publish_time=ns)
        w.write_message("/patch/path_car", s_mk, marker(t, "car", 4, arc(c), col(1, 1, 1), 0.02), log_time=ns, publish_time=ns)
    if abs(a - b) > 10:
        lines.append("!! 전/후 조향 10° 넘게 다름")
    if rel >= park_rel:
        lines.append("!! 차는 이때 주차 모드(왼쪽 선 기준) → 재생 입력과 다름")
    w.write_message("/patch/status", s_str, {"data": "\n".join(lines)}, log_time=ns, publish_time=ns)
    w.write_message("/patch/path_pre", s_mk, marker(t, "pre", 4, arc(a), col(1, 0.2, 0.2), 0.03), log_time=ns, publish_time=ns)
    w.write_message("/patch/path_post", s_mk, marker(t, "post", 4, arc(b), col(0.2, 1, 0.2), 0.03), log_time=ns, publish_time=ns)
    w.write_message("/patch/pts_pre", s_mk, marker(t, "pts_pre", 8, P0[i][1], col(1, 0.6, 0.1), 0.02), log_time=ns, publish_time=ns)
    w.write_message("/patch/pts_post", s_mk, marker(t, "pts_post", 8, P1[i][1], col(0.2, 0.8, 1), 0.02), log_time=ns, publish_time=ns)
    w.write_message("/patch/status_3d", s_mk, marker(t, "txt", 9, [], col(1, 1, 0.3), 0.08, "\n".join(lines)) | {"pose": {"position": {"x": 0.3, "y": 0.6, "z": 0.3}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}}, log_time=ns, publish_time=ns)
w.finish()
print(outp)
