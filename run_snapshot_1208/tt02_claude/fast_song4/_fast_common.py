"""12-08 song4 속도 빠른 판 (fast_song3 에서 복사): 원래 launch 파일을 그대로 불러오고, 노드를 만들 때 fast.yaml 값을 parameters 맨 뒤에 붙임.
원래 파일은 고치지 않음. 맨 뒤 값이 이기므로 yaml·launch 인자보다 이 값이 우선."""
import importlib.util
import os

import yaml
from ament_index_python.packages import get_package_share_directory

HERE = os.path.dirname(os.path.realpath(__file__))
OVER_FILE = os.path.join(HERE, "fast.yaml")


def wrap(pkg, launch_name):
    with open(OVER_FILE) as f:
        over = yaml.safe_load(f) or {}
    path = os.path.join(get_package_share_directory(pkg), "launch", launch_name)
    spec = importlib.util.spec_from_file_location("t2fast_" + launch_name.replace(".", "_"), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real = mod.Node

    def Node(*args, **kw):
        o = over.get(kw.get("name"))
        if o:
            kw["parameters"] = list(kw.get("parameters") or []) + [dict(o)]
            print(f"[속도 fast] {kw.get('name')}: {o}", flush=True)
        return real(*args, **kw)

    mod.Node = Node
    print(f"[속도 fast] 원래 launch: {path}", flush=True)
    return mod.generate_launch_description()
