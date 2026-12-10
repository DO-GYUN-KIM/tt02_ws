from setuptools import setup
pkg = "tt02_mission_test"
setup(
    name=pkg, version="0.0.1", packages=[pkg],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + pkg]),
                ("share/" + pkg, ["package.xml"]),
                ("share/" + pkg + "/config", ["config/avoid.yaml", "config/park.yaml", "config/replay_1124.yaml", "config/lidar_odom.yaml", "config/replay_now.yaml", "config/mission.yaml", "config/stop_line.yaml"]),
                ("share/" + pkg + "/launch", ["launch/mission_test.launch.py", "launch/race.launch.py"])],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        "avoid_node = tt02_mission_test.avoid_node:main",
        "park_run_node = tt02_mission_test.park_run_node:main",
        "lidar_odom_node = tt02_mission_test.lidar_odom_node:main",
        "box_det_node = tt02_mission_test.box_det_node:main",
        "fork_node = tt02_mission_test.fork_node:main",
        "stop_line_node = tt02_mission_test.stop_line_node:main",
        "pitch_check = tt02_mission_test.pitch_check:main",
        "cone_node = tt02_mission_test.cone_node:main",
        "mission_sm_node = tt02_mission_test.mission_sm_node:main",
        "light_node = tt02_mission_test.light_node:main",
        "ready_go = tt02_mission_test.ready_go:main"]},
)
