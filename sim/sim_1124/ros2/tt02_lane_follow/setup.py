from setuptools import setup
pkg = "tt02_lane_follow"
setup(
    name=pkg, version="0.0.1", packages=[pkg],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + pkg]),
                ("share/" + pkg, ["package.xml"]),
                ("share/" + pkg + "/config", ["config/lane_follow.yaml"]),
                ("share/" + pkg + "/launch", ["launch/lane_follow.launch.py"])],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        "lane_follow_node = tt02_lane_follow.lane_follow_node:main",
        "lane_points_node = tt02_lane_follow.lane_points_node:main"]},
)