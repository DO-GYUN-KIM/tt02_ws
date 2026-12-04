from setuptools import setup
pkg = "tt02_lane_follow"
setup(
    name=pkg, version="0.0.1", packages=[pkg],
    data_files=[("share/ament_index/resource_index/packages", ["resource/" + pkg]),
                ("share/" + pkg, ["package.xml"]),
                ("share/" + pkg + "/config", ["config/lane_follow.yaml", "config/lane_test.yaml"]),
                ("share/" + pkg + "/launch", ["launch/lane_follow.launch.py", "launch/lane_test.launch.py", "launch/lane_test_record.launch.py"])],
    install_requires=["setuptools"], zip_safe=True,
    entry_points={"console_scripts": [
        "lane_follow_node = tt02_lane_follow.lane_follow_node:main",
        "lane_points_node = tt02_lane_follow.lane_points_node:main",
        "lane_to_drive_node = tt02_lane_follow.lane_to_drive_node:main",
        "entry_line_node = tt02_lane_follow.entry_line_node:main"]},
)