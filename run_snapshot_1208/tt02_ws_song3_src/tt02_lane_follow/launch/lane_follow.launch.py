import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("tt02_lane_follow"), "config", "lane_follow.yaml")
    return LaunchDescription([
        Node(package="tt02_lane_follow", executable="lane_points_node", name="lane_points", parameters=[cfg]),
        Node(package="tt02_lane_follow", executable="lane_follow_node", name="lane_follow", parameters=[cfg]),
    ])