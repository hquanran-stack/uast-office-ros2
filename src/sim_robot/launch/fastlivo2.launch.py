"""Run FAST-LIVO2 against the active Gazebo simulation."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from sim_robot.sensor_mounts import mounts


def start_mapping(context):
    sensors = mounts(LaunchConfiguration('vehicle').perform(context))
    lidar = sensors['lidar_link']
    camera = sensors['camera_link']
    dx, dy, dz = (a - b for a, b in zip(lidar, camera))
    config = os.path.join(get_package_share_directory('sim_robot'), 'config', 'fastlivo2_sim.yaml')
    return [
        Node(
            package='fast_livo',
            executable='fastlivo_mapping',
            name='laserMapping',
            parameters=[config, {
                'extrin_calib.extrinsic_T': list(lidar),
                'extrin_calib.Pcl': [-dy, -dz, dx],
            }],
            output='screen',
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('vehicle', default_value='rover', choices=['drone', 'rover']),
        OpaqueFunction(function=start_mapping),
    ])
