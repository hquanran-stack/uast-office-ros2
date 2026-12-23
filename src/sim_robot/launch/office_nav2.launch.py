"""Nav2 servers and RGB-D following for the simulated office."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_navigation(context):
    config = Path(get_package_share_directory('sim_robot')) / 'config'
    defaults = Path(get_package_share_directory('nav2_bringup')) / 'params' / 'nav2_params.yaml'
    params = [str(defaults), str(config / 'office_nav2.yaml')]
    drone = LaunchConfiguration('vehicle').perform(context) == 'drone'
    if drone:
        params.append(str(config / 'office_nav2_drone.yaml'))
    follow_distance = LaunchConfiguration('follow_distance').perform(context)
    if follow_distance == 'auto':
        follow_distance = '1.25' if drone and LaunchConfiguration('search_on_loss').perform(context) == 'true' else '1.0'
    velocity = [('cmd_vel', '/office_demo/nav_cmd_vel')]

    servers = [
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=params, remappings=velocity),
        Node(package='nav2_planner', executable='planner_server', output='screen',
             parameters=params),
        Node(package='nav2_behaviors', executable='behavior_server', output='screen',
             parameters=params, remappings=velocity),
        Node(package='nav2_bt_navigator', executable='bt_navigator', output='screen',
             remappings=[('goal_update', '/office_demo/follow_goal')],
             parameters=[*params, {'default_nav_to_pose_bt_xml': str(config / 'office_follow.xml')}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_navigation', output='screen', parameters=[{
                 'use_sim_time': True,
                 'autostart': True,
                 'node_names': ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator'],
             }]),
    ] if LaunchConfiguration('nav2_servers').perform(context) == 'true' else []
    return [*servers,
        Node(package='sim_robot', executable='target_follower', output='screen', parameters=[{
            'use_sim_time': True,
            'follow_distance': float(follow_distance),
            'target_timeout': ParameterValue(LaunchConfiguration('target_timeout'), value_type=float),
            'search_on_loss': ParameterValue(LaunchConfiguration('search_on_loss'), value_type=bool),
            'use_uast': ParameterValue(LaunchConfiguration('use_uast'), value_type=bool),
            'mission': ParameterValue(LaunchConfiguration('mission'), value_type=bool),
            'search_bearing_deg': ParameterValue(LaunchConfiguration('search_bearing_deg'), value_type=float),
            'land_after_m': ParameterValue(LaunchConfiguration('land_after_m'), value_type=float),
        }]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('follow_distance', default_value='auto'),
        DeclareLaunchArgument('target_timeout', default_value='0.8'),
        DeclareLaunchArgument('search_on_loss', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('nav2_servers', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('use_uast', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('mission', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('search_bearing_deg', default_value='-80.0'),
        DeclareLaunchArgument('land_after_m', default_value='30.0'),
        DeclareLaunchArgument('vehicle', default_value='rover', choices=['drone', 'rover']),
        OpaqueFunction(function=start_navigation),
    ])
