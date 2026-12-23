"""Run the office demo or just its ROS processing nodes."""

from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
    OpaqueFunction, RegisterEventHandler, Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_demo(context):
    tools = Path(LaunchConfiguration('tools_dir').perform(context))
    simulate = LaunchConfiguration('simulate').perform(context) == 'true'
    range_gui = LaunchConfiguration('range_gui').perform(context) == 'true'
    vehicle = LaunchConfiguration('vehicle').perform(context)
    if vehicle == 'auto':
        vehicle = 'drone' if simulate else 'rover'
    target_kind = LaunchConfiguration('target').perform(context)
    if target_kind == 'auto':
        target_kind = 'drone' if simulate else 'box'
    launch_dir = Path(get_package_share_directory('sim_robot')) / 'launch'
    follow_z = vehicle == 'drone' and target_kind == 'drone'
    mode = LaunchConfiguration('local_planner').perform(context)
    use_uast = mode == 'uast' or (mode == 'auto' and simulate and follow_z)
    nav = LaunchConfiguration('nav2').perform(context)
    nav2 = nav == 'true' or (nav == 'auto' and use_uast)
    uast_model = ''
    if use_uast:
        if not (simulate and follow_z):
            raise ValueError('UAST requires the Office simulation with two drones')
        model = tools / 'office-uast.onnx'
        if not model.is_file():
            raise ValueError(f'UAST tracking model missing: {model}')
        uast_model = str(model)
    args = ['--target', target_kind, '--vehicle', vehicle]
    if simulate:
        args.append('--reliable-rgbd')
    if not range_gui:
        args.append('--headless')
    if use_uast:
        args.append('--uast-mask')
    detector = ExecuteProcess(cmd=[sys.executable, str(tools / 'office_target_range.py'), *args],
                              output='screen')
    actions = [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / 'fastlivo2.launch.py')),
            launch_arguments={'vehicle': vehicle}.items(),
        ),
        RegisterEventHandler(OnProcessExit(target_action=detector,
                                          on_exit=[Shutdown(reason='Office RGB-D process exited')])),
        detector,
    ]
    mission = nav2 and follow_z and LaunchConfiguration('mission').perform(context) == 'true'
    if simulate and mission:
        actions.append(ExecuteProcess(
            cmd=[sys.executable, str(tools / 'office_target_range.py'),
                 '--target', 'drone', '--vehicle', 'drone', '--headless', '--downward', '--reliable-rgbd'],
            output='screen',
        ))
    if nav2 or use_uast:
        if not simulate:
            raise ValueError('Use nav2:=true with ./run.sh office')
        follow_distance = LaunchConfiguration('follow_distance').perform(context)
        if follow_distance == 'auto':
            follow_distance = '1.40' if use_uast else '1.25' if follow_z else '1.0'
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / 'office_nav2.launch.py')),
            launch_arguments={
                'follow_distance': follow_distance,
                'use_uast': 'true' if use_uast else 'false',
                'nav2_servers': 'true' if nav2 else 'false',
                'target_timeout': LaunchConfiguration('target_timeout'),
                'search_on_loss': 'true' if target_kind == 'drone' else 'false',
                'vehicle': vehicle,
                'mission': 'true' if mission else 'false',
                'search_bearing_deg': LaunchConfiguration('search_bearing_deg'),
                'land_after_m': LaunchConfiguration('land_after_m'),
            }.items(),
        ))
    if LaunchConfiguration('rviz').perform(context) == 'true':
        rviz_view = LaunchConfiguration('rviz_view').perform(context)
        if rviz_view in ('auto', 'fusion'):
            actions.append(Node(package='rviz2', executable='rviz2', name='office_fusion_view',
                                arguments=['-d', str(tools / 'fastlivo2-fusion.rviz')],
                                parameters=[{'use_sim_time': True}], output='screen'))
        if rviz_view == 'nav2' or (rviz_view == 'auto' and nav2):
            actions.append(Node(package='rviz2', executable='rviz2', name='office_navigation_view',
                                arguments=['-d', str(tools / 'office-nav2.rviz')],
                                parameters=[{'use_sim_time': True}], output='screen'))
    if not simulate:
        return actions

    target_route = LaunchConfiguration('target_route').perform(context)
    if target_route == 'auto':
        target_route = ('extended' if follow_z else 'office') if (nav2 or use_uast) else 'simple'
    if target_route == 'extended' and not follow_z:
        raise ValueError('target_route:=extended requires both vehicles to be drones')
    pace = LaunchConfiguration('target_speed_scale').perform(context)
    if pace == 'auto':
        pace = '1.15' if use_uast and target_route == 'extended' else '1.0'
    if not .5 <= float(pace) <= 1.5:
        raise ValueError('target_speed_scale must be between 0.5 and 1.5')

    def start_mover(event, context):
        if context.is_shutdown:
            return []
        if event.returncode != 0:
            return [Shutdown(reason='Could not spawn the Office target')]
        bridge_topics = ['/office_demo/target_truth@geometry_msgs/msg/PoseStamped[ignition.msgs.Pose']
        if mission:
            bridge_topics.append('/office_demo/target_motion@std_msgs/msg/Bool]ignition.msgs.Boolean')
            bridge_topics.append('/office_demo/target_landing_started@std_msgs/msg/Bool[ignition.msgs.Boolean')
        return [
            ExecuteProcess(cmd=[str(tools.parent / 'deps/bin/move_office_target'), target_route,
                                target_kind, 'variable' if follow_z else 'level',
                                'mission' if mission else 'continuous', pace],
                           output='screen'),
            Node(package='ros_gz_bridge', executable='parameter_bridge',
                 arguments=bridge_topics,
                 output='screen'),
        ]

    target_model, target_height = ('office-target-drone.sdf', '0.96') if target_kind == 'drone' else (
        'office-moving-target.sdf', '0.28',
    )
    spawn_target = Node(
        package='ros_gz_sim', executable='create',
        arguments=[
            '-world', 'indoor_office', '-file', str(tools / target_model),
            '-name', 'office_moving_target', '-x', '-3.27', '-y', '-3.16', '-z', target_height,
        ],
        output='screen',
    )
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(launch_dir / 'sim.launch.py')),
            launch_arguments={
                'world': 'indoor_office.sdf',
                'vehicle': vehicle,
                'follow_z': 'true' if follow_z and (nav2 or use_uast) else 'false',
                'initial_yaw': '1.658062789' if mission else '0.0',
                'gui': LaunchConfiguration('gui'),
                'software_rendering': LaunchConfiguration('software_rendering'),
                'uast_model': uast_model,
                'uast_max_speed': LaunchConfiguration('uast_max_speed'),
            }.items(),
        ),
        RegisterEventHandler(OnProcessExit(target_action=spawn_target, on_exit=start_mover)),
        spawn_target,
        *actions,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('tools_dir'),
        DeclareLaunchArgument('simulate', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('nav2', default_value='auto', choices=['auto', 'true', 'false']),
        DeclareLaunchArgument('local_planner', default_value='auto', choices=['auto', 'uast', 'nav2']),
        DeclareLaunchArgument('mission', default_value='true', choices=['true', 'false'],
                              description='Search for the target and return after observing its landing'),
        DeclareLaunchArgument('search_bearing_deg', default_value='-80.0',
                              description='Approximate target bearing relative to the takeoff heading'),
        DeclareLaunchArgument('disappear_after_m', default_value='45.0',
                              description='Legacy name for the landing distance'),
        DeclareLaunchArgument('land_after_m', default_value=LaunchConfiguration('disappear_after_m'),
                              description='Horizontal tracking distance before the target starts descending'),
        DeclareLaunchArgument('follow_distance', default_value='auto',
                              description='Target center stand-off in metres. UAST defaults to 1.40.'),
        DeclareLaunchArgument('target_timeout', default_value='0.8', description='Maximum age of a detection'),
        DeclareLaunchArgument('uast_max_speed', default_value='2.05',
                              description='UAST horizontal speed ceiling in m/s, before clearance checks'),
        DeclareLaunchArgument('target_speed_scale', default_value='auto',
                              description='Target course playback speed multiplier between 0.5 and 1.5'),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz_view', default_value='auto', choices=['auto', 'nav2', 'fusion'],
                              description='Open both views when Nav2 is enabled, or select one view'),
        DeclareLaunchArgument('gui', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('range_gui', default_value=LaunchConfiguration('gui'),
                              choices=['true', 'false'], description='Show the RGB-D range window'),
        DeclareLaunchArgument('vehicle', default_value='auto', choices=['auto', 'drone', 'rover'],
                              description='Vehicle and sensor mounts used for the Office demo'),
        DeclareLaunchArgument('target', default_value='auto', choices=['auto', 'drone', 'box'],
                              description='Automatically use the drone target for local simulation'),
        DeclareLaunchArgument('target_route', default_value='auto', choices=['auto', 'office', 'extended', 'simple'],
                              description='Target motion. Auto uses the extended route for Nav2 drone tracking.'),
        DeclareLaunchArgument('software_rendering', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=launch_demo),
    ])
