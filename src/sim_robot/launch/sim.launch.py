"""启动室内仿真：Gazebo（含小车）+ ROS2 桥接 + 静态 TF + 点云适配节点。

用法：
    ros2 launch sim_robot sim.launch.py              # 无界面（后台跑，最快）
    ros2 launch sim_robot sim.launch.py gui:=true    # 打开 Gazebo 窗口
"""
import os
from math import sqrt
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, Shutdown)
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from sim_robot.sensor_mounts import MODEL_NAMES, downward_camera_offset, mounts

PKG = get_package_share_directory('sim_robot')


def gazebo(context):
    """启动 Gazebo。服务端（物理 + 传感器）和界面分成两个进程，用不同的渲染方式：

    - 服务端：ogre2 + 软件渲染（LIBGL_ALWAYS_SOFTWARE=1）。WSL2 的显卡驱动跑 ogre2 会崩溃；
      而 ogre1 虽然能用显卡，但它的 gpu_lidar 测距误差很大（地面点 z 误差标准差约 0.1 m，
      远处偏差 0.33 m），会把 FAST-LIO 的地图弄弯。软件渲染的 ogre2 误差约 0.03 m，
      仿真速度仍是实时（实测实时因子 1.0）。
    - 界面：默认也用 ogre2 + 软件渲染。ogre1 + 显卡在 WSLg 里显示会出错：
      墙一会儿出现一会儿消失（只是显示问题，传感器数据不受影响）。
      想要更流畅可以加 gui_gpu:=true 改回 ogre1 + 显卡。
    """
    world_name = LaunchConfiguration('world').perform(context)
    world = os.path.join(PKG, 'worlds', world_name)
    vehicle = LaunchConfiguration('vehicle').perform(context)
    flying = vehicle == 'drone'
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    software = LaunchConfiguration('software_rendering').perform(context).lower() == 'true'
    render_env = {'LIBGL_ALWAYS_SOFTWARE': '1'} if software else {}
    gui_gpu = LaunchConfiguration('gui_gpu').perform(context).lower() == 'true'
    # Resolve model://sim_robot from the model directory, even when the console
    # is launched from the repository containing a same-named ROS package.
    model_dir = os.path.join(PKG, 'models')
    procs = [ExecuteProcess(cmd=['ign', 'gazebo', '-s', '-r', '--headless-rendering', world],
                            cwd=model_dir,
                            additional_env=render_env, output='screen')]
    if gui and gui_gpu:
        procs.append(ExecuteProcess(cmd=['ign', 'gazebo', '-g', '--render-engine', 'ogre'],
                                    cwd=model_dir, output='screen'))
    elif gui:
        procs.append(ExecuteProcess(cmd=['ign', 'gazebo', '-g', '--render-engine', 'ogre2'],
                                    cwd=model_dir,
                                    additional_env=render_env, output='screen'))
    lifecycle = [
        RegisterEventHandler(OnProcessExit(
            target_action=process,
            on_exit=[Shutdown(reason="Gazebo process exited")],
        ))
        for process in procs
    ]
    velocity_topic = '/office_tracker_drone/cmd_vel' if flying else '/cmd_vel'
    actions = lifecycle + procs + [Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='drive_bridge',
        arguments=[f'{velocity_topic}@geometry_msgs/msg/Twist]ignition.msgs.Twist'], output='screen',
    )]
    for link, (x, y, z) in mounts(vehicle).items():
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher', name=f'tf_base_{link}',
            arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                       '--frame-id', 'base_link', '--child-frame-id', link],
            parameters=[{'use_sim_time': True}],
        ))
    if world_name != 'indoor_office.sdf':
        return actions

    model_name = MODEL_NAMES[vehicle]
    initial_yaw = LaunchConfiguration('initial_yaw').perform(context)
    takeoff_x, takeoff_y = -6.5, -3.5
    scene_models = [(model_name, model_name, takeoff_x, takeoff_y, 0.13 if flying else 0.10, initial_yaw)]
    if flying:
        scene_models.extend([
            ('office_takeoff_pad', 'office_takeoff_pad', takeoff_x, takeoff_y, 0.0, 0.0),
            ('fpv_gate_doorway', 'office_fpv_gate', 0.98, -0.12, 0.0, 0.0),
            ('fpv_gate_east', 'office_fpv_gate', 4.45, -1.24, 0.0, 0.0),
            ('fpv_gate_practice', 'office_fpv_gate', -5.20, 3.20, 0.0, 0.0),
            ('fpv_gate_annex_entry', 'office_fpv_gate', 8.72, 1.43, 0.0, 0.0),
            ('fpv_gate_annex_workshop', 'office_fpv_gate', 12.15, 2.28, 0.0, 0.0),
        ])

    def check_spawn(event, context):
        if not context.is_shutdown and event.returncode != 0:
            return [Shutdown(reason='Could not spawn an Office model')]
        return []

    for name, model, x, y, z, yaw in scene_models:
        spawn = Node(
            package='ros_gz_sim', executable='create', name=f'create_{name}',
            arguments=[
                '-world', 'indoor_office', '-file', os.path.join(model_dir, model, 'model.sdf'),
                '-name', name, '-x', str(x), '-y', str(y), '-z', str(z), '-Y', str(yaw),
            ], output='screen',
        )
        actions.extend([RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=check_spawn)), spawn])
    if flying:
        x, y, z = downward_camera_offset()
        # The down optical axes point body-right, body-rear and body-down.
        q = str(sqrt(0.5))
        actions.append(Node(
            package='tf2_ros', executable='static_transform_publisher', name='tf_camera_down_optical',
            arguments=['--x', str(x), '--y', str(y), '--z', str(z),
                       '--qx', '-' + q, '--qy', q, '--qz', '0', '--qw', '0',
                       '--frame-id', 'base_link', '--child-frame-id', 'camera_down_optical_frame'],
            parameters=[{'use_sim_time': True}],
        ))
        actions.append(Node(
            package='ros_gz_bridge', executable='parameter_bridge', name='down_camera_bridge',
            arguments=[
                '/camera_down/image@sensor_msgs/msg/Image[ignition.msgs.Image',
                '/camera_down/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
                '/camera_down/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
            ], output='screen',
        ))
        flight = Node(package='sim_robot', executable='flight_velocity',
                      parameters=[{
                          'use_sim_time': True,
                          'follow_z': ParameterValue(LaunchConfiguration('follow_z'), value_type=bool),
                          'uast_model': ParameterValue(LaunchConfiguration('uast_model'), value_type=str),
                          'uast_max_speed': ParameterValue(LaunchConfiguration('uast_max_speed'), value_type=float),
                      }], output='screen')
        actions.extend([RegisterEventHandler(OnProcessExit(
            target_action=flight, on_exit=[Shutdown(reason='Office flight controller exited')])), flight])
    return actions


def generate_launch_description():
    sim_time = {'use_sim_time': True}

    # Gazebo 话题 <-> ROS2 话题。"[" 表示 Gazebo→ROS，"]" 表示 ROS→Gazebo
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/imu@sensor_msgs/msg/Imu[ignition.msgs.IMU',
            '/camera/image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/camera/depth_image@sensor_msgs/msg/Image[ignition.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
            '/ground_truth@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            '/wheel_odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            # 模型的 odom -> base_link 改名成 /tf，给 Nav2 使用。
            '/wheel_odom_tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
        ],
        remappings=[('/wheel_odom_tf', '/tf'), ('/clock', '/gazebo/raw_clock')],
        parameters=[sim_time], output='screen')

    tf_imu = Node(package='tf2_ros', executable='static_transform_publisher', name='tf_base_imu',
                  arguments=['--frame-id', 'base_link', '--child-frame-id', 'imu_link'],
                  parameters=[sim_time])
    # Optical axes are x right, y down and z forward.
    tf_camera_optical = Node(
        package='tf2_ros', executable='static_transform_publisher', name='tf_camera_optical',
        arguments=['--qx', '-0.5', '--qy', '0.5', '--qz', '-0.5', '--qw', '0.5',
                   '--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame'],
        parameters=[sim_time])

    adapter = Node(package='sim_robot', executable='cloud_adapter',
                   parameters=[{'relay_sim_clock': True}], output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false', description='是否打开 Gazebo 窗口'),
        DeclareLaunchArgument('software_rendering', default_value='true'),
        DeclareLaunchArgument('gui_gpu', default_value='false',
                              description='窗口是否用显卡渲染（ogre1，流畅但在 WSLg 里墙会闪烁）'),
        DeclareLaunchArgument('world', default_value='indoor_office.sdf', description='worlds/ 下的场景文件'),
        DeclareLaunchArgument('vehicle', default_value='rover', choices=['rover', 'drone']),
        DeclareLaunchArgument('follow_z', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('uast_model', default_value=''),
        DeclareLaunchArgument('uast_max_speed', default_value='2.05'),
        DeclareLaunchArgument('initial_yaw', default_value='0.0'),
        # 让 Gazebo 能通过 model://sim_robot 找到小车模型，model://shelf 等找到 Fuel 下载的仓库模型
        SetEnvironmentVariable('IGN_GAZEBO_RESOURCE_PATH',
                               os.path.join(PKG, 'models') + ':' + os.path.join(PKG, 'models', 'fuel')),
        OpaqueFunction(function=gazebo),
        bridge, tf_imu, tf_camera_optical, adapter,
    ])
