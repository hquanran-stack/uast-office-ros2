# UAST Office 双无人机仿真

## 双机跟踪与返航

[![UAST 双机跟踪、过门与融合建图预览](docs/demos/uast.webp)](docs/demos/uast.mp4)

[查看或下载 MP4 · 1 分 05 秒](docs/demos/uast.mp4)

观察左上角检测框和距离，结合右上角 Gazebo 俯视图，可以看到追踪机如何调整航向、跟随目标穿过方门。左下角显示 Nav2 代价地图，右下角显示 FAST-LIVO2 累积点云。第 50 秒切到返航后段，画面中可见 H 起飞点。

这段录屏来自 2026 年 12 月 10 日的仿真，保留了当次界面显示的任务状态。不同轮次的落地确认及安全间距结果见 [验证记录](VALIDATION.md)。

> **恢复模型**　此仓库保存源码、配置、演示视频和模型校验清单。运行对应功能前，请从本地备份恢复 `tools/office-drone-yolo.onnx`、`tools/office-uast.onnx`，在仓库根目录运行 `sha256sum -c MODELS.sha256` 核对版本。检测器权重需单独准备。预训练策略的导出方法见下文。仿真记录只描述当时的配置，日志未提交。

仿真模型与部分启动代码基于 [slam-autonav-console](https://github.com/Leonhart999/slam-autonav-console)。第三方组件保留各目录的原许可和作者信息。

如需重新导出 UAST 策略，先在仓库根目录准备上游版本。仅使用已有 ONNX 文件时可以跳过。

```bash
git clone https://github.com/qinliangql/UAST.git vendor/UAST
git -C vendor/UAST checkout --detach 1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf
```

默认长任务曾出现落地未确认，且最小双机中心距未通过 0.30 m 的间距验收。详见 [验证记录](VALIDATION.md)。


Ubuntu 22.04、ROS 2 Humble、Gazebo Fortress。包含带浅色橡木地板的扩建东翼、Office 场景、五处方门、蓝白 H 起飞点、双无人机模型、前视和下视 RGB-D、雷达、IMU 和 FAST-LIVO2 融合点云。

## 本机启动

```bash
# 在仓库根目录执行
./run.sh office gui:=true rviz:=true
```

去掉 `gui:=true rviz:=true` 即可无窗口运行。默认选择 UAST、目标长航线和自主返航。UAST 输出追踪和搜索速度。NavFn 提供受阻时的绕行参考，目标开始降落后追踪机原地悬停，Nav2 在观察结束后绕开已观测的落地点返航。RViz 可同时查看实时成本地图、UAST 轨迹和 FAST-LIVO2 点云。用 `rviz_view:=nav2` 或 `rviz_view:=fusion` 可只开一个 RViz。Gazebo 界面默认同时打开 YOLO 识别和 RGB-D 测距窗口，可用 `range_gui:=false` 关闭测距窗口。若 EGL 无法渲染，使用 `software_rendering:=true`。

- `target_route:=office` 选择原 Office 环线。 `target_route:=simple` 选择起点附近短路线。
- 默认长航线在东翼多绕一圈，每圈约 96.9 米，降落触发阈值为 45 米有效跟踪路程。 `mission:=false` 可连续看整圈。 `land_after_m:=10.0` 用于快速验证落地和返航。
- 追踪机的 UAST 水平速度上限默认 2.05 m/s。可用 `uast_max_speed:=1.52` 对比原配速。目标长航线的默认播放倍率为 1.15，可用 `target_speed_scale:=1.0` 恢复原配速。转向、制动空间和门框约束会降低实际速度。
- `search_bearing_deg:=-80.0` 是相对于起飞航向的初搜方位，左转为正。 UAST 默认跟踪中心距为 1.40 米，可用 `follow_distance:=1.55` 调远。
- `local_planner:=nav2 nav2:=true` 可启动旧 Nav2 跟踪作对照。 `vehicle:=rover target:=box` 保留小车与绿箱模式。
- 用 Ctrl+C 停止本次运行。此工作区默认使用 ROS 域 73 和独立 Gazebo 分区。观察端要使用相同的 `ROS_DOMAIN_ID`。

## 首次构建

ROS 软件源的配置见 [ROS 2 Humble 安装文档](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)。

```bash
sudo apt install -y ros-humble-ros-base python3-colcon-common-extensions \
  build-essential cmake pkg-config python3-pip python3-numpy python3-opencv python3-pyqt5 \
  libeigen3-dev libopencv-dev libpcl-dev libfmt-dev libboost-thread-dev \
  ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-ament-cmake-ros \
  ros-humble-image-transport ros-humble-tf2-geometry-msgs ros-humble-sensor-msgs-py ros-humble-rosidl-default-generators \
  ros-humble-ros-gz libignition-transport11-dev libignition-msgs8-dev libignition-math6-dev \
  ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-nav2-regulated-pure-pursuit-controller \
  ros-humble-rviz2
# 在仓库根目录执行
python3 -m pip install --target deps/uast_runtime numpy==1.26.4 onnxruntime==1.18.1
JOBS=4 ./build.sh --with-gazebo
```

构建物在本目录的 `build/`、`install/`、`log/` 和 `deps/`。日常运行直接加载 `tools/office-uast.onnx`。在本机的 x86_64 环境，跟踪和检测都使用 ONNX Runtime CPU。

## UAST 接入

以 [作者仓库指定版本](https://github.com/qinliangql/UAST/tree/1fcf5e0d34fc2cb2a0b7cf66d83374f39adb61bf) 和 [CVPR 2026 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Qin_UAST_Unified_Active_Search_and_Tracking_for_Arbitrary_Targets_with_CVPR_2026_paper.pdf) 为依据。作者 README 将发布代码描述为简化的 ROS 1 仿真版。

| 环节 | Gazebo 版本 |
| --- | --- |
| 作者网络 | 从 `UAST/saved/UAST_track/epoch50.pth` 导出 `UASTNetworkTrack`、状态归一化、格点变换和末端状态解码。输入是 160×96 深度、40×24 目标掩膜、速度／加速度／相对目标点。网络为 15 组末端位置、速度、加速度打分。 |
| 目标感知 | 公开 demo 按目标里程计投影目标模型。本版用相同时间戳的 Gazebo 彩色和深度帧。Office YOLO 提供检测框，红色机身与深度一致性提供像素掩膜和相对位置。模型与这个 Office 目标机型绑定。 |
| 跟踪、搜索与重捕 | ROS 2 节点从实测目标估计短期运动并生成跟踪点。失视时先转向最后观测方向，对实测轨迹和当前雷达扫描选取短程搜索点，并在需要时以 45° 步进扫视。目标到达图像边缘后出画时，第一帧未检出触发向该侧转头，随后用深度和雷达筛选可飞的搜索点。直线走廊被滚动代价地图阻断时，可选用 NavFn 路线上的近点作为网络输入。空掩膜也输入作者网络。重捕后切回跟踪点。 |
| 轨迹执行 | 保留作者五次多项式的端点约束，将原网络末端状态缩放到 Office 并用短时预瞄转换为 Gazebo 机体系速度。候选选择纳入朝向目标的进度、左右偏差和实时深度净空。 |
| 任务和安全 | 追踪时，RGB-D 门框给 UAST 候选提供门柱和横梁净空约束。合格轨迹连续通过，缺少可执行轨迹时保持等待。返航可使用 Nav2 的安全过门控制。双机接近时提早制动，若雷达确认退向或侧向有净空，追踪机主动避开。落地阶段停止水平追踪，保持当前高度，只转机头。优先用前视 RGB-D 确认，后续返航规划会避开已确认的落地点。进入 H 点附近后用低速闭环靠近并确认位置稳定。 |

公开版本的 ROS 1 SO(3) 控制器、自带模拟器、目标导航模型均未进入本仿真。Gazebo 的 `/office_demo/target_truth` 供离线评估，控制器只订阅相机观测和自身仿真里程计。上游 MIT 许可保存在 `vendor/UAST/LICENSE` 与导出模型旁的 `tools/office-uast.LICENSE`。

需要重新生成模型时，在本机使用下列命令。导出脚本用指定提交及权重运行 PyTorch，并逐项核对可见和空掩膜的 ONNX 输出。

```bash
# 在仓库根目录执行
python3 -m pip install --target deps/uast_export --index-url https://download.pytorch.org/whl/cpu torch==2.4.1+cpu
python3 -m pip install --upgrade --target deps/uast_export numpy==1.24.4 scipy==1.10.1 onnx==1.16.2 ruamel.yaml==0.18.6
PYTHONPATH="$PWD/deps/uast_export:$PWD/deps/uast_runtime" CUDA_VISIBLE_DEVICES='' \
  python3 tools/export_office_uast.py
```

## 任务交接与话题

目标机在初搜时悬停，收到视觉跟踪开始指令后沿长路线飞行。累计跟踪距离达到阈值且相机看见目标时请求降落。目标机先飞离门洞及门框两侧的净空区。收到减速降落信号后，追踪机停止水平追踪，原地转头观察。相机确认贴地且稳定时开始返航，12 秒内无法确认时记录 `LANDING_UNCONFIRMED` 后返航。追踪机减速进入 H 点，进入 0.16 米范围并保持 0.60 秒后，发布 `HOME` 并悬停。

| ROS 2 话题 | 内容 |
| --- | --- |
| `/office_demo/uast_mask` | 40×24 目标掩膜，空帧全零 |
| `/office_demo/uast_image_target` | 前视相机测得的目标方位角、仰角和检测置信度，置信度为零时表示该帧未检出 |
| `/office_demo/uast_goal` | 实测跟踪点或主动搜索点 |
| `/office_demo/uast_inference` | CSV 字段依次为帧时间 ns、掩膜像素数、有效候选数、选中索引（-1 表示未通过筛选）、CPU 阶段耗时 ms |
| `/office_demo/uast_path`、`/office_demo/uast_cmd_vel` | 选中候选轨迹和速度请求 |
| `/office_demo/uast_status` | 当前飞行控制权，例如 `UAST_TRAJECTORY`、`UAST_GATE`、`GATE_CLEARANCE`、`TARGET_CLEARANCE`、`NAV2_RETURN`、`HOME_APPROACH` |
| `/office_tracker_drone/cmd_vel` | 速度限制和安全仲裁后的实际飞行指令 |
| `/office_demo/mission_state`、`/office_demo/gate_status` | 任务状态及过门状态 |
| `/office_demo/target_landing_started` | 目标开始减速降落的布尔信号，用于切换悬停观察 |
| `/office_demo/landing_obstacle` | 已确认落地点的轮廓，供返航代价地图绕行 |
| `/office_demo/target_relative` | 目标相对位置（前视相机测量） |
| `/office_demo/target_below` | 目标相对位置（机腹相机测量） |
| `/cloud_registered`、`/path` | FAST-LIVO2 融合点云与轨迹 |

两路相机的话题都以追踪机的 `base_link` 为参考，X 向前、Y 向左、Z 向上，单位米。落地日志里的“目标离地高度”来自把观测转换到 `odom` 后的 Z 值，本场景地板高度约为 0。

## 运行验证

在启动仿真前打开第二个终端，先启动评估记录器。日志文件名需为新文件。

```bash
# 在仓库根目录执行
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=73
mkdir -p work
python3 tools/record_office_uast.py work/mission.jsonl --wall-seconds 300 --stop-at-home
python3 tools/summarize_office_uast.py work/mission.jsonl
```

`python3 tools/verify_topics.py` 检查传感器、点云和定位话题。首次验证记录见 [VALIDATION.md](VALIDATION.md)。

## Jetson 负责定位和测距，电脑负责仿真

在电脑上启动办公室 Gazebo、ROS 桥和点云适配。在两台机器能互相发现 ROS 2 节点的网络上使用相同的 `ROS_DOMAIN_ID`（本启动脚本默认 73），并使用 `ROS_LOCALHOST_ONLY=0`。电脑应发布 `/clock`、`/points_fastlio`、`/imu`、`/camera/image`、`/camera/depth_image`、`/camera/camera_info`。目标为四旋翼时，在 Jetson 上运行：

```bash
./run.sh processing vehicle:=drone target:=drone
```

电脑端可以用 RViz 看 Jetson 发布的 `/planning_cloud`、`/cloud_registered`、`/path`，用 `ros2 topic echo /office_demo/target_relative` 看测距。两台机器之间的网络需要允许 ROS 2/DDS 通信。使用相同设置时，可运行 `tools/verify_topics.py --processing-only` 验收处理链。

## 源码组成

- `src/sim_robot` 保留办公室、传感器和仿真标定。移植版增加了 UAST 推理、点搜索、任务交接和仿真评估话题。
- `src/fast_livo` 基于 LianjunLiu/ROS2-FAST-LIVO2 的提交 `0737fa0`。编译按系统架构使用通用编译选项。
- `src/vikit` 基于 Robotic-Developer-Road/rpg_vikit 的提交 `4b7abc8`。Vikit 使用可安装的 CMake/ament 目标。
- `vendor/Sophus` 基于 Sophus 提交 `de0f8d3`。
- `src/livox_ros_driver2` 提供 FAST-LIVO2 编译需要的 Livox 消息接口。当前点云源是仿真的 VLP-16。

- `src/cv_bridge` 基于 ROS Humble 的 vision_opencv 3.2.1。移植包随板上的 OpenCV 重新编译 C++ 图像桥，避免定位进程同时加载两套 OpenCV。
