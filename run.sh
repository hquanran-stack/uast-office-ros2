#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-}" in
    office)
        simulate=true
        if [[ ! -x deps/bin/move_office_target ]]; then
            echo "先运行 ./build.sh --with-gazebo" >&2
            exit 1
        fi
        export IGN_PARTITION=${IGN_PARTITION:-office_uast_$UID}
        ;;
    processing) simulate=false ;;
    *) echo "Usage: $0 {office|processing} [name:=value ...]" >&2; exit 2 ;;
esac
shift
if [[ ! -r install/local_setup.bash ]]; then
    echo "先运行 ./build.sh" >&2
    exit 1
fi
mkdir -p "$PWD/log/ros"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-73}
export ROS_LOG_DIR="$PWD/log/ros"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$PWD/deps/uast_runtime${PYTHONPATH:+:$PYTHONPATH}"
source /opt/ros/humble/setup.bash
source install/local_setup.bash
# Keep the lock in flock so Gazebo and other launch children cannot retain it.
if flock --nonblock --close --conflict-exit-code 75 "$PWD/install/office.lock" \
    ros2 launch sim_robot office_jetson.launch.py \
    "tools_dir:=$PWD/tools" "simulate:=$simulate" "$@"; then
    exit 0
else
    office_launch_status=$?
fi
if [[ $office_launch_status == 75 ]]; then
    echo 'Office 仿真正在运行。请先退出当前实例，再启动新的窗口。' >&2
fi
exit "$office_launch_status"
