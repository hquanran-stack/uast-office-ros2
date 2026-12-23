#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -r /opt/ros/humble/setup.bash ]]; then
    echo '需要 Ubuntu 22.04 和 ROS 2 Humble。安装步骤见 README.md。' >&2
    exit 1
fi
if (( $# > 1 )) || [[ -n ${1:-} && ${1:-} != --with-gazebo ]]; then
    echo "Usage: $0 [--with-gazebo]" >&2
    exit 2
fi

export PYTHONNOUSERSITE=1
source /opt/ros/humble/setup.bash
jobs=${JOBS:-2}
cmake -S vendor/Sophus -B build/sophus -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SOPHUS_TESTS=OFF -DBUILD_SOPHUS_EXAMPLES=OFF \
    -DCMAKE_INSTALL_PREFIX="$PWD/deps"
cmake --build build/sophus --parallel "$jobs"
cmake --install build/sophus

export CMAKE_BUILD_PARALLEL_LEVEL="$jobs"
export MAKEFLAGS="-j$jobs"
export CMAKE_PREFIX_PATH="$PWD/deps${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
colcon build --merge-install --executor sequential --base-paths src \
    --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    -DCV_BRIDGE_DISABLE_PYTHON=ON "-Dcv_bridge_DIR:PATH=$PWD/install/share/cv_bridge/cmake"

if [[ ${1:-} == --with-gazebo ]]; then
    pkg-config --exists ignition-transport11 ignition-msgs8 ignition-math6
    mkdir -p deps/bin
    read -r -a ignition_flags <<< "$(pkg-config --cflags --libs ignition-transport11 ignition-msgs8 ignition-math6)"
    c++ -O2 -std=c++17 tools/move_office_target.cc -o deps/bin/move_office_target "${ignition_flags[@]}"
fi
