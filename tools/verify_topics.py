#!/usr/bin/env python3
"""Verify that the demo publishes data, including nonempty point clouds."""

import argparse
import math
import time

from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=12)
    parser.add_argument('--processing-only', action='store_true')
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')

    topics = {
        '/clock': Clock,
        '/camera/image': Image,
        '/camera/depth_image': Image,
        '/camera/camera_info': CameraInfo,
        '/imu': Imu,
        '/points_fastlio': PointCloud2,
        '/aft_mapped_to_init': Odometry,
        '/planning_cloud': PointCloud2,
        '/cloud_registered': PointCloud2,
        '/path': Path,
        '/office_demo/target_relative': PointStamped,
    }
    if not args.processing_only:
        topics['/office_demo/target_truth'] = PoseStamped
    counts = dict.fromkeys(topics, 0)
    ranges = []

    def receive(message, topic):
        if isinstance(message, (Image, PointCloud2)) and not message.data:
            return
        if isinstance(message, Path) and not message.poses:
            return
        if isinstance(message, PointStamped):
            point = message.point
            ranges.append(math.hypot(point.x, point.y, point.z))
        counts[topic] += 1

    rclpy.init(args=[])
    node = rclpy.create_node('office_port_verification')
    try:
        for topic, message_type in topics.items():
            node.create_subscription(message_type, topic, lambda msg, t=topic: receive(msg, t),
                                     qos_profile_sensor_data)
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

    for topic, count in counts.items():
        print(f'{topic:<34} {count:>6} messages')
    if ranges:
        print(f'Target range: {min(ranges):.3f} to {max(ranges):.3f} m')
    return 0 if all(counts.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
