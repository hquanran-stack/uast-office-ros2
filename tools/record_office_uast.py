#!/usr/bin/env python3
"""Record ROS flight evidence. Only this observer consumes target truth."""

import argparse
import json
from math import atan2
from pathlib import Path
from time import monotonic

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, Twist, Vector3Stamped
from nav_msgs.msg import Odometry
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def xyz(point):
    return point.x, point.y, point.z


def command(msg):
    return (*xyz(msg.linear), msg.angular.z)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--wall-seconds', type=float, default=240)
    parser.add_argument('--stop-at-home', action='store_true')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('office_uast_recorder')
    retained = QoSProfile(depth=5, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    regular = QoSProfile(depth=5)
    started = monotonic()
    clock, home_at, last_print = 0.0, None, started
    with args.output.open('x', buffering=1) as output:
        def record(key, value):
            output.write(json.dumps({'clock': clock, 'type': key, 'data': value}, separators=(',', ':')) + '\n')

        def set_clock(msg):
            nonlocal clock
            clock = seconds(msg.clock)

        def status(msg):
            nonlocal home_at
            record('mission', msg.data)
            if msg.data == 'HOME':
                home_at = clock

        def uast_goal(msg):
            q = msg.pose.orientation
            record('goal', [seconds(msg.header.stamp), *xyz(msg.pose.position), 2 * atan2(q.z, q.w)])

        node.create_subscription(Clock, '/clock', set_clock, qos_profile_sensor_data)
        node.create_subscription(String, '/office_demo/mission_state', status, retained)
        node.create_subscription(String, '/office_demo/gate_status', lambda m: record('gate', m.data), retained)
        node.create_subscription(String, '/office_demo/uast_status', lambda m: record('owner', m.data), retained)
        node.create_subscription(String, '/office_demo/uast_inference',
                                 lambda m: record('inference', [float(x) for x in m.data.split(',')]), regular)
        node.create_subscription(Odometry, '/ground_truth', lambda m:
                                 record('tracker', [seconds(m.header.stamp), *xyz(m.pose.pose.position)]),
                                 qos_profile_sensor_data)
        node.create_subscription(PoseStamped, '/office_demo/target_truth', lambda m:
                                 record('target', [seconds(m.header.stamp), *xyz(m.pose.position)]),
                                 qos_profile_sensor_data)
        node.create_subscription(PoseStamped, '/office_demo/uast_goal', uast_goal, regular)
        node.create_subscription(Vector3Stamped, '/office_demo/uast_image_target', lambda m:
                                 record('image_target', [seconds(m.header.stamp), *xyz(m.vector)]), regular)
        node.create_subscription(PointStamped, '/office_demo/target_relative', lambda m:
                                 record('detection', [seconds(m.header.stamp), *xyz(m.point)]), regular)
        node.create_subscription(PointStamped, '/office_demo/target_below', lambda m:
                                 record('detection_below', [seconds(m.header.stamp), *xyz(m.point)]), regular)
        node.create_subscription(Twist, '/office_demo/uast_cmd_vel', lambda m: record('uast_cmd', command(m)), regular)
        node.create_subscription(Twist, '/office_tracker_drone/cmd_vel',
                                 lambda m: record('flight_cmd', command(m)), regular)
        try:
            while rclpy.ok() and monotonic() - started < args.wall_seconds:
                rclpy.spin_once(node, timeout_sec=.15)
                if args.stop_at_home and home_at is not None and clock - home_at >= 3.0:
                    break
                if monotonic() - last_print >= 15.0:
                    print(f'{args.output.name}: sim {clock:.1f} s', flush=True)
                    last_print = monotonic()
        except KeyboardInterrupt:
            pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
