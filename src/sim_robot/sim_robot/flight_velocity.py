"""Arbitrate Office mission motion, UAST trajectories, and flight safety."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin, tau
from time import monotonic

import cv2
from geometry_msgs.msg import Point, PointStamped, PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Bool, ColorRGBA, String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from .cloud_adapter import OUT_DTYPE
from .gate_clearance import ABOVE_BODY, BELOW_BODY, BRAKE_ACCELERATION, HALF_WIDTH, GateClearance, GateOpening
from .sensor_mounts import mounts
from .target_clearance import MEASUREMENT_MARGIN, MIN_CENTER_DISTANCE, allowed_closing_speed
from .target_prediction import TargetPrediction


NAVIGATION_YAW_LIMIT = 1.80
SIM_CLOCK_LAG_NS = 100_000_000
UAST_PLAN_MAX_AGE_NS = 450_000_000
UAST_GATE_SPEED = .90


def limit(value, low, high):
    return max(low, min(high, value))


@dataclass(frozen=True)
class UastGate:
    stamp: Time
    opening: GateOpening
    exit: np.ndarray
    low: float
    high: float


class FlightVelocity(Node):
    def __init__(self):
        super().__init__('office_flight_velocity')
        self.height = self.declare_parameter('hover_height', 0.70).value
        self.hover_height = self.height
        self.follow_z = self.declare_parameter('follow_z', False).value
        self.uast_max_speed = self.declare_parameter('uast_max_speed', 2.05).value
        if not 0.8 <= self.uast_max_speed <= 2.6:
            raise ValueError('uast_max_speed must be between 0.8 and 2.6 m/s')
        self.position = None
        self.navigation = None
        self.targets = deque(maxlen=6)
        self.below_targets = deque(maxlen=4)
        self.target_motion = TargetPrediction()
        self.target_clearance_until = None
        self.landing_site = None
        self.landing_hover_height = None
        self.prediction = None
        self.horizontal_speed = 0.0
        self.previous_command = None
        self.tf = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf, self)
        cv2.setNumThreads(1)
        sensor_offsets = mounts('drone')
        self.clearance = GateClearance(sensor_offsets['camera_link'])
        self.lidar_offset = sensor_offsets['lidar_link']
        self.side_scan = None
        self.images = deque(maxlen=5)
        self.last_gate_scan = None
        self.gate_candidate = None
        self.gate_observation = None
        self.passage = None
        self.gate_center_recovery = False
        self.gate_lane = 0.0
        self.gate_exit_at = None
        self.status = None
        self.mission_state = ''
        self.return_goal = None
        self.search_goal = None
        self.navigation_path = None
        self.search_progress = None
        self.search_backoff_until = None
        model = self.declare_parameter('uast_model', '').value
        self.uast = None
        self.uast_goal = None
        self.uast_gate = None
        self.uast_gate_hold_since = None
        self.uast_state = None
        self.uast_depths = deque(maxlen=10)
        self.uast_masks = deque(maxlen=8)
        self.uast_last_frame = None
        self.uast_plan = None
        self.uast_last_report = None
        self.uast_path_visible = False
        if model:
            from .uast_policy import UastPolicy

            self.uast = UastPolicy(model)
            self.uast_path = self.create_publisher(Path, '/office_demo/uast_path', 1)
            self.uast_command = self.create_publisher(Twist, '/office_demo/uast_cmd_vel', 1)
            self.uast_inference = self.create_publisher(String, '/office_demo/uast_inference', 5)
            self.uast_status = self.create_publisher(
                String, '/office_demo/uast_status', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_subscription(PoseStamped, '/office_demo/uast_goal', self.receive_uast_goal, 1)
            self.create_subscription(Image, '/office_demo/uast_mask', self.receive_uast_mask, 5)
            self.get_logger().info(f'UAST Track loaded using CPUExecutionProvider: {model}')
        self.takeoff_marked = False
        self.home_xy = None
        gate_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_publisher = self.create_publisher(String, '/office_demo/gate_status', gate_qos)
        self.gate_active_publisher = self.create_publisher(Bool, '/office_demo/gate_active', gate_qos)
        self.takeoff_marker = self.create_publisher(Marker, '/office_demo/takeoff_marker', gate_qos)
        self.publisher = self.create_publisher(Twist, '/office_tracker_drone/cmd_vel', 1)
        self.create_subscription(PointStamped, '/office_demo/target_relative', self.observe_target, 5)
        if self.follow_z:
            self.create_subscription(PointStamped, '/office_demo/target_below', self.observe_below_target, 5)
        self.create_subscription(PointStamped, '/office_demo/target_prediction', self.observe_prediction, 5)
        self.create_subscription(String, '/office_demo/mission_state', self.update_mission_state, gate_qos)
        self.create_subscription(PoseStamped, '/office_demo/return_goal', self.update_return_goal, gate_qos)
        self.create_subscription(PoseStamped, '/office_demo/search_goal', self.update_search_goal, 5)
        self.create_subscription(Odometry, '/wheel_odom', self.update_position, qos_profile_sensor_data)
        lidar_qos = QoSProfile(depth=1) if self.uast else qos_profile_sensor_data
        self.create_subscription(PointCloud2, '/points_fastlio', self.observe_side_scan, lidar_qos)
        self.create_subscription(Twist, '/cmd_vel', self.update_navigation, 1)
        self.create_subscription(Path, '/plan', self.update_path, 5)
        camera_qos = QoSProfile(depth=5) if self.uast else qos_profile_sensor_data
        self.create_subscription(CameraInfo, '/camera/camera_info', self.clearance.calibrate, camera_qos)
        self.create_subscription(Image, '/camera/depth_image', self.observe_depth, camera_qos)
        self.create_subscription(Image, '/camera/image', self.observe_image, camera_qos)
        self.create_timer(0.05, self.command_flight)

    def update_position(self, message):
        position = message.pose.pose.position
        altitude = position.z
        if isfinite(altitude):
            self.position = (Time.from_msg(message.header.stamp), message.pose.pose)
            if (not self.takeoff_marked and message.header.frame_id == 'odom'
                    and isfinite(position.x) and isfinite(position.y)):
                self.mark_takeoff(position)
            velocity = message.twist.twist.linear
            self.horizontal_speed = hypot(velocity.x, velocity.y)
            if self.uast is not None:
                stamp, pose = self.position
                point = np.array((pose.position.x, pose.position.y, pose.position.z))
                speed = np.zeros(3)
                acceleration = np.zeros(3)
                if self.uast_state is not None:
                    previous_stamp, previous_point, previous_speed, previous_accel = self.uast_state
                    dt = (stamp - previous_stamp).nanoseconds * 1e-9
                    if 0.005 <= dt <= 0.20:
                        speed = 0.65 * previous_speed + 0.35 * (point - previous_point) / dt
                        change = np.clip((speed - previous_speed) / dt, -1.5, 1.5)
                        acceleration = 0.75 * previous_accel + 0.25 * change
                self.uast_state = (stamp, point, speed, acceleration)

    def mark_takeoff(self, position):
        self.home_xy = (position.x, position.y)
        marker = Marker(ns='office_takeoff', type=Marker.LINE_LIST)
        marker.header.frame_id = 'odom'
        marker.pose.position = Point(x=position.x, y=position.y, z=0.045)
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.055
        marker.color.a = 1.0
        blue = ColorRGBA(r=0.25, g=0.60, b=1.0, a=1.0)
        white = ColorRGBA(r=0.94, g=0.97, b=1.0, a=1.0)
        for edge in range(36):
            for vertex in (edge, edge + 1):
                angle = tau * vertex / 36
                marker.points.append(Point(x=0.62 * cos(angle), y=0.62 * sin(angle)))
                marker.colors.append(blue)
        for x, y in ((-0.16, -0.22), (-0.16, 0.22), (0.16, -0.22),
                     (0.16, 0.22), (-0.16, 0.0), (0.16, 0.0)):
            marker.points.append(Point(x=x, y=y))
            marker.colors.append(white)
        self.takeoff_marker.publish(marker)
        self.takeoff_marked = True

    def update_navigation(self, message):
        if isfinite(message.linear.x) and isfinite(message.angular.z):
            self.navigation = (self.get_clock().now(), message)

    def update_path(self, message):
        if message.header.frame_id == 'odom':
            self.navigation_path = (self.get_clock().now(), message)

    def observe_target(self, message):
        if message.header.frame_id == 'base_link' and all(isfinite(v) for v in (
                message.point.x, message.point.y, message.point.z)):
            self.targets.append(message)

    def observe_below_target(self, message):
        if message.header.frame_id == 'base_link' and all(isfinite(v) for v in (
                message.point.x, message.point.y, message.point.z)):
            self.below_targets.append(message)

    def observe_prediction(self, message):
        if message.header.frame_id == 'odom':
            self.prediction = message

    def update_mission_state(self, message):
        self.mission_state = message.data

    def update_return_goal(self, message):
        if message.header.frame_id == 'odom':
            self.return_goal = message

    def update_search_goal(self, message):
        if message.header.frame_id == 'odom':
            self.search_goal = message

    def observe_image(self, message):
        if message.encoding in ('rgb8', 'bgr8'):
            self.images.append(message)

    def observed_position(self, now, observations):
        for target in reversed(observations):
            stamp = Time.from_msg(target.header.stamp)
            if not -SIM_CLOCK_LAG_NS <= (now - stamp).nanoseconds <= 500_000_000:
                continue
            try:
                pose = self.tf.lookup_transform('odom', 'base_link', stamp)
            except TransformException:
                continue
            return stamp, do_transform_point(target, pose).point
        return None, None

    def keep_target_clearance(self, now, pose, observation_stamp, observation, cmd):
        position = np.array((pose.position.x, pose.position.y, pose.position.z))
        measured = []
        if observation is not None:
            self.target_motion.observe(observation_stamp.nanoseconds * 1e-9, observation)
            measured.append(np.array((observation.x, observation.y, observation.z)))
        _, below = self.observed_position(now, self.below_targets)
        if below is not None:
            measured.append(np.array((below.x, below.y, below.z)))
        estimate = self.target_motion.estimate(now.nanoseconds * 1e-9, lead=0.18)
        if estimate is not None:
            measured.append(estimate)
        site = self.landing_site
        if site is not None and self.mission_state == 'RETURNING':
            # Keep horizontal stand-off while routing around the observed ground position.
            measured.append(np.array((site.x, site.y, position[2])))
        chasing = self.uast is not None and self.mission_state in ('', 'SEARCHING', 'TRACKING', 'REACQUIRING')
        if not chasing:
            self.target_clearance_until = None
        retreat_active = self.target_clearance_until is not None and now <= self.target_clearance_until
        if not measured:
            if retreat_active and self.passage is None:
                cmd.linear.x = cmd.linear.y = 0.0
                return True
            return False

        relative = min((sample - position for sample in measured), key=np.linalg.norm)
        distance = np.linalg.norm(relative)
        if distance > 2.7:
            self.target_clearance_until = None
            return
        if distance < 0.01:
            cmd.linear.x = cmd.linear.y = cmd.linear.z = 0.0
            return
        rotation = self.clearance.rotation(pose.orientation)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        x, y, z = relative / distance
        direction = np.array((x * cos(yaw) + y * sin(yaw), -x * sin(yaw) + y * cos(yaw), z))
        closing = float(np.array((cmd.linear.x, cmd.linear.y, cmd.linear.z)) @ direction)
        target_velocity = np.zeros(3)
        if (below is None and observation_stamp is not None
                and -SIM_CLOCK_LAG_NS <= (now - observation_stamp).nanoseconds <= 500_000_000):
            target_velocity = self.target_motion.velocity
        radial_speed = limit(float(target_velocity @ (relative / distance)), -.95, .85)
        buffer = MIN_CENTER_DISTANCE + MEASUREMENT_MARGIN
        retreat_threshold = buffer + .20 + .57 * max(0.0, -radial_speed) if chasing else buffer
        if chasing and distance < retreat_threshold:
            self.target_clearance_until = now + Duration(seconds=.95)
            retreat_active = True
        stopping_range = distance - .11 if chasing else distance
        allowance = radial_speed if distance > retreat_threshold + .18 else min(0.0, radial_speed)
        allowed = max(0.0, allowed_closing_speed(stopping_range, BRAKE_ACCELERATION) + allowance)
        if closing > allowed:
            scale = allowed / closing
            cmd.linear.x *= scale
            cmd.linear.y *= scale
            cmd.linear.z *= scale
        if (distance < retreat_threshold or retreat_active) and self.passage is None:
            horizontal = hypot(direction[0], direction[1])
            if horizontal > 0.55:
                back, side = -direction[:2] / horizontal
                if chasing:
                    speed = min(1.05, .66 + max(0.0, -radial_speed))
                    relative_xy = direction[:2] * distance
                    motion = np.array((target_velocity[0] * cos(yaw) + target_velocity[1] * sin(yaw),
                                       -target_velocity[0] * sin(yaw) + target_velocity[1] * cos(yaw)))
                    times = np.array([.38, .70, 1.02])[:, None]
                    forecast = relative_xy + times * motion
                    options = []
                    for magnitude in (speed, .63, .38):
                        for angle in (0.0, .63, -.63, 1.10, -1.10, 1.48, -1.48):
                            escape = magnitude * np.array([back * cos(angle) - side * sin(angle),
                                                           back * sin(angle) + side * cos(angle)])
                            future_gap = np.linalg.norm(forecast - np.maximum(0.0, times - .15) * escape, axis=1)
                            options.append((float(np.min(future_gap)), *escape))
                    directions = [item[1:] for item in sorted(options, reverse=True)]
                else:
                    directions = [(.38 * back, .38 * side)]
                for x, y in directions:
                    if self.directional_lidar_status(now, x, y) is None:
                        cmd.linear.x, cmd.linear.y = float(x), float(y)
                        if chasing:
                            cmd.linear.z = 0.0
                        return True
                if chasing:
                    cmd.linear.x = cmd.linear.y = 0.0
                    return True
        return False

    def remember_landing_site(self, now, front):
        landing = self.mission_state in ('TARGET_LANDING', 'WAITING_FOR_LANDING_VIEW',
                                         'LANDING_CONFIRMED', 'LANDING_UNCONFIRMED')
        if landing:
            _, below = self.observed_position(now, self.below_targets)
            for observation in (below, front):
                if observation is not None and 0.08 <= observation.z <= 0.24:
                    self.landing_site = observation
                    break
        return landing

    def report(self, message):
        if message != self.status:
            self.status = message
            self.status_publisher.publish(String(data=message))
            if message != 'CLEAR':
                self.get_logger().info(message)

    @staticmethod
    def sensor_current(now, stamp):
        # Sensor headers arrive independently of the relayed ROS clock.
        return -SIM_CLOCK_LAG_NS <= (now - stamp).nanoseconds <= 300_000_000

    def depth_status(self, now, command):
        stamp = self.clearance.stamp
        if stamp is None or not self.sensor_current(now, Time.from_msg(stamp)):
            return 'waiting for fresh depth'
        return self.clearance.check(command.linear.x, command.linear.z, command.linear.y,
                                    measured_speed=self.horizontal_speed)

    def try_slower_forward(self, now, command, obstruction):
        if command.linear.x <= 0.30 or obstruction not in (
                'obstacle in flight corridor', 'clearance unknown'):
            return False
        forward, lateral = command.linear.x, command.linear.y
        for scale in (0.70, 0.48, 0.32):
            command.linear.x = forward * scale
            command.linear.y = lateral * scale
            if self.depth_status(now, command) is None:
                return True
        command.linear.x, command.linear.y = forward, lateral
        return False

    def observe_depth(self, message):
        self.clearance.update_depth(message)
        if self.uast and self.clearance.stamp == message.header.stamp:
            self.uast_depths.append((message.header.stamp, self.clearance.depth))

    def receive_uast_goal(self, goal):
        if goal.header.frame_id == 'odom':
            self.uast_goal = goal
        else:
            self.uast_goal = self.uast_plan = None

    def receive_uast_mask(self, message):
        if message.encoding == 'mono8' and (message.height, message.width, message.step) == (24, 40, 40):
            mask = np.frombuffer(message.data, dtype=np.uint8).reshape(24, 40) != 0
            self.uast_masks.append((message.header.stamp, mask))

    def update_uast_gate(self, now, pose, goal, target):
        position = np.array((pose.position.x, pose.position.y))
        if self.uast_gate is not None:
            opening = self.uast_gate.opening
            ahead = float(opening.normal @ (position - opening.center))
            if ahead > .58:
                self.clear_uast_gate('PASSED: UAST trajectory cleared the gate')
                self.gate_observation = self.gate_candidate = None
            elif ahead < -3.4 or (now - self.uast_gate.stamp).nanoseconds > 8_000_000_000:
                self.clear_uast_gate('HOLD: UAST gate observation expired')
            elif self.mission_state == 'REACQUIRING' and goal is not None:
                goal_xy = np.array((goal.pose.position.x, goal.pose.position.y))
                if (float(opening.normal @ (goal_xy - opening.center)) < 0.05
                        and hypot(goal_xy[0] - position[0], goal_xy[1] - position[1]) > 0.25):
                    self.clear_uast_gate('HOLD: UAST gate no longer on search path')
            return
        if self.gate_observation is None:
            return
        stamp, opening = self.gate_observation
        if not -SIM_CLOCK_LAG_NS <= (now - stamp).nanoseconds <= 850_000_000:
            return
        distance = float(opening.normal @ (opening.center - position))
        if not .12 < distance < 2.8:
            return
        side = float(opening.tangent @ (position - opening.center))
        for point in (goal.pose.position, target):
            if point is None:
                continue
            offset = np.array([point.x, point.y]) - opening.center
            ahead = float(opening.normal @ offset)
            if ahead < .18:
                continue
            across = float(opening.tangent @ offset)
            intercept = (ahead * side + distance * across) / (distance + ahead)
            if abs(intercept) > opening.half_width + .37:
                continue
            low = max(.48, opening.bottom + BELOW_BODY + .035)
            high = min(1.12, opening.top - ABOVE_BODY - .035)
            room = opening.half_width - HALF_WIDTH - .13
            if high - low < .035 or room <= .02:
                return
            # Preserve an off-center line through the opening when it fits.
            lane = limit(intercept, -room, room)
            xy = opening.center + 1.45 * opening.normal + lane * opening.tangent
            height = float(limit(pose.position.z, low + .013, high - .013))
            self.uast_gate = UastGate(now, opening, np.array([*xy, height]), low, high)
            self.uast_plan = self.uast_last_frame = None
            self.gate_active_publisher.publish(Bool(data=True))
            self.report('UAST GATE: opening confirmed, checking network candidates')
            return

    def clear_uast_gate(self, status):
        self.uast_gate = self.uast_plan = self.uast_gate_hold_since = None
        self.gate_active_publisher.publish(Bool(data=False))
        self.report(status)

    def handoff_uast_gate(self, now, pose, goal):
        """Hand off a stalled UAST gate to the deterministic gate clearance controller."""
        gate = self.uast_gate
        if gate is None:
            return False
        if goal is not None:
            goal_xy = np.array((goal.pose.position.x, goal.pose.position.y))
            if float(gate.opening.normal @ (goal_xy - gate.opening.center)) < -0.10:
                self.clear_uast_gate('HOLD: UAST gate no longer on target path')
                return False
        height = float(limit(pose.position.z, gate.low + 0.015, gate.high - 0.015))
        self.gate_exit_at = None
        self.passage = (now, gate.opening, height, gate.low, gate.high)
        self.uast_gate = self.uast_plan = self.uast_gate_hold_since = None
        self.gate_active_publisher.publish(Bool(data=True))
        self.report(f'ALIGN: handing off stalled gate {gate.opening.bottom:.2f}-{gate.opening.top:.2f} m')
        return True

    def uast_tracking(self, now, pose):
        goal = self.uast_goal
        if (goal is None or self.uast_state is None or
                not self.sensor_current(now, Time.from_msg(goal.header.stamp))):
            self.uast_plan = None
            return Twist()
        position = self.uast_state[1]
        rotation = self.clearance.rotation(pose.orientation)
        yaw = atan2(rotation[1, 0], rotation[0, 0])
        c, s = cos(yaw), sin(yaw)
        world_from_body = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        target = np.array((goal.pose.position.x, goal.pose.position.y, goal.pose.position.z))
        gate = self.uast_gate
        yaw_only = gate is None and hypot(*(target - position)[:2]) < .08
        if gate is not None:
            # Keep a verified opening as the translation goal while the camera
            # searches. A missing detection must not erase the gate trajectory.
            target = gate.exit
        error = world_from_body.T @ (target - position)
        q = goal.pose.orientation
        desired_yaw = 2.0 * atan2(q.z, q.w)
        yaw_error = atan2(sin(desired_yaw - yaw), cos(desired_yaw - yaw))
        command = Twist()
        if gate is not None:
            approach_yaw = atan2(target[1] - position[1], target[0] - position[0])
            glance = limit(atan2(sin(desired_yaw - approach_yaw), cos(desired_yaw - approach_yaw)), -.39, .39)
            desired_yaw = approach_yaw + glance
            yaw_error = atan2(sin(desired_yaw - yaw), cos(desired_yaw - yaw))
        turn_limit = 1.85 if self.mission_state != 'REACQUIRING' else 2.15
        command.angular.z = limit(3.2 * yaw_error, -turn_limit, turn_limit)
        command.linear.z = limit(1.45 * error[2], -.28, .35)
        distance = hypot(*error[:2])
        tracking = self.mission_state in ('', 'TRACKING')
        maximum = self.uast_max_speed if tracking else min(1.75, self.uast_max_speed)
        allowed = min(maximum, 1.45 * distance)
        allowed *= limit(1.0 - .55 * abs(yaw_error), .45, 1.0)
        if gate is not None:
            allowed = min(allowed, UAST_GATE_SPEED)
        if yaw_only or error[0] <= 0.0 or abs(atan2(error[1], error[0])) > .90:
            self.uast_plan = None
            return command

        if self.uast_last_frame is not None and (now - self.uast_last_frame).nanoseconds < -1_000_000_000:
            self.uast_last_frame = self.uast_plan = None
        for stamp, mask in reversed(self.uast_masks):
            frame_time = Time.from_msg(stamp)
            if not -SIM_CLOCK_LAG_NS <= (now - frame_time).nanoseconds <= UAST_PLAN_MAX_AGE_NS:
                continue
            if (self.uast_last_frame is not None
                    and (frame_time - self.uast_last_frame).nanoseconds < 95_000_000):
                break
            depth = next((image for depth_stamp, image in reversed(self.uast_depths)
                          if depth_stamp == stamp), None)
            if depth is None:
                continue
            self.uast_last_frame = frame_time
            start = monotonic()
            speed, accel = self.uast_state[2:]
            candidates = self.uast.candidates(depth, mask, world_from_body.T @ speed,
                                             world_from_body.T @ accel, error, maximum)
            elapsed = (monotonic() - start) * 1000.0
            self.uast_plan = None
            for candidate in candidates:
                forward, lateral, climb = candidate.velocity
                track = position + candidate.track @ world_from_body.T
                if gate is not None and not gate.opening.allows_passage(track, gate.low, gate.high):
                    continue
                factor = min(1.0, allowed / hypot(forward, lateral))
                proposed = deepcopy(command)
                proposed.linear.x = float(forward * factor)
                proposed.linear.y = float(limit(lateral * factor, -.48, .48))
                vertical = .22 * climb + .78 * command.linear.z
                altitude = pose.position.z
                proposed.linear.z = float(limit(vertical, max(-.28, 1.4 * (.48 - altitude)),
                                                min(.35, 1.4 * (1.12 - altitude))))
                obstruction = self.depth_status(now, proposed)
                if obstruction and not self.try_slower_forward(now, proposed, obstruction):
                    continue
                if gate is not None and not self.uast_gate_command_clear(gate, position, world_from_body, proposed):
                    continue
                self.uast_plan = (frame_time, proposed, track, candidate.index)
                break
            picked = self.uast_plan[-1] if self.uast_plan is not None else -1
            self.uast_inference.publish(String(data=(
                f'{frame_time.nanoseconds},{int(mask.sum())},{len(candidates)},{picked},{elapsed:.3f}')))
            break
        if self.uast_plan is not None:
            stamp, result, path, _ = self.uast_plan
            if -SIM_CLOCK_LAG_NS <= (now - stamp).nanoseconds <= UAST_PLAN_MAX_AGE_NS:
                # The synchronized detector mask can lag the live depth stream.
                # Re-limit the cached plan to the current goal on every control tick.
                speed = hypot(result.linear.x, result.linear.y)
                factor = min(1.0, allowed / max(speed, 1e-6))
                command.linear.x, command.linear.y = result.linear.x * factor, result.linear.y * factor
                command.linear.z = result.linear.z
                if (self.depth_status(now, command) is None and
                        (gate is None or self.uast_gate_command_clear(gate, position, world_from_body, command))):
                    self.publish_uast_path(now, path)
                    self.uast_command.publish(command)
                    return command
                command.linear.x = command.linear.y = 0.0
        if gate is None and not yaw_only and error[0] > .12 and abs(atan2(error[1], error[0])) <= .85:
            fallback = deepcopy(command)
            fallback.linear.x = float(min(allowed, .95, 1.2 * error[0]))
            fallback.linear.y = float(limit(.60 * error[1], -.35, .35))
            obstruction = self.depth_status(now, fallback)
            if obstruction is None or self.try_slower_forward(now, fallback, obstruction):
                return fallback
        return command

    def uast_gate_command_clear(self, gate, position, world_from_body, command):
        velocity = world_from_body @ np.array([command.linear.x, command.linear.y, command.linear.z])
        normal_speed = float(velocity[:2] @ gate.opening.normal)
        if normal_speed < .035:
            return False
        # Check the next control interval plus the current stopping distance.
        horizon = .24 + max(self.horizontal_speed, hypot(*velocity[:2])) / (2.0 * BRAKE_ACCELERATION)
        target = position + horizon * velocity
        return gate.opening.allows_passage(np.stack((position, target)), gate.low, gate.high)

    def publish_uast_path(self, now, trajectory):
        message = Path()
        message.header.stamp, message.header.frame_id = now.to_msg(), 'odom'
        for x, y, z in trajectory:
            waypoint = PoseStamped(header=message.header)
            waypoint.pose.position = Point(x=float(x), y=float(y), z=float(z))
            waypoint.pose.orientation.w = 1.0
            message.poses.append(waypoint)
        self.uast_path.publish(message)
        self.uast_path_visible = bool(message.poses)

    def report_uast(self, owner):
        if self.uast is not None and owner != self.uast_last_report:
            self.uast_status.publish(String(data=owner))
            self.uast_last_report = owner
            self.get_logger().info(f'Flight owner: {owner}')

    def observe_side_scan(self, message):
        if message.header.frame_id == 'lidar_link' and message.width and message.point_step == OUT_DTYPE.itemsize:
            self.side_scan = (Time.from_msg(message.header.stamp), message)

    def lateral_status(self, now, lateral):
        return self.directional_lidar_status(now, 0.0, lateral)

    def directional_lidar_status(self, now, forward, lateral):
        if self.side_scan is None:
            return 'waiting for fresh side lidar'
        age = (now - self.side_scan[0]).nanoseconds * 1e-9
        if not -SIM_CLOCK_LAG_NS * 1e-9 <= age <= 0.42:
            return 'waiting for fresh side lidar'
        points = np.frombuffer(self.side_scan[1].data, dtype=OUT_DTYPE)
        dx, dy, dz = self.lidar_offset
        magnitude = hypot(forward, lateral)
        if magnitude <= 0.01:
            return None
        x, y = (points['x'] + dx), (points['y'] + dy)
        toward = (forward * x + lateral * y) / magnitude
        cross = (lateral * x - forward * y) / magnitude
        height = points['z'] + dz
        speed = max(magnitude, self.horizontal_speed)
        # Points are still in the scan's body frame; reserve the possible travel since then.
        travel = max(0.40, speed) * max(0.0, age)
        reach = HALF_WIDTH + 0.12 + 0.28 * speed + speed**2 / (2 * BRAKE_ACCELERATION) + travel
        occupied = ((np.abs(cross) < HALF_WIDTH + 0.05)
                    & (toward > HALF_WIDTH - 0.05) & (toward <= reach)
                    & (height >= -BELOW_BODY - 0.03) & (height <= ABOVE_BODY + 0.04))
        if np.count_nonzero(occupied) >= 3:
            return 'obstacle in lateral flight corridor'
        return None

    def update_gate(self, now):
        stamp = self.clearance.stamp
        if stamp is None:
            return
        frame_time = Time.from_msg(stamp)
        if not self.sensor_current(now, frame_time):
            return
        if self.last_gate_scan is not None and (frame_time - self.last_gate_scan).nanoseconds < 150_000_000:
            return
        for image in reversed(self.images):
            if image.header.stamp != stamp:
                continue
            try:
                pose = self.tf.lookup_transform('odom', 'base_link', frame_time)
            except TransformException:
                return
            opening = self.clearance.opening(image, pose.transform)
            self.last_gate_scan = frame_time
            if opening is not None:
                previous = self.gate_candidate
                if previous is not None:
                    last_time, last = previous
                    if ((frame_time - last_time).nanoseconds <= 550_000_000
                            and np.linalg.norm(opening.center - last.center) < 0.19
                            and abs(opening.bottom - last.bottom) < 0.10
                            and abs(opening.top - last.top) < 0.10):
                        self.gate_observation = (frame_time, opening)
                self.gate_candidate = (frame_time, opening)
            return

    def start_passage(self, now, pose, command, target, obstacle):
        if self.gate_observation is None:
            return
        stamp, gate = self.gate_observation
        if not 0 <= (now - stamp).nanoseconds <= 900_000_000:
            return
        position = np.array([pose.position.x, pose.position.y])
        distance = gate.normal @ (gate.center - position)
        if not 0.24 < distance < 2.25:
            return
        tangent = gate.tangent
        if self.follow_z:
            def aligns(point, max_ahead):
                offset = np.array([point.x, point.y]) - gate.center
                return (0.18 < gate.normal @ offset <= max_ahead and
                        abs(tangent @ offset) < gate.half_width + 0.32)

            goal_aligned = target is not None and aligns(target, 4.0)
            if not goal_aligned and self.navigation_path is not None and command.linear.x > 0.02:
                received, path = self.navigation_path
                if 0 <= (now - received).nanoseconds <= 800_000_000:
                    goal_aligned = any(aligns(pose.pose.position, 0.74) for pose in path.poses)
            if not goal_aligned:
                return
        elif command.linear.x <= 0.02:
            return

        low = max(0.48, gate.bottom + BELOW_BODY)
        high = min(1.12, gate.top - ABOVE_BODY)
        if high - low < 0.035 or gate.half_width < HALF_WIDTH + 0.035:
            return 'gate opening cannot be confirmed to fit' if obstacle or self.uast else None
        off_center = abs(tangent @ (position - gate.center)) > 0.23
        approaching_opening = distance < 1.65 and command.linear.x > 0.10
        if low <= pose.position.z <= high and not obstacle and not off_center and not approaching_opening:
            return
        height = limit(self.height, low + 0.015, high - 0.015)
        self.gate_exit_at = None
        self.passage = (now, gate, height, low, high)
        self.gate_active_publisher.publish(Bool(data=True))
        self.report(f'ALIGN: gate {gate.bottom:.2f}-{gate.top:.2f} m, flying at {height:.2f} m')
        return None

    def end_passage(self, status):
        self.passage = None
        self.gate_center_recovery = False
        self.gate_lane = 0.0
        self.gate_observation = None
        self.gate_active_publisher.publish(Bool(data=False))
        self.report(status)

    def pass_gate(self, now, pose):
        started, gate, height, low, high = self.passage
        position = np.array([pose.position.x, pose.position.y])
        ahead = gate.normal @ (position - gate.center)
        if (now - started).nanoseconds > 23_000_000_000:
            self.end_passage('HOLD: gate passage timed out')
            return Twist()

        q = pose.orientation
        yaw = atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        tangent = gate.tangent
        side_error = tangent @ (position - gate.center)
        lane_error = side_error - self.gate_lane
        room = gate.half_width - HALF_WIDTH
        centered = abs(lane_error) <= max(0.035, min(0.26, room - 0.13))
        if centered:
            self.gate_center_recovery = False

        # Steer sideways while advancing. Keep enough distance to brake before
        # the frame if the lateral correction cannot finish in time.
        sideways = float(limit(-1.55 * lane_error, -0.40, 0.40))
        remaining = max(0.0, abs(side_error) - max(0.02, room - 0.09))
        forward = 0.80
        if remaining > 0.0:
            stopping_distance = self.horizontal_speed**2 / (2 * BRAKE_ACCELERATION)
            runway = max(0.0, -ahead - 0.32 - stopping_distance)
            forward = min(forward, runway * abs(sideways) / remaining)
            if forward < 0.14 or abs(side_error) > room + 0.12:
                self.gate_center_recovery = True

        normal_yaw = atan2(gate.normal[1], gate.normal[0])
        heading = atan2(sin(normal_yaw - yaw), cos(normal_yaw - yaw))
        cmd = Twist()
        cmd.angular.z = limit(3.1 * heading, -1.55, 1.55)
        cmd.linear.z = limit(1.8 * (height - pose.position.z), -0.25, 0.25)
        heading_margin = 0.15 if self.gate_center_recovery else 0.35
        if abs(heading) > heading_margin or not low <= pose.position.z <= high:
            self.report('ALIGN: facing the gate')
            return cmd
        if self.gate_center_recovery:
            if self.horizontal_speed > 0.48:
                self.report('ALIGN: braking before the sideways correction')
                return cmd
            cmd.linear.y = float(limit(sideways * cos(heading), -0.40, 0.40))
            obstruction = self.lateral_status(now, cmd.linear.y)
        else:
            motion = gate.normal * forward + tangent * sideways
            cmd.linear.x = float(max(0.0, motion[0] * cos(yaw) + motion[1] * sin(yaw)))
            cmd.linear.y = float(-motion[0] * sin(yaw) + motion[1] * cos(yaw))
            obstruction = self.depth_status(now, cmd)
            if obstruction and self.try_slower_forward(now, cmd, obstruction):
                obstruction = None
        if obstruction:
            cmd.linear.x = 0.0
            cmd.linear.y = 0.0
            if not centered and obstruction in ('obstacle in flight corridor', 'clearance unknown'):
                self.gate_center_recovery = True
                self.gate_lane = 0.0
            self.report(f'HOLD: {obstruction}')
        elif self.gate_center_recovery:
            self.report('ALIGN: sliding sideways while facing the gate')
        else:
            self.report('PASSING: coordinated forward and lateral flight')
        return cmd

    def finish_passage(self, now, pose):
        if self.passage is None:
            return
        _, gate, _, _, _ = self.passage
        position = np.array([pose.position.x, pose.position.y])
        if gate.normal @ (position - gate.center) > 0.58:
            self.end_passage('PASSED: gate clearance verified')
            if self.follow_z and self.mission_state in ('', 'TRACKING', 'REACQUIRING'):
                self.gate_exit_at = now

    def continue_after_gate(self, now, pose, target, cmd):
        if self.gate_exit_at is None:
            return cmd
        if (not 0 <= (now - self.gate_exit_at).nanoseconds <= 400_000_000
                or self.mission_state not in ('', 'TRACKING', 'REACQUIRING')
                or cmd.linear.x > 0.16):
            self.gate_exit_at = None
            return cmd
        if target is not None and hypot(target.x - pose.position.x, target.y - pose.position.y) < 0.90:
            self.gate_exit_at = None
            return cmd
        if self.previous_command is not None and self.previous_command[1] > 0.12:
            exit_command = deepcopy(cmd)
            exit_command.linear.x = min(0.60, self.previous_command[1])
            exit_command.angular.z = limit(cmd.angular.z, -0.65, 0.65)
            if self.depth_status(now, exit_command) is None:
                return exit_command
        return cmd

    def recover_blocked_search(self, now, pose, cmd):
        goal = self.search_goal
        if (self.passage is not None or self.mission_state not in ('', 'REACQUIRING')
                or goal is None or not self.sensor_current(now, Time.from_msg(goal.header.stamp))):
            self.search_progress = self.search_backoff_until = None
            return cmd
        position = pose.position
        if self.search_progress is None:
            self.search_progress = (now, position.x, position.y)
        moved_at, x, y = self.search_progress
        if self.search_backoff_until is not None:
            if now <= self.search_backoff_until and self.directional_lidar_status(now, -0.32, 0.0) is None:
                cmd.linear.x, cmd.linear.y, cmd.angular.z = -0.32, 0.0, 0.0
                return cmd
            self.search_backoff_until = None
            self.search_progress = (now, position.x, position.y)
            return cmd
        if hypot(position.x - x, position.y - y) >= 0.22:
            self.search_progress = (now, position.x, position.y)
            return cmd
        if (now - moved_at).nanoseconds < 1_100_000_000 or self.horizontal_speed > 0.12:
            return cmd
        look_ahead = Twist()
        look_ahead.linear.x = 0.25
        if (self.depth_status(now, look_ahead) == 'obstacle in flight corridor'
                and self.directional_lidar_status(now, -0.32, 0.0) is None):
            self.search_backoff_until = now + Duration(seconds=1.2)
            cmd.linear.x, cmd.linear.y, cmd.angular.z = -0.32, 0.0, 0.0
            self.report('SEARCH: backing away from a blocked corridor')
        return cmd

    def command_flight(self):
        if self.position is None:
            return
        now = self.get_clock().now()
        stamp, pose = self.position
        altitude = pose.position.z
        cmd = Twist()
        owner = 'HOLD'
        if -SIM_CLOCK_LAG_NS <= (now - stamp).nanoseconds <= 400_000_000:
            returning = self.mission_state in ('RETURNING', 'HOME', 'RETURN_BLOCKED')
            observed_at, observed_target = self.observed_position(now, self.targets) if self.follow_z else (None, None)
            landing = self.remember_landing_site(now, observed_target)
            target = observed_target if not returning else None
            if returning:
                self.height = self.hover_height
                goal = self.return_goal
                if (self.mission_state == 'RETURNING' and goal is not None
                        and 0 <= (now - Time.from_msg(goal.header.stamp)).nanoseconds <= 500_000_000):
                    target = goal.pose.position
            elif target is not None and hypot(target.x - pose.position.x, target.y - pose.position.y) > 0.65:
                prediction = self.prediction
                if (prediction is not None and
                        0 <= (now - Time.from_msg(prediction.header.stamp)).nanoseconds <= 280_000_000):
                    self.height = limit(prediction.point.z - 0.20, 0.48, 1.12)
                else:
                    self.height = limit(target.z - 0.20, 0.48, 1.12)
            if landing:
                if self.landing_hover_height is None:
                    self.landing_hover_height = altitude
                self.height = self.landing_hover_height
            cmd.linear.z = limit(1.8 * (self.height - altitude), -0.35, 0.45)
            uast_active = self.uast is not None and self.mission_state in (
                '', 'SEARCHING', 'TRACKING', 'REACQUIRING')
            goal = self.uast_goal
            has_uast_goal = goal is not None and self.sensor_current(now, Time.from_msg(goal.header.stamp))
            if not uast_active and self.uast_gate is not None:
                self.clear_uast_gate('CLEAR')
            if uast_active and altitude >= .43 and self.passage is None and has_uast_goal:
                self.update_gate(now)
                self.update_uast_gate(now, pose, goal, target)
                cmd = self.uast_tracking(now, pose)
                owner = 'UAST_TRAJECTORY' if cmd.linear.x > .02 else 'UAST_VIEW_SEARCH' if (
                    abs(cmd.angular.z) > .04) else 'UAST_HOLD'
                if self.uast_gate is not None:
                    if cmd.linear.x > .02:
                        owner = 'UAST_GATE'
                        self.uast_gate_hold_since = None
                        self.report('UAST GATE: executing a checked trajectory')
                    else:
                        if self.uast_gate_hold_since is None:
                            self.uast_gate_hold_since = now
                        elif (now - self.uast_gate_hold_since).nanoseconds >= 750_000_000:
                            if self.handoff_uast_gate(now, pose, goal):
                                owner = 'GATE_CLEARANCE'
                        if owner == 'UAST_HOLD':
                            self.report('HOLD: no UAST trajectory fits the measured opening')
                else:
                    self.uast_gate_hold_since = None
            elif not uast_active and self.navigation is not None and altitude >= .43:
                received, navigation = self.navigation
                if 0 <= (now - received).nanoseconds <= 350_000_000:
                    scale = NAVIGATION_YAW_LIMIT / max(NAVIGATION_YAW_LIMIT, abs(navigation.angular.z))
                    cmd.linear.x = navigation.linear.x * scale
                    cmd.angular.z = navigation.angular.z * scale
                    if landing:
                        cmd.linear.x = 0.0
                        owner = 'LANDING_OBSERVATION'
                    elif returning and self.home_xy is not None and hypot(
                            pose.position.x - self.home_xy[0], pose.position.y - self.home_xy[1]) < 1.30:
                        owner = 'HOME_APPROACH'
                    else:
                        owner = 'NAV2_RETURN' if returning else 'MISSION' if self.uast else 'NAV2'
            gate_target = target
            if (gate_target is None and not returning and self.search_goal is not None and
                    0 <= (now - Time.from_msg(self.search_goal.header.stamp)).nanoseconds <= 400_000_000):
                gate_target = self.search_goal.pose.position
            self.finish_passage(now, pose)
            if not self.uast:
                cmd = self.continue_after_gate(now, pose, target, cmd)
            if (not uast_active and self.passage is None and altitude >= 0.43
                    and (cmd.linear.x > 0.02 or gate_target is not None)):
                obstruction = self.depth_status(now, cmd)
                gate_problem = None
                if not landing and self.mission_state not in ('HOME', 'RETURN_BLOCKED'):
                    self.update_gate(now)
                    gate_problem = self.start_passage(now, pose, cmd, gate_target, obstruction)
                if self.passage is None:
                    if gate_problem or (obstruction and cmd.linear.x > 0.02 and
                                        not self.try_slower_forward(now, cmd, obstruction)):
                        cmd.linear.x = cmd.linear.y = cmd.linear.z = 0.0
                        self.report(f'HOLD: {gate_problem or obstruction}')
                        owner = 'FLIGHT_CLEARANCE_HOLD'
                    elif self.status != 'PASSED: gate clearance verified' and self.search_backoff_until is None:
                        self.report('CLEAR')
            if self.passage is not None:
                if self.follow_z or cmd.linear.x > 0.02:
                    cmd = self.pass_gate(now, pose)
                    owner = 'GATE_CLEARANCE'
                    self.uast_plan = None
                else:
                    self.end_passage('HOLD: manual forward command ended')
            if self.follow_z:
                if not self.uast:
                    cmd = self.recover_blocked_search(now, pose, cmd)
                if self.keep_target_clearance(now, pose, observed_at, observed_target, cmd):
                    owner = 'TARGET_CLEARANCE'
        if self.uast_path_visible and owner not in ('UAST_TRAJECTORY', 'UAST_GATE'):
            self.publish_uast_path(now, ())
        self.report_uast(owner)
        if self.previous_command is not None:
            last_time, last_speed = self.previous_command
            dt = limit((now - last_time).nanoseconds * 1e-9, 0.0, 0.15)
        else:
            last_speed, dt = 0.0, 0.05
        # Limit acceleration into flight, while passing stop requests directly
        # to Gazebo's inertial controller so it can apply braking immediately.
        if cmd.linear.x > max(0.0, last_speed):
            requested_speed = cmd.linear.x
            cmd.linear.x = min(requested_speed, max(0.0, last_speed) + 1.35 * dt)
            cmd.linear.y *= cmd.linear.x / requested_speed
        self.previous_command = (now, cmd.linear.x)
        self.publisher.publish(cmd)


def main():
    rclpy.init()
    node = FlightVelocity()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
