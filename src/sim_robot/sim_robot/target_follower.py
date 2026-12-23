"""Follow the office RGB-D target using Nav2's NavigateToPose action."""

from collections import deque
from math import atan2, ceil, cos, floor, hypot, isfinite, radians, sin
from pathlib import Path
from time import monotonic

import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point, PointStamped, PoseStamped, Twist, Vector3Stamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Bool, Header, String
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from .target_prediction import TargetPrediction
from .uast_search import UastSearch
from .target_clearance import DEFAULT_FOLLOW_DISTANCE, MIN_CENTER_DISTANCE


LANDING_OBSERVATION_TIMEOUT = 12.0
LANDING_AREA_TIMEOUT = 22.0
REACQUIRE_YAW_RATE = 1.80
REACQUIRE_YAW_GAIN = 3.1
TRACKING_LEAD = 0.58
SEARCH_MAX_SPEED = 1.60
SEARCH_TRAIL_AGE = 14.0
SEARCH_STALL_TIME = 4.6
SEARCH_SCAN_TIME = 5.0
PREDICTION_BRIDGE_AGE = 0.55
HOME_APPROACH_RADIUS = 1.30
IMAGE_EXIT_EDGE = .50
EXIT_SEARCH_WINDOW = .50


class TargetFollower(Node):
    def __init__(self):
        super().__init__('office_target_follower')
        self.follow_distance = self.declare_parameter('follow_distance', DEFAULT_FOLLOW_DISTANCE).value
        self.timeout = self.declare_parameter('target_timeout', 0.8).value
        self.search_on_loss = self.declare_parameter('search_on_loss', False).value
        self.use_uast = self.declare_parameter('use_uast', False).value
        self.mission = self.declare_parameter('mission', False).value
        self.search_bearing = radians(self.declare_parameter('search_bearing_deg', -80.0).value)
        self.land_after = self.declare_parameter('land_after_m', 30.0).value
        if not isfinite(self.follow_distance) or self.follow_distance < 0.6:
            raise ValueError('follow_distance must be at least 0.6 m')
        if self.search_on_loss:
            self.follow_distance = max(self.follow_distance, MIN_CENTER_DISTANCE + 0.08)
        if not isfinite(self.timeout) or self.timeout <= 0.0:
            raise ValueError('target_timeout must be positive')
        if not isfinite(self.search_bearing) or not isfinite(self.land_after) or self.land_after <= 0.0:
            raise ValueError('Mission bearing must be finite and mission distance must be positive')

        self.tf = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf, self)
        self.navigator = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.goal_updates = self.create_publisher(PoseStamped, '/office_demo/follow_goal', 10)
        self.search_goals = self.create_publisher(PoseStamped, '/office_demo/search_goal', 5)
        if self.use_uast:
            self.uast_goal = self.create_publisher(PoseStamped, '/office_demo/uast_goal', 1)
            self.uast_search = UastSearch()
            self.corridor_planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
            self.corridor_request_pending = False
            self.last_corridor_request = -float('inf')
            self.corridor = None
            self.image_bearings = deque(maxlen=5)
            self.image_last_stamp = None
            self.image_blank_since = None
            self.exit_search = None
            self.create_subscription(Vector3Stamped, '/office_demo/uast_image_target', self.observe_image_target, 5)
        self.predictions = self.create_publisher(PointStamped, '/office_demo/target_prediction', 5)
        self.virtual_targets = self.create_publisher(Marker, '/office_demo/virtual_target', 5)
        self.cmd_vel = self.create_publisher(Twist, '/cmd_vel', 10)
        retained = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.mission_status = self.create_publisher(String, '/office_demo/mission_state', retained)
        self.target_motion = self.create_publisher(Bool, '/office_demo/target_motion', 5)
        self.return_goal = self.create_publisher(PoseStamped, '/office_demo/return_goal', retained)
        self.landing_obstacle = self.create_publisher(PointCloud2, '/office_demo/landing_obstacle', 1)
        self.return_tree = str(Path(get_package_share_directory('sim_robot')) / 'config' / 'office_return.xml')
        self.create_subscription(PointStamped, '/office_demo/target_relative', self.observe_target, 10)
        if self.mission:
            self.create_subscription(PointStamped, '/office_demo/target_below', self.observe_below, 10)
            self.create_subscription(Bool, '/office_demo/target_landing_started', self.target_started_landing, 5)
        self.create_subscription(PointCloud2, '/points_fastlio', self.observe_lidar, qos_profile_sensor_data)
        self.create_subscription(Twist, '/office_demo/nav_cmd_vel', self.receive_command, 1)
        self.create_subscription(Bool, '/office_demo/gate_active', self.update_gate_status,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        if self.search_on_loss:
            self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self.update_costmap, retained)

        self.targets = deque(maxlen=8)
        self.below_targets = deque(maxlen=6)
        self.target_trail = deque(maxlen=72)
        self.latest_trail_point = None
        self.costmap = None
        self.last_track_goal = None
        self.failed_track_goal = None
        self.search_route = None
        self.search_failures = 0
        self.search_action = False
        self.search_progress = None
        self.search_scan_started = None
        self.target_motion_estimate = TargetPrediction()
        self.last_target = None
        self.lidar = None
        self.command = (Twist(), 0.0)
        self.goal_handle = None
        self.sending_goal = False
        self.cancel_requested = False
        self.gate_active = False
        self.last_goal_stamp = 0
        self.next_request = 0.0
        self.phase = None
        self.home = None
        self.search_started = None
        self.last_position = None
        self.tracked_distance = 0.0
        self.breadcrumbs = []
        self.return_points = deque()
        self.return_failures = 0
        self.return_action = False
        self.return_direct = False
        self.home_hold_since = None
        self.landing_command_at = None
        self.landing_requested_at = None
        self.landing_samples = deque(maxlen=30)
        self.landing_camera = None
        self.landing_result_at = None
        self.landed_target = None
        self.next_motion_update = 0.0
        if self.mission or self.use_uast:
            self.set_phase('SEARCHING')
        self.timer_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.create_timer(.05 if self.use_uast else .10, self.update, clock=self.timer_clock)

    def observe_image_target(self, message):
        stamp = Time.from_msg(message.header.stamp).nanoseconds * 1e-9
        if self.image_last_stamp is not None and stamp < self.image_last_stamp - .8:
            self.image_bearings.clear()
            self.image_blank_since = self.exit_search = None
        self.image_last_stamp = stamp
        if message.vector.z > 0.0:
            self.image_bearings.append((message.header.stamp, stamp, message.vector.x, message.vector.z))
            self.image_blank_since = None
        elif self.image_blank_since is None:
            self.image_blank_since = stamp

    def image_tracking_lost(self, sim_time):
        if (not self.image_bearings or self.image_blank_since is None or self.image_last_stamp is None
                or not -.1 <= sim_time - self.image_last_stamp <= .42):
            return False
        blank_for = self.image_last_stamp - self.image_blank_since
        bearing = self.image_bearings[-1][2]
        return (abs(bearing) >= IMAGE_EXIT_EDGE and blank_for >= .14) or blank_for >= .26

    def live_image_bearing(self, sim_time, fallback_yaw):
        if not self.image_bearings:
            return None
        stamp, seen_at, bearing, confidence = self.image_bearings[-1]
        if confidence < .66 or not -.10 <= sim_time - seen_at <= .35:
            return None
        if self.image_blank_since is not None and sim_time - seen_at > .18:
            return None
        return self.image_heading_at(stamp, fallback_yaw) + bearing, bearing

    def exit_search_heading(self, pose, predicted, sim_time):
        position, yaw = pose
        fallback = predicted if predicted is not None else self.last_target
        heading = atan2(fallback.y - position.y, fallback.x - position.x)
        if not self.image_bearings:
            return heading
        stamp, seen_at, bearing, _ = self.image_bearings[-1]
        if not -.1 <= sim_time - seen_at <= .65:
            return heading
        if abs(bearing) < IMAGE_EXIT_EDGE:
            return heading
        # The final image edge supplies the side even when depth is already missing.
        optical_heading = self.image_heading_at(stamp, yaw) + bearing
        return optical_heading + (.28 if bearing > 0.0 else -.28)

    def image_heading_at(self, stamp, fallback):
        try:
            tf = self.tf.lookup_transform('odom', 'base_link', Time.from_msg(stamp))
        except TransformException:
            return fallback
        q = tf.transform.rotation
        return atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))

    def observe_target(self, msg):
        if msg.header.frame_id == 'base_link' and all(
            isfinite(v) for v in (msg.point.x, msg.point.y, msg.point.z)
        ) and msg.point.x > 0.0:
            self.targets.append((msg, monotonic()))

    def observe_below(self, msg):
        point = msg.point
        if (msg.header.frame_id == 'base_link' and point.z < -0.12
                and all(isfinite(value) for value in (point.x, point.y, point.z))):
            self.below_targets.append((msg, monotonic()))

    def observe_lidar(self, msg):
        if msg.width > 0:
            self.lidar = (msg, monotonic())

    def receive_command(self, msg):
        if self.goal_handle is not None and not self.cancel_requested:
            self.command = (msg, monotonic())

    def update_gate_status(self, message):
        # The flight node owns motion through the gate. Keep feeding Nav2
        # so its updated route is ready as soon as the flight node releases it.
        self.gate_active = message.data

    def update_costmap(self, message):
        if message.header.frame_id == 'odom' and message.info.resolution > 0.0:
            self.costmap = message

    @staticmethod
    def current(stamp, receipt, now, sim_now, timeout):
        age = (sim_now - Time.from_msg(stamp).nanoseconds) * 1e-9
        return -0.1 <= age <= timeout and now - receipt <= timeout

    def robot_pose(self, now, sim_now):
        if self.lidar is None or not self.current(self.lidar[0].header.stamp, self.lidar[1], now, sim_now, 1.0):
            return None

        try:
            robot_tf = self.tf.lookup_transform('odom', 'base_link', Time())
        except TransformException:
            return None
        if not self.current(robot_tf.header.stamp, now, now, sim_now, 0.5):
            return None
        heading = robot_tf.transform.rotation
        yaw = atan2(2 * (heading.w * heading.z + heading.x * heading.y),
                    1 - 2 * (heading.y * heading.y + heading.z * heading.z))
        return robot_tf.transform.translation, yaw

    @staticmethod
    def yaw_rate(error, max_rate=0.55, gain=1.5):
        return max(-max_rate, min(max_rate, gain * atan2(sin(error), cos(error))))

    def set_phase(self, phase):
        if phase != self.phase:
            self.phase = phase
            self.mission_status.publish(String(data=phase))
            self.get_logger().info(f'Mission: {phase}')

    def publish_motion(self, moving, sim_time):
        if sim_time >= self.next_motion_update:
            self.target_motion.publish(Bool(data=moving))
            self.next_motion_update = sim_time + 0.5

    def predicted_bearing(self, pose, estimate):
        position, robot_yaw = pose
        dx, dy = estimate.x - position.x, estimate.y - position.y
        if hypot(dx, dy) > 0.65:
            return atan2(dy, dx) - robot_yaw
        vx, vy = self.target_motion_estimate.velocity[:2]
        if (hypot(vx, vy) > 0.30 and
                self.target_motion_estimate.passing_close(position.x, position.y)):
            return atan2(vy, vx) - robot_yaw
        return None

    def search_velocity(self, now, pose, bearing):
        if not self.search_on_loss or pose is None or self.last_target is None:
            return 0.0
        if self.search_scan_started is None:
            self.search_scan_started = now
        elapsed = now - self.search_scan_started
        if elapsed > SEARCH_SCAN_TIME:
            return 0.0
        if bearing is not None:
            return self.yaw_rate(bearing, max_rate=REACQUIRE_YAW_RATE, gain=REACQUIRE_YAW_GAIN)
        position, robot_yaw = pose
        dx, dy = self.last_target.x - position.x, self.last_target.y - position.y
        if hypot(dx, dy) < 0.55 and len(self.target_trail) >= 2:
            _, x, y = self.target_trail[-2]
            dx, dy = self.last_target.x - x, self.last_target.y - y
        sweep = 0.85 * sin(2.0 * elapsed)
        return self.yaw_rate(atan2(dy, dx) + sweep - robot_yaw, max_rate=1.40, gain=2.6)

    def fresh_target(self, now, sim_now):
        # The most recent camera frame can arrive before its matching odometry TF.
        for target, received_at in reversed(self.targets):
            if not self.current(target.header.stamp, received_at, now, sim_now, self.timeout):
                continue
            try:
                observed_tf = self.tf.lookup_transform('odom', 'base_link', Time.from_msg(target.header.stamp))
            except TransformException:
                continue
            target_odom = do_transform_point(target, observed_tf).point
            observed_at = Time.from_msg(target.header.stamp).nanoseconds * 1e-9
            self.target_motion_estimate.observe(observed_at, target_odom)
            x, y = target_odom.x, target_odom.y
            if self.latest_trail_point is not None and observed_at < self.latest_trail_point[0] - 0.8:
                self.target_trail.clear()
                self.latest_trail_point = None
                self.search_route = None
                self.search_progress = None
                self.search_scan_started = None
            if self.latest_trail_point is None or observed_at > self.latest_trail_point[0]:
                self.latest_trail_point = (observed_at, x, y)
                if not self.target_trail or hypot(x - self.target_trail[-1][1],
                                                  y - self.target_trail[-1][2]) >= 0.30:
                    self.target_trail.append(self.latest_trail_point)
            self.last_target = target_odom
            return target, target_odom
        return None

    def calculate_goal(self, pose, observation):
        position, robot_yaw = pose
        target, target_odom = observation
        stand_off = self.follow_distance
        dx = target_odom.x - position.x
        dy = target_odom.y - position.y
        distance = hypot(dx, dy)
        yaw = atan2(dy, dx)
        bearing = atan2(sin(yaw - robot_yaw), cos(yaw - robot_yaw))

        # Hysteresis keeps measurement noise from repeatedly starting navigation.
        active = self.goal_handle is not None or self.sending_goal
        position_margin = 0.06 if active else 0.14
        heading_margin = 0.10 if active else 0.20
        if distance <= stand_off + position_margin and abs(bearing) <= heading_margin:
            return None

        travel = max(0.0, distance - stand_off)
        goal = PoseStamped()
        goal.header.frame_id = 'odom'
        goal.header.stamp = target.header.stamp
        x = position.x + travel * cos(yaw)
        y = position.y + travel * sin(yaw)
        if travel > 0.15:
            x, y = self.approach_position(position, target_odom, yaw, x, y)
        goal.pose.position.x = x
        goal.pose.position.y = y
        if hypot(target_odom.x - x, target_odom.y - y) > 0.15:
            yaw = atan2(target_odom.y - y, target_odom.x - x)
        goal.pose.orientation.z = sin(yaw / 2.0)
        goal.pose.orientation.w = cos(yaw / 2.0)
        return goal, distance, bearing

    def approach_position(self, position, target, yaw, ideal_x, ideal_y):
        grid = self.costmap
        if grid is None:
            return ideal_x, ideal_y
        age = (self.get_clock().now() - Time.from_msg(grid.header.stamp)).nanoseconds
        if not -100_000_000 <= age <= 2_000_000_000:
            return ideal_x, ideal_y
        origin = grid.info.origin.position
        resolution, width, height = grid.info.resolution, grid.info.width, grid.info.height

        def cost_at(x, y):
            col, row = floor((x - origin.x) / resolution), floor((y - origin.y) / resolution)
            if 0 <= col < width and 0 <= row < height:
                return grid.data[row * width + col]
            return -1

        cost = cost_at(ideal_x, ideal_y)
        failed = self.failed_track_goal
        if 0 <= cost < 72 and (failed is None or hypot(ideal_x - failed[0], ideal_y - failed[1]) > 0.30):
            return ideal_x, ideal_y
        candidates = []
        for stand_off in (self.follow_distance, self.follow_distance + 0.35, self.follow_distance + 0.70):
            for offset in (0.0, -0.28, 0.28, -0.55, 0.55, -0.83, 0.83):
                x = target.x - stand_off * cos(yaw + offset)
                y = target.y - stand_off * sin(yaw + offset)
                if failed is not None and hypot(x - failed[0], y - failed[1]) < 0.30:
                    continue
                cost = cost_at(x, y)
                if 0 <= cost < 72 and hypot(x - position.x, y - position.y) > 0.24:
                    rank = hypot(x - ideal_x, y - ideal_y) + 0.016 * cost
                    candidates.append((rank, x, y))
        return min(candidates)[1:] if candidates else (ideal_x, ideal_y)

    def begin_return(self):
        self.return_points = deque([self.home[:2]])
        self.return_direct = True
        self.return_failures = 0
        self.set_phase('RETURNING')
        self.get_logger().info('Planning directly to takeoff using the current costmap')
        self.stop()

    def update_return(self, pose, now):
        self.mark_landing_obstacle()
        if self.gate_active:
            return
        position, yaw = pose
        home_distance = hypot(position.x - self.home[0], position.y - self.home[1])
        if home_distance < HOME_APPROACH_RADIUS or self.home_hold_since is not None:
            sim_time = self.get_clock().now().nanoseconds * 1e-9
            if home_distance < .16:
                if self.home_hold_since is None:
                    self.home_hold_since = sim_time
                self.stop()
                if sim_time - self.home_hold_since >= .60:
                    self.set_phase('HOME')
                return
            self.home_hold_since = None
            heading = atan2(self.home[1] - position.y, self.home[0] - position.x) - yaw
            bearing = atan2(sin(heading), cos(heading))
            speed = min(.48, .8 * home_distance) * max(0.0, cos(bearing)) if abs(bearing) < .70 else 0.0
            self.stop(self.yaw_rate(bearing, max_rate=.85, gain=1.8), forward=speed)
            return
        if self.return_direct and self.return_failures >= 2 and self.breadcrumbs:
            self.return_points = deque(reversed(self.breadcrumbs))
            self.return_points.append(self.home[:2])
            self.return_direct = False
            self.return_failures = 0
            self.get_logger().info('Direct return blocked, replanning through an observed waypoint')
            self.stop()
            return
        if not self.return_points or self.return_failures >= 4:
            self.stop()
            self.set_phase('RETURN_BLOCKED')
            return
        x, y = self.return_points[0]
        if len(self.return_points) > 1 and (
                hypot(position.x - x, position.y - y) < 0.44 or self.return_failures >= 2):
            if self.return_failures >= 2:
                self.get_logger().info(f'Replanning return past blocked waypoint ({x:.2f}, {y:.2f})')
            self.return_points.popleft()
            self.return_failures = 0
            self.stop()
            return
        yaw = atan2(y - position.y, x - position.x)
        goal = PoseStamped()
        goal.header.frame_id = 'odom'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = x, y
        goal.pose.orientation.z = sin(yaw / 2.0)
        goal.pose.orientation.w = cos(yaw / 2.0)
        self.return_goal.publish(goal)
        self.request_goal(goal, now, returning=True)
        command, received = self.command
        if self.goal_handle is not None and not self.cancel_requested and now - received <= 0.3:
            self.cmd_vel.publish(command)
        else:
            self.cmd_vel.publish(Twist())

    def fresh_below_target(self, now, sim_now):
        for target, received_at in reversed(self.below_targets):
            if not self.current(target.header.stamp, received_at, now, sim_now, 0.44):
                continue
            try:
                observed_tf = self.tf.lookup_transform('odom', 'base_link', Time.from_msg(target.header.stamp))
            except TransformException:
                continue
            return target, do_transform_point(target, observed_tf).point
        return None

    def observe_touchdown(self, observation, camera):
        if observation is None:
            return False
        if camera != self.landing_camera:
            self.landing_samples.clear()
            self.landing_camera = camera
        message, point = observation
        observed_at = Time.from_msg(message.header.stamp).nanoseconds * 1e-9
        if not 0.08 <= point.z <= 0.207:
            self.landing_samples.clear()
            return False
        if self.landing_samples:
            last_time, _ = self.landing_samples[-1]
            if observed_at == last_time:
                return False
            first_time, first = self.landing_samples[0]
            if (observed_at - last_time > 0.55 or observed_at - first_time > 1.7
                    or hypot(first.x - point.x, first.y - point.y) > 0.10 or abs(first.z - point.z) > 0.037):
                self.landing_samples.clear()
        self.landing_samples.append((observed_at, point))
        return len(self.landing_samples) >= 4 and observed_at - self.landing_samples[0][0] >= 0.72

    def mark_landing_obstacle(self):
        site = self.landed_target
        if site is None:
            return
        header = Header(stamp=self.get_clock().now().to_msg(), frame_id='odom')
        points = [(site.x + .05 * ix, site.y + .05 * iy, .55)
                  for ix in range(-8, 9) for iy in range(-8, 9) if ix * ix + iy * iy <= 64]
        self.landing_obstacle.publish(create_cloud_xyz32(header, points))

    def target_started_landing(self, message):
        if (message.data and self.landing_command_at is not None and self.landing_requested_at is None
                and self.phase in ('TRACKING', 'REACQUIRING')):
            self.landing_requested_at = self.get_clock().now().nanoseconds * 1e-9
            self.set_phase('TARGET_LANDING')
            self.stop()

    def update_mission(self, pose, observation, below, in_view, now, sim_time):
        position, yaw = pose
        xy = (position.x, position.y)
        if self.home is None:
            self.home = (*xy, yaw)
            self.search_started = sim_time
            self.last_position = xy
        if self.phase == 'RETURNING':
            self.update_return(pose, now)
            return False
        if self.phase in ('HOME', 'RETURN_BLOCKED'):
            self.cmd_vel.publish(Twist())
            return False
        if self.phase in ('LANDING_CONFIRMED', 'LANDING_UNCONFIRMED'):
            self.mark_landing_obstacle()
            if not self.gate_active:
                if sim_time - self.landing_result_at >= 0.8:
                    self.begin_return()
                else:
                    self.stop()
            return False

        if self.phase == 'SEARCHING':
            if in_view or (observation is not None and not self.use_uast):
                self.set_phase('TRACKING')
            elif sim_time - self.search_started >= 24.0:
                self.begin_return()
                return False
            elif self.use_uast:
                return True
            else:
                elapsed = sim_time - self.search_started
                sweep = 0.90 * sin(0.85 * max(0.0, elapsed - 5.0))
                self.stop(self.yaw_rate(self.home[2] + self.search_bearing + sweep - yaw,
                                        max_rate=0.74, gain=1.8))
                return False

        step = hypot(xy[0] - self.last_position[0], xy[1] - self.last_position[1])
        self.last_position = xy
        previous = self.breadcrumbs[-1] if self.breadcrumbs else self.home[:2]
        if hypot(xy[0] - previous[0], xy[1] - previous[1]) >= 1.55:
            self.breadcrumbs.append(xy)
        if observation is not None and step < 0.45:
            self.tracked_distance += step

        if (self.landing_command_at is None and not self.gate_active
                and in_view and self.tracked_distance >= self.land_after):
            self.landing_command_at = sim_time
            self.next_motion_update = 0.0
            self.get_logger().info(f'Target landing requested after {self.tracked_distance:.2f} m of tracking')
        self.publish_motion(self.landing_command_at is None, sim_time)
        if (self.landing_command_at is not None and self.landing_requested_at is None
                and sim_time - self.landing_command_at >= LANDING_AREA_TIMEOUT):
            self.landing_result_at = sim_time
            self.set_phase('LANDING_UNCONFIRMED')
            self.get_logger().warning('Target did not report starting its landing before timeout; returning home')
            self.stop()
            return False
        if self.landing_requested_at is not None:
            # Prefer the forward view. The belly camera can assist only if it already sees the target.
            camera = 'forward' if observation is not None else 'downward'
            landing_observation = observation if observation is not None else below
            confirmed = self.observe_touchdown(landing_observation, camera)
            if confirmed and not self.gate_active:
                self.landing_result_at = sim_time
                self.set_phase('LANDING_CONFIRMED')
                self.landed_target = landing_observation[1]
                height = self.landed_target.z
                self.mark_landing_obstacle()
                self.get_logger().info(f'RGB-D touchdown confirmed at observed height {height:.3f} m ({camera} camera)')
                self.stop()
                return False
            if sim_time - self.landing_requested_at >= LANDING_OBSERVATION_TIMEOUT:
                self.landing_result_at = sim_time
                self.set_phase('LANDING_UNCONFIRMED')
                self.get_logger().warning('No visual touchdown confirmation before timeout; returning home')
                self.stop()
                return False
            self.set_phase('TARGET_LANDING' if landing_observation is not None else 'WAITING_FOR_LANDING_VIEW')
            site = observation[1] if observation is not None else self.last_target
            error = self.predicted_bearing(pose, site) if site is not None else None
            self.stop(self.yaw_rate(error, max_rate=.65) if error is not None else 0.0)
            return False
        if not in_view:
            self.set_phase('REACQUIRING')
        else:
            self.set_phase('TRACKING')
        return True

    def update(self):
        now = monotonic()
        sim_now = self.get_clock().now().nanoseconds
        pose = self.robot_pose(now, sim_now)
        if pose is None:
            self.cmd_vel.publish(Twist())
            return
        observation = self.fresh_target(now, sim_now)
        sim_time = sim_now * 1e-9
        image_lost = self.use_uast and self.image_tracking_lost(sim_time)
        recent_image = self.use_uast and self.image_bearings and self.image_blank_since is None and (
            -.10 <= sim_time - self.image_bearings[-1][1] <= .42)
        in_view = observation is not None and self.current(
            observation[0].header.stamp, now, now, sim_now, .42 if recent_image else .28) and not image_lost
        can_follow = True
        if self.mission:
            below = self.fresh_below_target(now, sim_now) if self.landing_requested_at is not None else None
            can_follow = self.update_mission(pose, observation, below, in_view, now, sim_now * 1e-9)
        predicted = None
        if self.search_on_loss and self.landing_requested_at is None:
            estimate = self.target_motion_estimate.estimate(sim_now * 1e-9, lead=TRACKING_LEAD if in_view else 0.32)
            if estimate is not None:
                predicted = Point(x=float(estimate[0]), y=float(estimate[1]), z=float(estimate[2]))
        if not in_view and predicted is not None:
            self.publish_virtual_target(predicted)
        if not can_follow:
            return
        if self.use_uast:
            self.update_uast(pose, observation if in_view else None, predicted, sim_now)
            return
        bearing = self.predicted_bearing(pose, predicted) if predicted is not None else None
        if (bearing is None and self.last_target is not None and self.latest_trail_point is not None
                and 0 <= sim_now * 1e-9 - self.latest_trail_point[0] <= 1.8):
            bearing = self.predicted_bearing(pose, self.last_target)
        if not in_view:
            if self.search_on_loss:
                position = pose[0]
                close_pass = predicted is not None and self.target_motion_estimate.passing_close(
                    position.x, position.y)
                if close_pass and bearing is None:
                    if not self.gate_active:
                        self.stop()
                    return
                if not close_pass and self.follow_search_route(pose, now, bearing):
                    return
                if not close_pass and self.follow_short_prediction(pose, observation, predicted, bearing, now, sim_now):
                    return
            if self.gate_active:
                return
            self.stop(self.search_velocity(now, pose, bearing))
            return

        self.search_route = None
        self.search_failures = 0
        self.search_action = False
        self.search_progress = None
        self.search_scan_started = None
        position, robot_yaw = pose
        measured = observation[1]
        yaw_error = atan2(measured.y - position.y, measured.x - position.x) - robot_yaw
        gaze_error = atan2(sin(yaw_error), cos(yaw_error))
        if self.search_on_loss and self.target_motion_estimate.passing_close(position.x, position.y):
            if not self.gate_active:
                self.stop(self.search_velocity(now, pose, bearing) if bearing is not None else 0.0)
            return
        if predicted is not None:
            self.publish_prediction(predicted)
            observation = observation[0], predicted
        follow = self.calculate_goal(pose, observation)
        if follow is None:
            if not self.gate_active:
                self.cmd_vel.publish(Twist())
            return

        goal, distance, _ = follow
        if self.cancel_requested:
            self.cmd_vel.publish(Twist())
            return
        stamp = Time.from_msg(goal.header.stamp).nanoseconds
        if stamp != self.last_goal_stamp:
            goal.header.stamp = self.get_clock().now().to_msg()
            self.goal_updates.publish(goal)
            self.last_goal_stamp = stamp
            self.last_track_goal = (goal.pose.position.x, goal.pose.position.y)

        # A zero seed timestamp lets GoalUpdater accept the first measured update.
        seed = PoseStamped(pose=goal.pose)
        seed.header.frame_id = goal.header.frame_id
        self.request_goal(seed, now)

        if self.search_on_loss and abs(gaze_error) > 0.43:
            self.look_toward(gaze_error, now, allow_forward=hypot(
                measured.x - position.x, measured.y - position.y) > self.follow_distance)
            return

        command, received_at = self.command
        output = Twist()
        if self.goal_handle is not None and now - received_at <= 0.3:
            # Allow Nav2 to turn toward the target when already within following distance.
            output.angular.z = command.angular.z
            if (self.search_on_loss and abs(gaze_error) > 0.20
                    and command.angular.z * gaze_error < 0.0):
                output.angular.z = self.yaw_rate(gaze_error, max_rate=REACQUIRE_YAW_RATE, gain=2.2)
            measured_distance = hypot(measured.x - position.x, measured.y - position.y)
            if min(distance, measured_distance) >= self.follow_distance - 0.12:
                output.linear.x = command.linear.x
        self.cmd_vel.publish(output)

    def corridor_clear(self, x, y, goal_x, goal_y):
        grid = self.costmap
        origin = grid.info.origin.position
        resolution, width, height = grid.info.resolution, grid.info.width, grid.info.height
        samples = max(1, ceil(hypot(goal_x - x, goal_y - y) / (2 * resolution)))
        for i in range(1, samples + 1):
            col = floor((x + i * (goal_x - x) / samples - origin.x) / resolution)
            row = floor((y + i * (goal_y - y) / samples - origin.y) / resolution)
            if not (0 <= col < width and 0 <= row < height and 0 <= grid.data[row * width + col] <= 68):
                return False
        return True

    def guide_uast(self, position, x, y, gaze, *, hold_until_path, max_gaze_offset=.32):
        now = self.get_clock().now()
        if (self.costmap is None or not self.corridor_planner.server_is_ready()
                or not -100_000_000 <= (now - Time.from_msg(self.costmap.header.stamp)).nanoseconds <= 2_000_000_000
                or hypot(x - position.x, y - position.y) < .45
                or self.corridor_clear(position.x, position.y, x, y)):
            return x, y, gaze
        sim_time = now.nanoseconds * 1e-9
        if not self.corridor_request_pending and sim_time - self.last_corridor_request > .45:
            goal = PoseStamped()
            goal.header.frame_id = 'odom'
            goal.header.stamp = now.to_msg()
            goal.pose.position.x, goal.pose.position.y = x, y
            goal.pose.orientation.w = 1.0
            self.corridor_request_pending = True
            self.last_corridor_request = sim_time
            request = ComputePathToPose.Goal(goal=goal, planner_id='GridBased')
            self.corridor_planner.send_goal_async(request).add_done_callback(
                lambda future: self.corridor_response(future, sim_time, x, y))
        if self.corridor is not None:
            when, goal_x, goal_y, path = self.corridor
            if 0 <= sim_time - when < 2.0 and hypot(x - goal_x, y - goal_y) < 1.25:
                points = [p.pose.position for p in path.poses]
                start = min(range(len(points)), key=lambda i: hypot(points[i].x - position.x, points[i].y - position.y))
                nearby = [p for p in points[start:] if .27 < hypot(p.x - position.x, p.y - position.y) < 1.50]
                visible = [p for p in nearby if self.corridor_clear(position.x, position.y, p.x, p.y)]
                if visible:
                    guide = visible[-1]
                    heading = atan2(guide.y - position.y, guide.x - position.x)
                    difference = atan2(sin(gaze - heading), cos(gaze - heading))
                    return guide.x, guide.y, heading + max(-max_gaze_offset, min(max_gaze_offset, difference))
        return (position.x, position.y, gaze) if hold_until_path else (x, y, gaze)

    def extrapolated_search_target(self, trail, sim_time, search_elapsed):
        _, seen_x, seen_y = trail[-1]
        velocity = self.target_motion_estimate.last_heading_velocity(sim_time, max_age=10.0)
        vx, vy = (float(velocity[0]), float(velocity[1])) if velocity is not None else (0.0, 0.0)
        if hypot(vx, vy) < .22 and len(trail) >= 2:
            t0, x0, y0 = trail[-2]
            t1, x1, y1 = trail[-1]
            dt = t1 - t0
            if .05 < dt < 5.0:
                vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
        speed = hypot(vx, vy)
        if speed < .22:
            return (seen_x, seen_y), None
        base_heading = atan2(vy, vx)
        if search_elapsed < .75:
            return (seen_x, seen_y), base_heading
        grid = self.costmap
        max_reach = min(3.6, .8 + .65 * search_elapsed)
        if grid is None:
            return (seen_x + min(1.8, max_reach) * cos(base_heading),
                    seen_y + min(1.8, max_reach) * sin(base_heading)), base_heading
        origin = grid.info.origin.position
        resolution, width, height = grid.info.resolution, grid.info.width, grid.info.height

        def cell_free(px, py):
            col, row = floor((px - origin.x) / resolution), floor((py - origin.y) / resolution)
            if 0 <= col < width and 0 <= row < height:
                cost = grid.data[row * width + col]
                return 0 <= cost < 68
            return False

        best_point = (seen_x, seen_y)
        best_dist = 0.0
        best_heading = base_heading
        for offset in (0.0, .55, -.55, 1.05, -1.05):
            heading = base_heading + offset
            step_x, step_y = cos(heading), sin(heading)
            last_free = None
            dist = .40
            while dist <= max_reach:
                px, py = seen_x + dist * step_x, seen_y + dist * step_y
                if not cell_free(px, py):
                    break
                last_free = (px, py)
                dist += .40
            if last_free is not None and dist - .40 > best_dist + (.45 if offset != 0.0 else 0.0):
                best_dist = dist - .40
                best_point = last_free
                best_heading = heading
                if offset == 0.0 and best_dist >= 1.6:
                    break
        return best_point, best_heading

    def corridor_response(self, future, stamp, x, y):
        handle = future.result()
        if handle.accepted:
            handle.get_result_async().add_done_callback(lambda f: self.corridor_result(f, stamp, x, y))
        else:
            self.corridor_request_pending = False

    def corridor_result(self, future, stamp, x, y):
        self.corridor_request_pending = False
        response = future.result()
        if response.status == GoalStatus.STATUS_SUCCEEDED and response.result.path.poses:
            self.corridor = stamp, x, y, response.result.path

    def update_uast(self, pose, observation, predicted, sim_now):
        position, yaw = pose
        sim_time = sim_now * 1e-9
        goal = PoseStamped()
        goal.header.frame_id = 'odom'
        goal.header.stamp = self.get_clock().now().to_msg()
        height = position.z
        if observation is not None:
            self.uast_search.reset()
            self.exit_search = None
            self.set_phase('TRACKING')
            measured = observation[1]
            aim = predicted if predicted is not None else measured
            self.publish_prediction(aim)
            distance = hypot(aim.x - position.x, aim.y - position.y)
            heading = atan2(aim.y - position.y, aim.x - position.x)
            stand_off = self.follow_distance
            advance = max(0.0, distance - stand_off)
            x = position.x + advance * cos(heading)
            y = position.y + advance * sin(heading)
            gaze_est = self.target_motion_estimate.estimate(sim_time, lead=.25)
            gaze_target = gaze_est if gaze_est is not None else (measured.x, measured.y, measured.z)
            gaze = atan2(gaze_target[1] - position.y, gaze_target[0] - position.x)
            x, y, guided_gaze = self.guide_uast(
                position, x, y, gaze, hold_until_path=False, max_gaze_offset=.58)
            gaze = guided_gaze
            if self.image_bearings and self.image_blank_since is None:
                stamp, seen_at, bearing, _ = self.image_bearings[-1]
                if -.10 <= sim_time - seen_at <= .38 and abs(bearing) >= .36:
                    gaze = self.image_heading_at(stamp, yaw) + bearing + (.15 if bearing > 0.0 else -.15)
            height = max(.48, min(1.12, aim.z - .20))
        else:
            image_hint = self.live_image_bearing(sim_time, yaw)
            if image_hint is not None and self.last_target is not None:
                self.uast_search.reset()
                self.exit_search = None
                self.set_phase('REACQUIRING')
                target_yaw, bearing = image_hint
                gaze = target_yaw + (.12 if bearing > .30 else -.12 if bearing < -.30 else 0.0)
                chase_dist = max(self.follow_distance + .80,
                                 min(4.5, hypot(self.last_target.x - position.x, self.last_target.y - position.y)))
                advance = max(0.0, chase_dist - self.follow_distance)
                x = position.x + advance * cos(target_yaw)
                y = position.y + advance * sin(target_yaw)
                x, y, gaze = self.guide_uast(
                    position, x, y, gaze, hold_until_path=False, max_gaze_offset=.58)
                height = max(.48, min(1.12, self.last_target.z - .20))
            else:
                if self.last_target is None:
                    if self.home is None:
                        self.home = (position.x, position.y, yaw)
                    bearing = self.home[2] + (self.search_bearing if self.mission else 0.0)
                else:
                    self.set_phase('REACQUIRING')
                    if self.exit_search is None:
                        bearing = self.exit_search_heading(pose, predicted, sim_time)
                        self.exit_search = (sim_time, bearing)
                        turn = atan2(sin(bearing - yaw), cos(bearing - yaw))
                        self.get_logger().info(f'UAST immediate exit search: {turn:+.2f} rad at {sim_time:.3f} s')
                    started, bearing = self.exit_search
                    if sim_time - started < EXIT_SEARCH_WINDOW:
                        turn = atan2(sin(bearing - yaw), cos(bearing - yaw))
                        fallback = predicted if predicted is not None else self.last_target
                        dist = hypot(fallback.x - position.x, fallback.y - position.y)
                        if abs(turn) < .75 and dist > self.follow_distance + .35:
                            advance = max(0.0, dist - self.follow_distance)
                            heading = atan2(fallback.y - position.y, fallback.x - position.x)
                            gx = position.x + advance * cos(heading)
                            gy = position.y + advance * sin(heading)
                            gx, gy, bearing = self.guide_uast(
                                position, gx, gy, bearing, hold_until_path=False, max_gaze_offset=.58)
                            goal.pose.position = Point(x=gx, y=gy, z=max(.48, min(1.12, fallback.z - .20)))
                        else:
                            goal.pose.position = Point(x=position.x, y=position.y, z=position.z)
                        goal.pose.orientation.z, goal.pose.orientation.w = sin(bearing / 2), cos(bearing / 2)
                        self.uast_goal.publish(goal)
                        return
                scan, received = self.lidar
                if not self.current(scan.header.stamp, received, monotonic(), sim_now, .42):
                    scan = None
                trail = [point for point in self.target_trail if 0 <= sim_time - point[0] <= SEARCH_TRAIL_AGE]
                focus, preferred_heading = (None, None)
                if trail and self.exit_search is not None:
                    focus, preferred_heading = self.extrapolated_search_target(
                        trail, sim_time, sim_time - self.exit_search[0])
                (x, y, height), gaze = self.uast_search.update(
                    sim_time, position, yaw, bearing, trail, scan,
                    initial=self.last_target is None, focus=focus, preferred_heading=preferred_heading)
                if focus is not None and .45 < hypot(focus[0] - position.x, focus[1] - position.y) < 12.0:
                    turn = preferred_heading if preferred_heading is not None else atan2(
                        focus[1] - position.y, focus[0] - position.x)
                    guide_x, guide_y, heading = self.guide_uast(
                        position, focus[0], focus[1], turn, hold_until_path=True, max_gaze_offset=.42)
                    if hypot(guide_x - position.x, guide_y - position.y) > .05:
                        x, y, gaze = guide_x, guide_y, heading
        goal.pose.position = Point(x=x, y=y, z=height)
        goal.pose.orientation.z, goal.pose.orientation.w = sin(gaze / 2), cos(gaze / 2)
        self.uast_goal.publish(goal)
        if observation is None:
            self.search_goals.publish(goal)
        else:
            self.goal_updates.publish(goal)

    def look_toward(self, error, now, *, allow_forward):
        output = Twist()
        output.angular.z = self.yaw_rate(error, max_rate=REACQUIRE_YAW_RATE, gain=REACQUIRE_YAW_GAIN)
        command, received_at = self.command
        # A small visibility correction can ride on the planned forward motion.
        if (allow_forward and abs(error) < 1.05 and self.goal_handle is not None
                and not self.cancel_requested and now - received_at <= 0.3
                and (abs(command.angular.z) < 0.20 or command.angular.z * error > 0.0)):
            output.linear.x = max(0.0, min(command.linear.x, 1.22 * cos(error)))
        self.cmd_vel.publish(output)

    def follow_short_prediction(self, pose, observation, predicted, bearing, now, sim_now):
        if (observation is None or predicted is None or bearing is None
                or not self.current(observation[0].header.stamp, now, now, sim_now, PREDICTION_BRIDGE_AGE)):
            return False
        position, _ = pose
        heading = atan2(sin(bearing), cos(bearing))
        command, received = self.command
        if (abs(heading) > 0.72 or hypot(predicted.x - position.x, predicted.y - position.y) < self.follow_distance + 0.12
                or self.goal_handle is None or self.cancel_requested or now - received > 0.3
                or command.linear.x <= 0.12):
            return False
        output = Twist()
        output.linear.x = min(command.linear.x, 1.15)
        gaze = self.yaw_rate(heading, max_rate=REACQUIRE_YAW_RATE, gain=2.0)
        output.angular.z = command.angular.z + max(-0.27, min(0.27, gaze - command.angular.z))
        self.cmd_vel.publish(output)
        return True

    def follow_search_route(self, pose, now, bearing):
        position, robot_yaw = pose
        sim_time = self.get_clock().now().nanoseconds * 1e-9
        if self.search_route is None:
            trail = [point for point in self.target_trail if 0 <= sim_time - point[0] <= SEARCH_TRAIL_AGE]
            latest = self.latest_trail_point
            if latest is not None and 0 <= sim_time - latest[0] <= SEARCH_TRAIL_AGE:
                if trail and hypot(latest[1] - trail[-1][1], latest[2] - trail[-1][2]) < 0.12:
                    trail[-1] = latest
                else:
                    trail.append(latest)
            if not trail:
                return False
            start = min(range(len(trail)), key=lambda i: (
                hypot(position.x - trail[i][1], position.y - trail[i][2])
                + 0.13 * (trail[-1][0] - trail[i][0])))
            self.search_route = deque(trail[start:])
            self.search_progress = (sim_time, position.x, position.y)
        if not self.search_route:
            return False
        last_move, last_x, last_y = self.search_progress
        if hypot(position.x - last_x, position.y - last_y) >= 0.24:
            self.search_progress = (sim_time, position.x, position.y)
        elif sim_time - last_move >= SEARCH_STALL_TIME:
            # Advance past a blocked waypoint even when Nav2 is still retrying it.
            self.search_route.popleft()
            self.search_progress = (sim_time, position.x, position.y)
            self.search_failures = 0
        while self.search_route:
            _, x, y = self.search_route[0]
            distance = hypot(x - position.x, y - position.y)
            if distance > 0.55 and self.search_failures < 2:
                if len(self.search_route) >= 2 and distance < 1.0:
                    _, nx, ny = self.search_route[1]
                    incoming = atan2(y - position.y, x - position.x)
                    outgoing = atan2(ny - y, nx - x)
                    bend = atan2(sin(outgoing - incoming), cos(outgoing - incoming))
                    if abs(bend) < 0.55:
                        self.search_route.popleft()
                        continue
                break
            self.search_route.popleft()
            self.search_failures = 0
        if not self.search_route:
            return False
        yaw = atan2(y - position.y, x - position.x)
        goal = PoseStamped()
        goal.header.frame_id = 'odom'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x, goal.pose.position.y = x, y
        goal.pose.orientation.z = sin(yaw / 2.0)
        goal.pose.orientation.w = cos(yaw / 2.0)
        self.search_goals.publish(goal)
        self.goal_updates.publish(goal)
        self.request_goal(goal, now, searching=True)
        if self.goal_handle is not None and not self.cancel_requested:
            self.search_action = True
        output = Twist()
        command, received_at = self.command
        if self.goal_handle is not None and not self.cancel_requested and now - received_at <= 0.3:
            output.linear.x = max(0.0, min(command.linear.x, SEARCH_MAX_SPEED))
            output.angular.z = command.angular.z
            if output.linear.x > 0.15:
                # Preserve the navigation turn and add only a bounded gaze offset while translating.
                direction = yaw - robot_yaw if bearing is None else bearing
                sweep = 0.23 * sin(2.0 * sim_time) if bearing is None else 0.0
                gaze = self.yaw_rate(direction + sweep, max_rate=REACQUIRE_YAW_RATE, gain=2.0)
                correction = max(-0.27, min(0.27, gaze - command.angular.z))
                output.angular.z = command.angular.z + correction
        self.cmd_vel.publish(output)
        return True

    def publish_prediction(self, point):
        message = PointStamped(point=point)
        message.header.frame_id = 'odom'
        message.header.stamp = self.get_clock().now().to_msg()
        self.predictions.publish(message)

    def publish_virtual_target(self, point):
        marker = Marker(ns='target_prediction', type=Marker.SPHERE)
        marker.header.frame_id = 'odom'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.pose.position = point
        marker.pose.orientation.w = 1.0
        marker.scale.x = marker.scale.y = marker.scale.z = 0.22
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.18, 0.8, 1.0, 0.8
        marker.lifetime = Duration(seconds=0.25).to_msg()
        self.virtual_targets.publish(marker)

    def request_goal(self, pose, now, *, returning=False, searching=False):
        if (self.goal_handle is not None or self.sending_goal or self.cancel_requested
                or now < self.next_request or not self.navigator.server_is_ready()):
            return
        self.sending_goal = True
        self.next_request = now + 1.0
        self.return_action = returning
        self.search_action = searching
        request = NavigateToPose.Goal(pose=pose)
        if returning:
            request.behavior_tree = self.return_tree
        self.navigator.send_goal_async(request).add_done_callback(self.goal_response)

    def stop(self, yaw_rate=0.0, *, forward=0.0):
        if self.use_uast:
            self.uast_goal.publish(PoseStamped())
        output = Twist()
        output.linear.x = forward
        output.angular.z = yaw_rate
        self.cmd_vel.publish(output)
        self.command = (Twist(), 0.0)
        if not self.cancel_requested and (self.goal_handle is not None or self.sending_goal):
            self.cancel_requested = True
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()

    def goal_response(self, future):
        self.sending_goal = False
        handle = future.result()
        if not handle.accepted:
            if self.return_action and not self.cancel_requested:
                self.return_failures += 1
            if self.search_action and not self.cancel_requested:
                self.search_failures += 1
            self.cancel_requested = False
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.goal_finished)
        if self.cancel_requested:
            handle.cancel_goal_async()

    def goal_finished(self, future):
        if not self.cancel_requested and future.result().status == GoalStatus.STATUS_ABORTED:
            if self.return_action:
                self.return_failures += 1
            if self.search_action:
                self.search_failures += 1
            elif not self.return_action:
                self.failed_track_goal = self.last_track_goal
        elif not self.cancel_requested and not self.return_action and not self.search_action:
            self.failed_track_goal = None
        if self.return_action:
            self.cmd_vel.publish(Twist())
        self.command = (Twist(), 0.0)
        self.goal_handle = None
        self.cancel_requested = False
        self.next_request = monotonic() + (0.5 if self.return_action else 0.15)


def main():
    rclpy.init()
    node = None
    try:
        node = TargetFollower()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop()
            node.destroy_node()
        rclpy.try_shutdown()
