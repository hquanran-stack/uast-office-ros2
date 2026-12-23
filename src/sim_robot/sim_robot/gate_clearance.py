"""Use the forward RGB-D camera to measure and check a visible FPV gate."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


# Body bounding envelope, including the landing skids, rotors, and lidar.
HALF_WIDTH = 0.34
BELOW_BODY = 0.145
ABOVE_BODY = 0.215
BRAKE_ACCELERATION = 1.25


@dataclass(frozen=True)
class GateOpening:
    center: np.ndarray
    normal: np.ndarray
    half_width: float
    bottom: float
    top: float

    @property
    def tangent(self):
        return np.array([-self.normal[1], self.normal[0]])

    def allows_passage(self, trajectory, low, high):
        """Check the swept body inside the frame slab, including a partial approach."""
        offsets = trajectory[:, :2] - self.center
        stations = offsets @ self.normal
        lateral = offsets @ self.tangent
        samples = np.column_stack((lateral, trajectory[:, 2]))
        inside = samples[np.abs(stations) <= .44]
        cuts = [inside]
        for edge in (-.44, .44):
            crossing = np.flatnonzero((stations[:-1] - edge) * (stations[1:] - edge) < 0.0)
            frac = ((edge - stations[crossing]) / (stations[crossing + 1] - stations[crossing]))[:, None]
            cuts.append(samples[crossing] + frac * (samples[crossing + 1] - samples[crossing]))
        occupied = np.concatenate(cuts)
        return (np.all(np.abs(occupied[:, 0]) <= self.half_width - HALF_WIDTH - .09)
                and np.all((occupied[:, 1] >= low) & (occupied[:, 1] <= high)))


class GateClearance:
    def __init__(self, camera_mount):
        self.mount = np.array(camera_mount)
        self.intrinsics = None
        self.rays = None
        self.depth = None
        self.stamp = None

    def calibrate(self, message):
        intrinsics = (message.k[0], message.k[4], message.k[2], message.k[5])
        if min(intrinsics[:2]) > 0 and intrinsics != self.intrinsics:
            self.intrinsics = intrinsics
            self.rays = None
            self.stamp = None

    def update_depth(self, message):
        if self.intrinsics is None or message.encoding != '32FC1':
            return
        depth = np.ndarray((message.height, message.width), dtype='>f4' if message.is_bigendian else '<f4',
                           buffer=message.data, strides=(message.step, 4))[::2, ::2]
        if self.rays is None or self.rays[0].shape[1] != depth.shape[1] or self.rays[1].shape[0] != depth.shape[0]:
            fx, fy, cx, cy = self.intrinsics
            self.rays = ((cx - np.arange(0, message.width, 2)[None, :]) / fx,
                         (cy - np.arange(0, message.height, 2)[:, None]) / fy)
        self.depth = depth
        self.stamp = message.header.stamp

    def check(self, forward, climb, lateral=0.0, *, measured_speed=0.0):
        if self.depth is None or self.rays is None:
            return 'waiting for depth'

        # Account for reaction and braking distance before entering near-camera blind space.
        forward = max(forward, 0.0)
        speed = max(hypot(forward, lateral), measured_speed)
        ahead = max(0.72, 0.43 + 0.30 * speed + speed**2 / (2 * BRAKE_ACCELERATION))
        side_slope = lateral / max(0.30, forward)
        low = -BELOW_BODY + min(0.0, 0.32 * climb)
        high = ABOVE_BODY + max(0.0, 0.32 * climb)
        rays_y, rays_z = self.rays
        distance = ahead - self.mount[0]
        face = ((np.abs(self.mount[1] + rays_y * distance - ahead * side_slope) <= HALF_WIDTH)
                & (self.mount[2] + rays_z * distance >= low)
                & (self.mount[2] + rays_z * distance <= high))
        finite = np.isfinite(self.depth) & (self.depth >= 0.15)
        # The simulated depth camera reports +inf for rays with no hit before far clip.
        observed = finite | np.isposinf(self.depth)
        sampled = np.count_nonzero(face)
        if not sampled or np.count_nonzero(face & observed) < 0.9 * sampled:
            return 'clearance unknown'
        near = np.where(finite & (self.depth + self.mount[0] <= ahead), self.depth, 0.0)
        y = self.mount[1] + rays_y * near
        z = self.mount[2] + rays_z * near
        forward = near + self.mount[0]
        obstructed = (near > 0) & (np.abs(y - forward * side_slope) <= HALF_WIDTH) & (z >= low) & (z <= high)
        # Samples clipped at the near plane inside the swept face are not clear.
        too_close = face & (np.isneginf(self.depth) | (self.depth == 0))
        if np.count_nonzero(obstructed | too_close) >= 4:
            return 'obstacle in flight corridor'
        return None

    @staticmethod
    def rotation(q):
        x, y, z, w = q.x, q.y, q.z, q.w
        return np.array([
            [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
            [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
            [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
        ])

    def opening(self, color, pose):
        rgb = np.ndarray((color.height, color.width, 3), dtype='u1', buffer=color.data,
                         strides=(color.step, 3, 1))[::2, ::2]
        if rgb.shape[:2] != self.depth.shape:
            return None
        conversion = cv2.COLOR_RGB2HSV if color.encoding == 'rgb8' else cv2.COLOR_BGR2HSV
        hsv = cv2.cvtColor(rgb, conversion)
        mask = cv2.inRange(hsv, (5, 90, 70), (32, 255, 255))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        rotation = self.rotation(pose.rotation)
        origin = np.array([pose.translation.x, pose.translation.y, pose.translation.z])
        rails = []
        for label, (x, y, width, height, area) in enumerate(stats[1:], 1):
            if width < 22 or height < 3 or area < 45:
                continue
            region = np.s_[y:y + height, x:x + width]
            depths = self.depth[region]
            ys, xs = np.nonzero((labels[region] == label) & np.isfinite(depths)
                                & (0.2 < depths) & (depths <= 3.5))
            if len(ys) < 24:
                continue
            d = depths[ys, xs]
            inliers = np.abs(d - np.median(d)) < 0.28
            if np.count_nonzero(inliers) < 24:
                continue
            d, xs, ys = d[inliers], xs[inliers] + x, ys[inliers] + y
            ry, rz = self.rays
            body = np.column_stack((d, ry[0, xs] * d, rz[ys, 0] * d)) + self.mount
            world = body @ rotation.T + origin
            lower, upper = np.percentile(world[:, 2], (4, 96))
            left = np.median(world[xs <= np.percentile(xs, 12)], axis=0)
            right = np.median(world[xs >= np.percentile(xs, 88)], axis=0)
            if upper - lower > 0.24 or np.linalg.norm(left[:2] - right[:2]) < 0.42:
                continue
            rails.append((lower, upper, (left + right) / 2, left[:2] - right[:2]))

        candidates = []
        for _, bottom, base, rail in rails:
            lower_width = float(np.linalg.norm(rail))
            for top, _, header, upper_rail in rails:
                if not 0.23 < top - bottom < 2.30:
                    continue
                upper_width = float(np.linalg.norm(upper_rail))
                if abs(rail @ upper_rail) < 0.92 * lower_width * upper_width:
                    continue
                if lower_width >= upper_width:
                    center, tangent, width = base[:2], rail / lower_width, lower_width
                else:
                    center, tangent, width = header[:2], upper_rail / upper_width, upper_width
                normal = np.array([tangent[1], -tangent[0]])
                shift = header[:2] - base[:2]
                # Even if one beam is clipped at the edge of the image, its
                # visible part must lie in the measured span of the longer beam.
                if (abs(normal @ shift) > 0.18 or
                        abs(tangent @ shift) > (abs(lower_width - upper_width) / 2.0 + 0.17)):
                    continue
                forward = center - origin[:2]
                direction = -normal if normal @ forward < 0 else normal
                if direction @ rotation[:2, 0] < 0.7 or abs(tangent @ forward) > 1.40:
                    continue
                candidates.append((float(np.linalg.norm(forward)),
                                   GateOpening(center, direction, width / 2, bottom, top)))
        if candidates:
            return min(candidates, key=lambda item: item[0])[1]
        if not rails:
            return None
        posts = cv2.inRange(hsv, (89, 90, 45), (122, 255, 255)).astype(bool)
        ys, xs = np.nonzero(posts & (0.20 < self.depth) & (self.depth <= 3.5))
        d = self.depth[ys, xs]
        ry, rz = self.rays
        body = np.column_stack((d, ry[0, xs] * d, rz[ys, 0] * d)) + self.mount
        return self.opening_from_posts(rails, body @ rotation.T + origin, origin, rotation[:2, 0])

    @staticmethod
    def opening_from_posts(rails, posts, origin, heading):
        candidates = []
        for lower, upper, rail_center, rail in rails:
            half = float(np.linalg.norm(rail)) / 2.0
            tangent = rail / (2.0 * half)
            normal = np.array([tangent[1], -tangent[0]])
            delta = posts[:, :2] - rail_center[:2]
            across = delta @ tangent
            in_plane = np.abs(delta @ normal) < 0.14
            ends = []
            for sign in (-1, 1):
                side = sign * across
                near_end = in_plane & (side > 0.24) & (np.abs(side - half) < 0.33)
                if np.count_nonzero(near_end) < 20:
                    break
                heights = posts[near_end, 2]
                lo, hi = np.percentile(heights, (8, 92))
                if hi - lo < 0.32:
                    break
                ends.append((float(np.median(across[near_end])), lo, hi))
            if len(ends) != 2:
                continue
            (left, left_low, left_high), (right, right_low, right_high) = ends
            center = rail_center[:2] + (left + right) / 2.0 * tangent
            half_width = (right - left) / 2.0 - 0.08
            if half_width < HALF_WIDTH + 0.035:
                continue
            post_low, post_high = max(left_low, right_low), min(left_high, right_high)
            # Use only the vertical extent actually observed between both
            # posts. A clipped beam does not establish a traversable height.
            if lower + upper < post_low + post_high:
                bottom, top = upper, post_high - 0.06
            else:
                bottom, top = post_low + 0.06, lower
            forward = center - origin[:2]
            direction = -normal if normal @ forward < 0 else normal
            if top - bottom < ABOVE_BODY + BELOW_BODY + 0.07 or direction @ heading < 0.7:
                continue
            if abs(tangent @ forward) <= 1.40:
                candidates.append((float(np.linalg.norm(forward)),
                                   GateOpening(center, direction, half_width, bottom, top)))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None
