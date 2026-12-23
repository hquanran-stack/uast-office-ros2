"""Office-scale UAST point search driven by visible target history and lidar."""

from math import atan2, cos, hypot, pi, sin

import numpy as np

from .cloud_adapter import OUT_DTYPE
from .gate_clearance import ABOVE_BODY, BELOW_BODY, HALF_WIDTH
from .sensor_mounts import mounts


class UastSearch:
    def __init__(self):
        self.offset = np.array(mounts('drone')['lidar_link'])
        self.episode = None
        self.goal = None
        self.progress = None
        self.visited = set()

    def reset(self):
        self.episode = self.goal = self.progress = None
        self.visited.clear()

    def update(self, now, position, yaw, initial_bearing, trail, scan, *, initial=False, focus=None, preferred_heading=None):
        here = np.array([position.x, position.y])
        if self.episode is None:
            self.episode = now, initial_bearing, float(np.clip(position.z, .95, 1.08))
        started, bearing, height = self.episode
        elapsed = now - started
        if initial:
            # Stay above the pad while the heading settles and the camera scans.
            step = int(max(0.0, elapsed - 3.0) / 1.55)
            offset = ((step + 1) // 2) * (1 if step % 2 else -1) * pi / 4.0
            return (*here, .70), bearing + offset
        if self.goal is not None:
            point, selected = self.goal
            distance, heading = self.direction(here, point)
            moved, progress_at = self.progress
            if np.linalg.norm(here - moved) >= .19:
                self.progress = here, now
                progress_at = now
            if distance > .40 and now - selected < 2.8 and now - progress_at < 1.4:
                return (*point, height), heading
            self.goal = None
        obstacles = self.obstacles(scan)
        last_seen = np.array(trail[-1][1:]) if trail else None
        target_hint = np.array(focus[:2]) if focus is not None else last_seen
        if obstacles is not None:
            point = self.choose_point(
                here, yaw, bearing, target_hint, obstacles,
                bearing_first=elapsed < 1.1, preferred_heading=preferred_heading)
            if point is not None:
                self.goal = point, now
                self.progress = here, now
                self.visited.add(self.cell(point))
                return (*point, height), self.direction(here, point)[1]

        # Advance the field of view in the upstream 45 degree search increments.
        step = int(max(0.0, elapsed - .7) / 1.15)
        offset = ((step + 1) // 2) * (1 if step % 2 else -1) * pi / 4.0
        return (*here, height), bearing + offset

    @staticmethod
    def cell(point):
        return tuple(np.rint(point / .70).astype(int))

    @staticmethod
    def direction(start, end):
        x, y = end - start
        return hypot(x, y), atan2(y, x)

    def obstacles(self, scan):
        if scan is None or scan.point_step != OUT_DTYPE.itemsize or not scan.width:
            return None
        records = np.frombuffer(scan.data, dtype=OUT_DTYPE)
        z = records['z'] + self.offset[2]
        valid = (np.isfinite(records['x']) & np.isfinite(records['y'])
                 & (z >= -BELOW_BODY - .035) & (z <= ABOVE_BODY + .045))
        return np.column_stack((records['x'][valid], records['y'][valid])) + self.offset[:2]

    def choose_point(self, here, yaw, bearing, last_seen, obstacles, *, bearing_first=False, preferred_heading=None):
        # Obstacles are expressed in the latest lidar/body frame. Choose short
        # line segments around a visible obstruction before heading back toward
        # the last measured or extrapolated target position. Depth still gates flight execution.
        def reach(angle):
            c, s = cos(angle), sin(angle)
            along = c * obstacles[:, 0] + s * obstacles[:, 1]
            across = s * obstacles[:, 0] - c * obstacles[:, 1]
            hits = along[(along > .15) & (np.abs(across) < HALF_WIDTH + .065)]
            return min(2.65, float(np.min(hits, initial=3.15)) - .40)

        if bearing_first:
            distance = min(1.6, reach(bearing - yaw))
            if distance >= .70:
                point = here + distance * np.array([cos(bearing), sin(bearing)])
                if self.cell(point) not in self.visited:
                    return point

        if last_seen is not None:
            distance, heading = self.direction(here, last_seen)
            if .55 < distance and reach(heading - yaw) >= min(distance, 2.55):
                point = here + min(distance, 2.55) * np.array([cos(heading), sin(heading)])
                if self.cell(point) not in self.visited:
                    return point

        candidates = []
        guide_heading = preferred_heading if preferred_heading is not None else bearing
        for offset in range(-6, 6):
            heading = bearing + offset * pi / 6
            distance = reach(heading - yaw)
            if distance < .73:
                continue
            point = here + distance * np.array([cos(heading), sin(heading)])
            if self.cell(point) in self.visited:
                continue
            progress = 0.0 if last_seen is None else (
                np.linalg.norm(last_seen - here) - np.linalg.norm(last_seen - point))
            turn_penalty = 1.0 - cos(heading - yaw)
            score = .45 * distance + 1.35 * progress + .40 * cos(heading - guide_heading) - .18 * turn_penalty
            candidates.append((score, point))
        return max(candidates, key=lambda item: item[0])[1] if candidates else None
