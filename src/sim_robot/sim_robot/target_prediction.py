"""Short-horizon, constant-velocity prediction in the odometry frame."""

from collections import deque

import numpy as np


class TargetPrediction:
    def __init__(self):
        self.samples = deque(maxlen=8)
        self.velocity = np.zeros(3)
        self.last_velocity = np.zeros(3)
        self.last_velocity_stamp = None

    def observe(self, stamp, point):
        position = np.array([point.x, point.y, point.z])
        if self.last_velocity_stamp is not None and stamp < self.last_velocity_stamp - 0.8:
            self.last_velocity.fill(0)
            self.last_velocity_stamp = None
        if self.samples:
            previous, last = self.samples[-1]
            if stamp == previous:
                return
            if not 0 < stamp - previous <= 0.55 or np.linalg.norm(position - last) > 0.85:
                self.samples.clear()
                self.velocity.fill(0)
        self.samples.append((stamp, position))
        while stamp - self.samples[0][0] > 0.55:
            self.samples.popleft()
        if len(self.samples) < 3 or stamp - self.samples[0][0] < 0.18:
            self.velocity.fill(0)
            return

        times = np.array([time - stamp for time, _ in self.samples])
        positions = np.array([sample for _, sample in self.samples])
        times -= times.mean()
        self.velocity = times @ positions / (times @ times)
        horizontal_speed = np.linalg.norm(self.velocity[:2])
        if horizontal_speed > 1.65:
            self.velocity[:2] *= 1.65 / horizontal_speed
        self.velocity[2] = np.clip(self.velocity[2], -0.75, 0.75)
        if np.linalg.norm(self.velocity[:2]) > 0.22:
            self.last_velocity = self.velocity.copy()
            self.last_velocity_stamp = stamp

    def last_heading_velocity(self, now, max_age=10.0):
        """Return the last reliable velocity vector if observed within max_age seconds."""
        if self.last_velocity_stamp is None or not 0 <= now - self.last_velocity_stamp <= max_age:
            return None
        return self.last_velocity.copy()

    def estimate(self, now, lead=0.0):
        if not self.samples:
            return None
        stamp, position = self.samples[-1]
        age = now - stamp
        if not 0 <= age <= 0.95:
            return None
        return position + min(0.85, age + lead) * self.velocity

    def passing_close(self, x, y):
        if not self.samples:
            return False
        relative = self.samples[-1][1][:2] - [x, y]
        velocity = self.velocity[:2]
        closest_time = np.clip(-(relative @ velocity) / max(velocity @ velocity, 1e-5), 0.0, 0.60)
        return np.linalg.norm(relative + velocity * closest_time) < 0.62
