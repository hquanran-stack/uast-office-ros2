"""Conservative separation for the two Office drone models."""

from math import sqrt


MIN_SURFACE_CLEARANCE = 0.30
# Enclose both models' rotor guards and body, regardless of their yaw.
TRACKER_RADIUS = 0.38
TARGET_RADIUS = 0.42
MIN_CENTER_DISTANCE = TRACKER_RADIUS + TARGET_RADIUS + MIN_SURFACE_CLEARANCE
DEFAULT_FOLLOW_DISTANCE = 1.25
MEASUREMENT_MARGIN = 0.06


def allowed_closing_speed(distance, brake_acceleration):
    """Speed that can be braked while allowing time for the next measurement."""
    gap = max(0.0, distance - MIN_CENTER_DISTANCE - MEASUREMENT_MARGIN)
    reaction_speed = 0.23 * brake_acceleration
    return sqrt(reaction_speed**2 + 2 * brake_acceleration * gap) - reaction_speed
