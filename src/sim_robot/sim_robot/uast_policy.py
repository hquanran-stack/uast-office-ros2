"""Author UAST checkpoint with a short-horizon Office velocity adapter."""

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np


HORIZON = 1.30
TIMES = np.linspace(0.0, HORIZON, 16)
# Quintic boundary conditions used by the author's Poly5Solver.
_END_CONDITIONS = np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]], dtype=float)
_POWERS = (TIMES[:, None] / HORIZON) ** np.arange(6)
_VELOCITY = np.array([0.0, 1.0, 2.0 * .55, 3.0 * .55**2, 4.0 * .55**3, 5.0 * .55**4]) / HORIZON


@dataclass(frozen=True)
class Candidate:
    index: int
    score: float
    track: np.ndarray
    velocity: np.ndarray


class UastPolicy:
    def __init__(self, model):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        self.session = ort.InferenceSession(model, sess_options=options, providers=['CPUExecutionProvider'])
        self.inputs = {entry.name: tuple(entry.shape) for entry in self.session.get_inputs()}
        if self.inputs != {'depth': (1, 1, 96, 160), 'mask': (1, 1, 24, 40), 'state': (1, 9)}:
            raise ValueError(f'Unexpected UAST checkpoint inputs: {self.inputs}')

    def candidates(self, depth, mask, velocity, acceleration, goal, max_speed):
        depth = cv2.resize(depth.astype(np.float32, copy=False), (160, 96), interpolation=cv2.INTER_NEAREST)
        invalid = np.isnan(depth) | (depth < 0.04)
        quantized = (np.where(invalid, 0.0, np.minimum(depth, 20.0)) * (255.0 / 20.0)).astype(np.uint8)
        depth_tensor = cv2.inpaint(quantized, invalid.astype(np.uint8), 1, cv2.INPAINT_NS)
        depth_tensor = depth_tensor.reshape(1, 1, 96, 160).astype(np.float32) / 255.0
        # Use the actual motion in the training units. Normalize state and decode
        # the lattice inside the exported graph using upstream StateTransform.
        scale = max_speed / 6.0
        state = np.concatenate((velocity / scale, acceleration / scale, goal / scale)).astype(np.float32)
        ends, costs = self.session.run(None, {'depth': depth_tensor,
                                              'mask': mask.reshape(1, 1, 24, 40).astype(np.float32),
                                              'state': state[None, :]})
        ends = ends[0].reshape(9, 15).T.reshape(15, 3, 3)
        costs = costs.reshape(15)
        if not np.isfinite(ends).all() or not np.isfinite(costs).all():
            return []
        distance = hypot(*goal[:2])
        heading = goal[:2] / max(distance, 1e-6)
        tracks = []
        for index, (end, score) in enumerate(zip(ends, costs)):
            position, end_speed, end_acc = end * scale
            forward = float(position[:2] @ heading)
            if forward <= 0.02:
                continue
            lateral = np.linalg.norm(position[:2] - forward * heading)
            # Shorten the upstream 10 m lattice for the Office and constrain the
            # endpoint to progress toward the local standoff/search goal.
            shorten = min(1.0, distance / forward)
            position *= shorten
            position[:2] = .65 * position[:2] + .35 * (forward * shorten) * heading
            position[2] = np.clip(.40 * position[2] + .60 * goal[2], -.30, .32)
            end_speed *= shorten
            end_speed[2] *= .40
            end_acc *= .25 * shorten
            first_terms = np.stack((np.zeros(3), velocity * HORIZON, .5 * acceleration * HORIZON**2))
            terminal = np.stack((position, end_speed * HORIZON, end_acc * HORIZON**2))
            current_terminal = np.stack((first_terms.sum(axis=0),
                                         first_terms[1] + 2 * first_terms[2], 2 * first_terms[2]))
            coeff = np.vstack((first_terms, np.linalg.solve(_END_CONDITIONS, terminal - current_terminal)))
            sampled = _VELOCITY @ coeff
            progress = float(sampled[:2] @ heading)
            if sampled[0] <= 0.025 or progress <= 0.035:
                continue
            rank = float(score) + .75 * lateral / max(forward, .10) - .10 * min(forward, distance)
            tracks.append((rank, Candidate(index, float(score), _POWERS @ coeff, sampled)))
        return [candidate for _, candidate in sorted(tracks, key=lambda item: item[0])]
