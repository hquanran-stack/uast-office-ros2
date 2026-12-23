#!/usr/bin/env python3
"""Summarize UAST flight records using timestamp-matched simulation truth."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np


# Positions match the simulated scene. Only used offline for evaluation.
GATES = {
    'doorway': (.98, -.12),
    'east': (4.45, -1.24),
    'practice': (-5.20, 3.20),
    'annex_entry': (8.72, 1.43),
    'annex_workshop': (12.15, 2.28),
}


def metric_points(events, topic):
    return np.array(sorted([event['data'] for event in events[topic]], key=lambda row: row[0]))


def match_tracks(tracker, target):
    times = target[:, 0]
    i = np.searchsorted(tracker[:, 0], times)
    valid = (i > 0) & (i < len(tracker))
    target, i = target[valid], i[valid]
    previous, following = tracker[i - 1], tracker[i]
    valid = (following[:, 0] - previous[:, 0]) <= .10
    target, previous, following = target[valid], previous[valid], following[valid]
    factor = (target[:, :1] - previous[:, :1]) / (following[:, :1] - previous[:, :1])
    return target, previous[:, 1:] + factor * (following[:, 1:] - previous[:, 1:])


def passages(tracker):
    for name, (x, y) in GATES.items():
        for i in np.flatnonzero((tracker[1:, 1] >= x) != (tracker[:-1, 1] >= x)):
            a, b = tracker[i:i + 2]
            if b[0] - a[0] > .10:
                continue
            t, _, py, pz = a + (b - a) * ((x - a[1]) / (b[1] - a[1]))
            if abs(py - y) > .86:
                continue
            # Check the tracker envelope over the frame slab, including its depth.
            slab = tracker[(abs(tracker[:, 0] - t) < 2.0) & (abs(tracker[:, 1] - x) <= .44)]
            if len(slab) == 0:
                continue
            clearances = (.86 - .34 - np.max(abs(slab[:, 2] - y)),
                          np.min(slab[:, 3]) - .16 - .145,
                          1.88 - .215 - np.max(slab[:, 3]))
            yield (round(float(t), 3), name, 'eastbound' if b[1] > a[1] else 'westbound',
                   *(round(float(c), 3) for c in clearances))


def horizontal_motion(positions, window=.25):
    times = positions[:, 0]
    previous = np.searchsorted(times, times - window, side='right') - 1
    valid = (previous >= 0) & (times - times[np.maximum(0, previous)] <= window + .10)
    end = positions[valid]
    start = positions[previous[valid]]
    return end[:, 0], np.linalg.norm(end[:, 1:3] - start[:, 1:3], axis=1) / (end[:, 0] - start[:, 0])


def summarize(events, source):
    print(source.name)
    for kind in ('mission', 'gate'):
        print(kind, [(round(event['clock'], 3), event['data']) for event in events[kind]
                     if kind == 'mission' or event['data'].startswith(('ALIGN: gate', 'PASSED:', 'HOLD: gate'))])
    print('owner transitions', dict(Counter(event['data'] for event in events['owner'])))
    inference = metric_points(events, 'inference')
    if len(inference):
        _, mask, candidates, picked, ms = inference.T
        print(f'inference {len(ms)}, visible mask {np.count_nonzero(mask)}, zero mask {np.count_nonzero(mask == 0)}, '
              f'trajectory selected {np.count_nonzero(picked >= 0)}, zero-mask selected '
              f'{np.count_nonzero((mask == 0) & (picked >= 0))}, candidate max {int(candidates.max())}, '
              f'CPU stage p50 {np.median(ms):.2f} ms, p95 {np.percentile(ms, 95):.2f} ms')
    for kind in ('uast_cmd', 'flight_cmd'):
        speeds = [np.linalg.norm(event['data'][:2]) for event in events[kind]]
        if speeds:
            print(f'{kind} horizontal nonzero {sum(speed > .02 for speed in speeds)}, max {max(speeds):.3f} m/s')
    tracker, target = (metric_points(events, topic) for topic in ('tracker', 'target'))
    if len(tracker) < 2 or len(target) < 2:
        return
    mission = [(event['clock'], event['data']) for event in events['mission']]
    for name, positions in (('tracker', tracker), ('target', target)):
        times, speeds = horizontal_motion(positions)
        if len(speeds):
            end = next((time for time, phase in mission if phase == 'TARGET_LANDING'), float('inf'))
            speeds = speeds[times < end]
            if len(speeds):
                print(f'{name} measured horizontal speed before landing request, '
                      f'p95 {np.percentile(speeds, 95):.3f} m/s, peak {speeds.max():.3f} m/s')
    started = next((time for time, phase in mission if phase == 'TARGET_LANDING'), None)
    checked = next((time for time, phase in mission if phase in ('LANDING_CONFIRMED', 'LANDING_UNCONFIRMED')), None)
    if started is not None and checked is not None:
        during = tracker[(tracker[:, 0] >= started) & (tracker[:, 0] <= checked)]
        commands = [np.linalg.norm(e['data'][:2]) for e in events['flight_cmd'] if started + .15 < e['clock'] < checked]
        if len(during):
            drift = np.linalg.norm(during[:, 1:3] - during[0, 1:3], axis=1).max()
            print(f'landing observation horizontal peak command {max(commands, default=0.0):.3f} m/s, '
                  f'maximum XY displacement from request {drift:.3f} m')
    paired, position = match_tracks(tracker, target)
    if len(paired):
        relative = position - paired[:, 1:]
        center = np.linalg.norm(relative, axis=1)
        spherical = center - .38 - .42
        # Horizontal and vertical envelopes give independent lower bounds when
        # stacks pass over each other. Use the stronger valid bound per pair.
        above = relative[:, 2] - .145 - .095
        below = -relative[:, 2] - .215 - .145
        surface = np.maximum.reduce((spherical, above, below))
        i = np.argmin(surface)
        print(f'{len(paired)} paired truth samples, center min {center.min():.3f} m, '
              f'surface lower bound min {surface[i]:.3f} m at {paired[i, 0]:.3f} s')
        print(f'tracker/target at minimum {position[i].round(3)} / {paired[i, 1:].round(3)}')
    print('gate crossings (t, gate, direction, lateral / lower / upper clearance in m)')
    for crossing in sorted(passages(tracker)):
        print(crossing)
    print(f'final tracker {tracker[-1, 1:].round(3)}, target {target[-1, 1:].round(3)}, '
          f'tracker pad XY error {np.linalg.norm(tracker[-1, 1:3] - [-6.5, -3.5]):.3f} m, '
          f'tracker max x {tracker[:, 1].max():.3f} m')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('records', nargs='+', type=Path)
    args = parser.parse_args()
    for source in args.records:
        events = defaultdict(list)
        with source.open() as lines:
            for event in map(json.loads, lines):
                events[event['type']].append(event)
        summarize(events, source)


if __name__ == '__main__':
    main()
