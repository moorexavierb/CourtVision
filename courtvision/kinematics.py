"""Speed and acceleration on the 10 Hz clock, for every player and the ball.

Court positions come through a homography, so they carry a few centimetres to a few tens of
centimetres of jitter. Differencing that once gives noisy speeds; differencing it twice gives
accelerations dominated by noise. So each path is fitted with a Savitzky-Golay filter (a local
quadratic, least squares over a sliding window) and velocity and acceleration are the derivatives
of that fit. A wider window is used for acceleration than for speed.

A path is only differentiated where it is one continuous run of the same object. It is split into
segments wherever:

* a sample is missing (the object was not seen for longer than output's max_gap_s),
* the camera cuts (the court mapping restarts, so positions can jump),
* the player id continues a different tracker id (a relink seam: if the link is wrong the two
  tracks are different people, and a jump between them is not a real movement).

Segments too short to fit get NaN instead of a guess: speed needs 3 samples, acceleration 5.

Columns added (or replaced) on the tracking table:

    vx_mps vy_mps    velocity along the court axes (m/s)
    speed_mps        |velocity| (m/s)
    accel_mps2       rate of change of speed (m/s^2): + speeding up, - slowing down
    accel_total_mps2 |acceleration vector| (m/s^2), which also counts changes of direction
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# Plausibility limits, shared by the video (red labels) and the clip checks (training/clip_eval.py).
# The NBA has world-class sprinters: a full sprint on a fast break can pass 10 m/s, so only speeds
# above 11 m/s (about 25 mph, the same as tracking.max_speed_mps) count as impossible. Sprint starts
# and hard stops peak around 5-8 m/s^2. Values above these are mapping errors or swapped ids.
MAX_SPEED_MPS = 11.0
MAX_ACCEL_MPS2 = 10.0

KIN_COLUMNS = ["vx_mps", "vy_mps", "speed_mps", "accel_mps2", "accel_total_mps2"]
MIN_SPEED_SAMPLES = 3
MIN_ACCEL_SAMPLES = 5


def seam_frames(tracks: pd.DataFrame, remap: dict[int, int]) -> dict[int, list[int]]:
    """{player id: frames where it switches to a relinked tracker id}."""
    if not remap or tracks is None or not len(tracks):
        return {}
    first = tracks[tracks.role == "player"].groupby("track_id").frame.min()
    out: dict[int, list[int]] = {}
    for tid, root in remap.items():
        if tid != root and tid in first.index:
            out.setdefault(int(root), []).append(int(first[tid]))
    return {k: sorted(v) for k, v in out.items()}


def _window(n: int, want: int) -> int:
    """Largest odd window <= min(n, want)."""
    w = min(n, want)
    return w if w % 2 else w - 1


def _derivs(x: np.ndarray, dt: float, want: int, deriv: int) -> np.ndarray:
    w = _window(len(x), want)
    return savgol_filter(x, w, min(2, w - 1), deriv=deriv, delta=dt, mode="interp")


def segment_ids(samples: np.ndarray, times: np.ndarray, breaks_s: Iterable[float]) -> np.ndarray:
    """Segment number per sample: a new segment after a missing sample or a break time that falls
    between two consecutive samples (t_prev < break <= t: a cut at frame c starts a new shot, so
    the sample at c's time already belongs to it)."""
    samples, times = np.asarray(samples), np.asarray(times, float)
    new = np.zeros(len(samples), bool)
    if len(samples) > 1:
        new[1:] = np.diff(samples) != 1
        b = np.sort(np.asarray(list(breaks_s), float))
        if len(b):
            # number of breaks at or before each time; a change between neighbours is a break
            k = np.searchsorted(b, times + 1e-9, side="right")
            new[1:] |= np.diff(k) > 0
    return np.cumsum(new)


def path_kinematics(x: np.ndarray, y: np.ndarray, hz: float, seg: np.ndarray,
                    speed_window_s: float = 0.5, accel_window_s: float = 1.0) -> np.ndarray:
    """(N, 5) array of KIN_COLUMNS for one object's path, segment by segment."""
    dt = 1.0 / hz
    w_v = max(3, int(round(speed_window_s * hz)) | 1)
    w_a = max(5, int(round(accel_window_s * hz)) | 1)
    out = np.full((len(x), 5), np.nan)
    for s in np.unique(seg):
        i = np.flatnonzero(seg == s)
        if len(i) < MIN_SPEED_SAMPLES:
            continue
        vx, vy = _derivs(x[i], dt, w_v, 1), _derivs(y[i], dt, w_v, 1)
        out[i, 0], out[i, 1], out[i, 2] = vx, vy, np.hypot(vx, vy)
        if len(i) < MIN_ACCEL_SAMPLES:
            continue
        ax, ay = _derivs(x[i], dt, w_a, 2), _derivs(y[i], dt, w_a, 2)
        # velocity from the same (wider) fit, so the projection is consistent with ax, ay
        ux, uy = _derivs(x[i], dt, w_a, 1), _derivs(y[i], dt, w_a, 1)
        sp = np.hypot(ux, uy)
        tang = (ux * ax + uy * ay) / np.maximum(sp, 1e-6)
        out[i, 3] = np.where(sp > 0.05, tang, 0.0)   # standing still: no direction to speed up along
        out[i, 4] = np.hypot(ax, ay)
    return out


def add_kinematics(table: pd.DataFrame, hz: float, fps: float, cuts: Iterable[int] = (),
                   seams: Optional[dict[int, list[int]]] = None, speed_window_s: float = 0.5,
                   accel_window_s: float = 1.0) -> pd.DataFrame:
    """The tracking table (index reset) with KIN_COLUMNS filled per object (players and ball)."""
    table = table.reset_index(drop=True)
    for c in KIN_COLUMNS:
        table[c] = np.nan
    if not len(table):
        return table
    cut_s = [c / fps for c in cuts]
    seams = seams or {}
    for (obj, oid), g in table.groupby(["object", "id"], sort=False):
        g = g.sort_values("sample")
        breaks = cut_s + ([f / fps for f in seams.get(int(oid), [])] if obj == "player" else [])
        seg = segment_ids(g["sample"].to_numpy(), g.time_s.to_numpy(), breaks)
        k = path_kinematics(g.x_m.to_numpy(float), g.y_m.to_numpy(float), hz, seg, speed_window_s, accel_window_s)
        table.loc[g.index, KIN_COLUMNS] = np.round(k, 3)
    return table
