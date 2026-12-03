"""Give every player and referee box a track id that follows them through camera pans.

ByteTrack predicts each track with a constant-velocity filter and matches by box overlap. In
screen pixels a pan makes every player appear to sprint sideways at the camera's speed, the
predictions miss and tracks break. So each box is first mapped into the coordinates of the first
frame of the current shot through the accumulated camera motion (camera.estimate_motion), and the
tracker only sees the players' own motion. At a cut the tracker restarts with fresh ids (an id is
never handed to whoever stands on the same screen spot in the next shot); positions.relink joins
ids across the cut on the court.

Players and referees share one tracker, and each track's role is a confidence-weighted vote over
its life, so a player the detector calls a referee for a few frames keeps his track.

Output table, one row per tracked box:

    frame | track_id | role (player, referee) | x1 y1 x2 y2 | conf
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

TRACK_COLUMNS = ["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"]


def warp_boxes(boxes: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Axis-aligned bounds of (N, 4) boxes after the homography C."""
    if len(boxes) == 0:
        return boxes.reshape(0, 4)
    x1, y1, x2, y2 = boxes.T
    corners = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1),
                        np.stack([x2, y2], 1), np.stack([x1, y2], 1)], 1)
    pts = np.concatenate([corners, np.ones((*corners.shape[:2], 1))], 2) @ C.T
    pts = pts[..., :2] / pts[..., 2:3]
    return np.concatenate([pts.min(1), pts.max(1)], 1)


def track_people(dets: pd.DataFrame, n_frames: int, fps: float, motion: Optional[list] = None,
                 cuts: Optional[list[int]] = None, track_buffer: int = 60) -> pd.DataFrame:
    """Track the player and referee rows of a detections table (detect.detect_objects)."""
    import supervision as sv

    def new_tracker():
        return sv.ByteTrack(lost_track_buffer=track_buffer, frame_rate=int(round(fps)))

    people = dets[dets.role.isin(["player", "referee"])].sort_values("frame", kind="stable")
    # Plain arrays and one slice per frame: a full game has ~200,000 frames, and a pandas group per
    # frame (or a row lookup per box) costs more than the tracker itself.
    frames = people.frame.to_numpy(int)
    xyxy_all = people[["x1", "y1", "x2", "y2"]].to_numpy(float)
    conf_all = people.conf.to_numpy(float)
    is_ref = (people.role == "referee").to_numpy()
    lo = np.searchsorted(frames, np.arange(n_frames), side="left")
    hi = np.searchsorted(frames, np.arange(n_frames), side="right")
    cuts = set(cuts or [])
    tracker, C, offset, max_id = new_tracker(), np.eye(3), 0, 0
    out_frame, out_id, out_row = [], [], []
    for t in tqdm(range(n_frames), desc="track players", disable=n_frames < 5000, mininterval=2):
        if t in cuts:  # new shot: fresh tracker, fresh ids, new reference frame
            tracker, C, offset = new_tracker(), np.eye(3), max_id
        elif motion is not None and t < len(motion) and motion[t] is not None:
            C = C @ np.linalg.inv(motion[t])
            C /= C[2, 2]
        a, b = lo[t], hi[t]
        if a == b:
            tracker.update_with_detections(sv.Detections.empty())
            continue
        det = sv.Detections(xyxy=warp_boxes(xyxy_all[a:b], C), confidence=conf_all[a:b],
                            class_id=is_ref[a:b].astype(int), data={"idx": np.arange(a, b)})
        out = tracker.update_with_detections(det)
        for tid, i in zip(out.tracker_id, out.data.get("idx", [])):
            gid = int(tid) + offset
            max_id = max(max_id, gid)
            out_frame.append(t)
            out_id.append(gid)
            out_row.append(int(i))
    rows = np.asarray(out_row, int)
    tracks = pd.DataFrame({"frame": np.asarray(out_frame, int), "track_id": np.asarray(out_id, int),
                           "role": np.where(is_ref[rows], "referee", "player") if len(rows) else [],
                           "x1": xyxy_all[rows, 0], "y1": xyxy_all[rows, 1], "x2": xyxy_all[rows, 2],
                           "y2": xyxy_all[rows, 3], "conf": conf_all[rows]}, columns=TRACK_COLUMNS)
    return vote_roles(tracks)


def vote_roles(tracks: pd.DataFrame) -> pd.DataFrame:
    """One role per track: the confidence-weighted majority of its boxes."""
    if tracks.empty:
        return tracks
    score = tracks.assign(w=tracks.conf * np.where(tracks.role == "referee", 1, -1)).groupby("track_id").w.sum()
    role = np.where(score > 0, "referee", "player")
    return tracks.assign(role=tracks.track_id.map(dict(zip(score.index, role))))
