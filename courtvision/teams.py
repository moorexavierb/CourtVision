"""Split player tracks into two teams by jersey colour.

For each track, a few torso crops are sampled across its life. In each crop a 2-cluster KMeans
separates jersey from background (the cluster that owns the crop's corners is background). Every
track's median jersey colour (LAB) is then clustered into two teams. One decision per track, so a
player never flickers between teams.

ID switches across teams: when two players of different teams cross, the tracker can hand one's id
to the other. The crops of that track then show one team's jersey before the crossing and the
other's after. ``split_team_switches`` finds such tracks (a clean change point in the per-crop team
labels, at least ``min_side`` crops on each side) and splits them at the frame where the track's
box overlaps another player most (where the swap happened), so relinking can join each half to
the right player. Swaps between teammates look the same in colour and are not caught here.
"""
from __future__ import annotations

from collections import Counter

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def sample_frames(tracks: pd.DataFrame, per_track: int = 12, every: int = 60, max_per_track: int = 40
                  ) -> dict[int, list[int]]:
    """{track_id: frames to sample}, spread evenly over each player track: per_track, or one every
    `every` frames for long tracks (up to max_per_track), so a team switch is not missed."""
    out = {}
    for tid, g in tracks[tracks.role == "player"].groupby("track_id"):
        fs = g.frame.to_numpy()
        k = min(len(fs), max(per_track, min(max_per_track, len(fs) // every)))
        out[int(tid)] = sorted(set(fs[np.linspace(0, len(fs) - 1, k).astype(int)].tolist()))
    return out


def torso_crop(frame: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return None
    crop = frame[max(y1 + int(0.15 * h), 0):max(y1 + int(0.5 * h), 0),
                 max(x1 + int(0.2 * w), 0):max(x2 - int(0.2 * w), 0)]
    return crop if crop.size else None


def jersey_color(crop: np.ndarray) -> np.ndarray:
    """Dominant non-background colour of a torso crop, in LAB."""
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    if len(lab) < 4 or lab.std(axis=0).max() < 1.0:
        return lab.mean(axis=0)
    km = KMeans(n_clusters=2, n_init=3, random_state=0).fit(lab)
    labels = km.labels_.reshape(crop.shape[:2])
    background = Counter([labels[0, 0], labels[0, -1], labels[-1, 0], labels[-1, -1]]).most_common(1)[0][0]
    return km.cluster_centers_[1 - background]


def track_crops(frames: dict[int, np.ndarray], tracks: pd.DataFrame, per_track: int = 12
                ) -> dict[int, list[tuple[int, np.ndarray]]]:
    """{track_id: [(frame, jersey colour LAB)]} over the sampled frames."""
    out = {}
    for tid, fs in sample_frames(tracks, per_track).items():
        rows = tracks[(tracks.track_id == tid) & tracks.frame.isin(fs)]
        cs = [(int(r.frame), jersey_color(c)) for r in rows.itertuples() if r.frame in frames
              and (c := torso_crop(frames[r.frame], (r.x1, r.y1, r.x2, r.y2))) is not None]
        if cs:
            out[tid] = cs
    return out


def assign_teams(frames: dict[int, np.ndarray], tracks: pd.DataFrame, per_track: int = 12, crops=None
                 ) -> tuple[dict[int, int], np.ndarray | None]:
    """({track_id: 0 or 1}, (2, 3) team colours in LAB). frames: {frame index: image}."""
    crops = track_crops(frames, tracks, per_track) if crops is None else crops
    colors = {tid: np.median(np.stack([c for _, c in cs]), axis=0) for tid, cs in crops.items()}
    if len(colors) < 2:
        return {tid: 0 for tid in colors}, None
    ids = list(colors)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(np.stack([colors[t] for t in ids]))
    return {t: int(l) for t, l in zip(ids, km.labels_)}, km.cluster_centers_


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def split_team_switches(tracks: pd.DataFrame, crops: dict[int, list[tuple[int, np.ndarray]]],
                        centres: np.ndarray | None, min_side: int = 3, min_agree: float = 0.85
                        ) -> tuple[pd.DataFrame, dict[int, int], dict[int, list]]:
    """(tracks with switched tracks split into a new id, {new id: old id}, crops for the new ids)."""
    if centres is None or not crops:
        return tracks, {}, crops
    tracks, crops = tracks.copy(), dict(crops)
    next_id = int(tracks.track_id.max()) + 1
    players = tracks[tracks.role == "player"]
    by_frame = {f: g for f, g in players.groupby("frame")}
    born = {}
    for tid, cs in list(crops.items()):
        if len(cs) < 2 * min_side:
            continue
        cs = sorted(cs, key=lambda c: c[0])
        lab = np.array([int(np.argmin(np.linalg.norm(centres - c, axis=1))) for _, c in cs])
        best = None
        for k in range(min_side, len(lab) - min_side + 1):
            a, b = lab[:k], lab[k:]
            ta, tb = np.bincount(a, minlength=2).argmax(), np.bincount(b, minlength=2).argmax()
            agree = min((a == ta).mean(), (b == tb).mean())
            if ta != tb and agree >= min_agree and (best is None or agree > best[0]):
                best = (agree, k)
        if best is None:
            continue
        k = best[1]
        fa, fb = cs[k - 1][0], cs[k][0]
        mine = players[(players.track_id == tid) & (players.frame > fa) & (players.frame <= fb)]
        split, top = (fa + fb) // 2 + 1, 0.0
        for r in mine.itertuples():   # the swap happens where this box overlaps someone else's most
            others = by_frame[r.frame]
            others = others[others.track_id != tid][["x1", "y1", "x2", "y2"]].to_numpy(float)
            if len(others):
                o = float(_iou(np.array([r.x1, r.y1, r.x2, r.y2], float), others).max())
                if o > top:
                    split, top = int(r.frame), o
        sel = (tracks.track_id == tid) & (tracks.frame >= split)
        tracks.loc[sel, "track_id"] = next_id
        crops[tid] = [c for c in cs if c[0] < split]
        crops[next_id] = [c for c in cs if c[0] >= split]
        born[next_id] = int(tid)
        next_id += 1
    return tracks, born, crops


def team_bgr(team_colors: np.ndarray | None) -> list[tuple[int, int, int]]:
    """Display colours (BGR) for the two teams: their jersey colour, else white and blue."""
    if team_colors is None:
        return [(235, 235, 235), (200, 60, 30)]
    lab = np.clip(team_colors, 0, 255).astype(np.uint8).reshape(2, 1, 3)
    return [tuple(int(c) for c in px[0]) for px in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)]
