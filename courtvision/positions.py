"""Player positions on the court, in metres, per video frame.

1. ``project``: the foot point of each player box (bottom centre) through that frame's
   homography. Boxes that land off the court (bench, coaches, fans) are dropped.
2. ``relink``: a track that ends is joined to one that starts soon after, on the same team,
   never on screen together, and reachable at running speed. This mends breaks from occlusions
   in the paint, missed detections and camera cuts (the tracker restarts ids at a cut). The links
   are chosen together over the whole clip (an optimal assignment that looks ahead and back),
   not one at a time, so an early cheap link can't steal a track that fits a later one better.
3. ``basketball_limits``: ids seen for under ``min_track_s`` after relinking are dropped (one- or
   two-frame ghosts), and a team never has more than five players in a frame: extra boxes go to
   the shortest-lived ids (a fan, a coach or a mis-coloured player).
4. ``smooth``: per player, either
   * ``rts`` (default, offline): a constant-velocity Kalman filter with a Rauch-Tung-Striebel
     backward pass, the optimal smoother for that motion model. Foot-point spikes are rejected by
     a chi-square gate on the innovation, the velocity is capped at a human sprint
     (``max_speed_mps``), short gaps are bridged by the motion model and long ones split the path.
     Unlike a moving average it is unbiased at the start and end of a track.
   * ``kalman``: the same filter forward only, for live use (no look-ahead, so a little noisier).
   * ``moving_average``: the earlier 5-frame median + moving average.
   Paths are also split at camera cuts, so a jump in the mapping is never smoothed into a run.

Table, one row per player per frame:

    frame | player_id | team | x_m y_m (smoothed) | raw_x_m raw_y_m | speed_mps | observed
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .court import CourtSpec, apply_h


def project(tracks: pd.DataFrame, homographies: list[Optional[np.ndarray]], court: CourtSpec) -> pd.DataFrame:
    """Player rows of the tracks table with raw court positions (x_m, y_m) added."""
    players = tracks[tracks.role == "player"].sort_values("frame", kind="stable")
    cols = list(tracks.columns) + ["x_m", "y_m"]
    Hs = stack_homographies(homographies)
    f = players.frame.to_numpy(int)
    ok = f < len(Hs)
    if not len(players) or not ok.any():
        return pd.DataFrame(columns=cols)
    Hf = Hs[np.clip(f, 0, len(Hs) - 1)]                      # (N, 3, 3), NaN where the frame has no mapping
    feet = np.column_stack([(players.x1 + players.x2).to_numpy(float) / 2, players.y2.to_numpy(float),
                            np.ones(len(players))])
    p = np.einsum("nij,nj->ni", Hf, feet)
    with np.errstate(invalid="ignore", divide="ignore"):
        xy = p[:, :2] / p[:, 2:3]
    m = 1.5   # court.in_bounds margin
    keep = ok & ~np.isnan(xy[:, 0]) & (xy[:, 0] >= -m) & (xy[:, 0] <= court.length + m) \
        & (xy[:, 1] >= -m) & (xy[:, 1] <= court.width + m)
    out = players[keep].assign(x_m=xy[keep, 0], y_m=xy[keep, 1])
    return out.reset_index(drop=True)[cols]


def stack_homographies(homographies: list[Optional[np.ndarray]]) -> np.ndarray:
    """(n, 3, 3) array of per-frame homographies, NaN for frames without one."""
    out = np.full((len(homographies), 3, 3), np.nan)
    for t, H in enumerate(homographies):
        if H is not None:
            out[t] = H
    return out


def relink(pos: pd.DataFrame, team_of: dict[int, int], fps: float, max_gap_s: float = 1.0,
           max_speed_mps: float = 11.0, slack_m: float = 1.0,
           cannot_link: Optional[Callable[[int, int], bool]] = None) -> dict[int, int]:
    """{track_id: earlier track_id it continues}. Cheapest links first; each track gets at most one
    predecessor and one successor. Chains resolve to the first track of the chain. cannot_link(a, b):
    True forbids joining the two tracks (identity.Resolver: their jersey numbers differ)."""
    if pos.empty:
        return {}
    ends = {}
    for tid, g in pos.sort_values("frame").groupby("track_id"):
        xy = g[["x_m", "y_m"]].to_numpy()
        ends[tid] = (g.frame.iloc[0], g.frame.iloc[-1], np.median(xy[:5], 0), np.median(xy[-5:], 0))
    # Candidate links: only tracks that start within max_gap_s after a track ends can continue it,
    # so each track is compared with that window of tracks (sorted by start), not with every track:
    # a full game has ~10,000 tracks.
    ids = list(ends)
    firsts = np.array([ends[t][0] for t in ids])
    order = np.argsort(firsts, kind="stable")
    sorted_first = firsts[order]
    max_gap = max_gap_s * fps
    cands = []
    for a in ids:
        _, a_last, _, a_end = ends[a]
        lo, hi_ = np.searchsorted(sorted_first, [a_last, a_last + max_gap], side="right")
        for k in order[lo:hi_]:
            b = ids[k]
            b_first, _, b_start, _ = ends[b]
            if a == b or team_of.get(a, -1) != team_of.get(b, -1):
                continue
            gap = b_first - a_last
            if gap <= 0 or gap > max_gap:
                continue
            reach = slack_m + max_speed_mps * gap / fps
            dist = float(np.hypot(*(b_start - a_end)))
            if dist <= reach and not (cannot_link is not None and cannot_link(int(a), int(b))):
                cands.append((dist / reach + gap / max_gap, a, b))
    nxt, prv = {}, {}
    # Maximum-weight matching: as many links as possible, then the cheapest set. Every allowed link
    # has cost < 2, so cost - 10 is always worth taking; disallowed pairs stay at 0. Solved per
    # connected group of candidate links (the optimum is the same, and a full game's single
    # matrix would be 10,000 x 10,000).
    for group in _link_groups(cands):
        heads = sorted({a for _, a, _ in group})
        tails = sorted({b for _, _, b in group})
        hi, ti = {a: i for i, a in enumerate(heads)}, {b: j for j, b in enumerate(tails)}
        W = np.zeros((len(heads), len(tails)))
        for c, a, b in group:
            W[hi[a], ti[b]] = c - 10.0
        for i, j in zip(*linear_sum_assignment(W)):
            if W[i, j] < 0:
                nxt[heads[i]], prv[tails[j]] = tails[j], heads[i]
    remap = {}
    for tid in prv:
        root = tid
        while root in prv:
            root = prv[root]
        remap[int(tid)] = int(root)
    return remap


def _link_groups(cands: list) -> list[list]:
    """Candidate links (cost, head, tail) split into groups that share no head and no tail."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, a, b in cands:
        ra, rb = find(("h", a)), find(("t", b))
        if ra != rb:
            parent[ra] = rb
    groups: dict = {}
    for c in cands:
        groups.setdefault(find(("h", c[1])), []).append(c)
    return list(groups.values())


def _segments(frames: np.ndarray, observed: np.ndarray, limit: int, cuts: np.ndarray) -> np.ndarray:
    """Segment id per frame: a new one after a gap longer than limit frames or at a cut."""
    gap_id = np.cumsum(observed)
    gap_len = pd.Series(~observed).groupby(gap_id).transform("sum").to_numpy()
    long_gap = (~observed) & (gap_len > limit)
    new = np.zeros(len(frames), bool)
    new[1:] = (long_gap[1:] != long_gap[:-1]) | np.isin(frames[1:], cuts)
    seg = np.cumsum(new)
    seg[long_gap] = -1
    return seg


def kalman_path(z: np.ndarray, fps: float, accel_sigma: float = 4.0, meas_sigma: float = 0.3,
                gate: float = 16.0, max_speed_mps: float = 11.0, backward: bool = True,
                max_rejects: int = 5) -> np.ndarray:
    """(N, 4) x, y, vx, vy for one path z (N, 2) with NaN for missing frames.

    Constant-velocity model with white-noise acceleration (accel_sigma m/s^2), measurement noise
    meas_sigma m. A measurement whose squared Mahalanobis distance exceeds gate (chi-square, 2
    dof; 16 is p < 0.0004) is skipped as a spike, unless max_rejects in a row say the player
    really is there. backward=True adds the Rauch-Tung-Striebel pass."""
    n, dt = len(z), 1.0 / fps
    F = np.eye(4)
    F[0, 2] = F[1, 3] = dt
    q = accel_sigma ** 2
    Q1 = q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Q = np.zeros((4, 4))
    Q[np.ix_([0, 2], [0, 2])] = Q1
    Q[np.ix_([1, 3], [1, 3])] = Q1
    Hm = np.zeros((2, 4))
    Hm[0, 0] = Hm[1, 1] = 1
    R = meas_sigma ** 2 * np.eye(2)
    xs, Ps, xp, Pp = np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)), np.zeros((n, 4, 4))
    first = int(np.flatnonzero(~np.isnan(z[:, 0]))[0])
    x = np.r_[z[first], 0.0, 0.0]
    P = np.diag([meas_sigma ** 2, meas_sigma ** 2, 9.0, 9.0])
    rejects = 0
    for t in range(n):
        if t > 0:
            x, P = F @ x, F @ P @ F.T + Q
        xp[t], Pp[t] = x, P
        if not np.isnan(z[t, 0]) and t >= first:
            y = z[t] - Hm @ x
            S = Hm @ P @ Hm.T + R
            d2 = float(y @ np.linalg.solve(S, y))
            if d2 <= gate or rejects >= max_rejects or t == first:
                K = P @ Hm.T @ np.linalg.inv(S)
                x, P = x + K @ y, (np.eye(4) - K @ Hm) @ P
                rejects = 0
            else:
                rejects += 1
        sp = np.hypot(x[2], x[3])
        if sp > max_speed_mps:               # nobody runs faster: project onto the limit
            x = x.copy()
            x[2:] *= max_speed_mps / sp
        xs[t], Ps[t] = x, P
    if not backward or n < 2:
        return xs
    out = xs.copy()
    for t in range(n - 2, -1, -1):
        C = Ps[t] @ F.T @ np.linalg.pinv(Pp[t + 1])
        out[t] = xs[t] + C @ (out[t + 1] - xp[t + 1])
        Ps[t] = Ps[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ C.T
        sp = np.hypot(out[t, 2], out[t, 3])
        if sp > max_speed_mps:
            out[t, 2:] *= max_speed_mps / sp
    return out


def smooth(pos: pd.DataFrame, fps: float, window_s: float = 0.3, max_fill_s: float = 0.5,
           method: str = "rts", cuts: Optional[list[int]] = None, max_speed_mps: float = 11.0,
           accel_sigma: float = 4.0, meas_sigma: float = 0.3) -> pd.DataFrame:
    """Per player_id: de-spike, fill short gaps, smooth, and add speed (m/s). method: rts,
    kalman (forward only, for live use) or moving_average."""
    limit = max(1, int(round(max_fill_s * fps)))
    win = max(3, int(round(window_s * fps)) | 1)
    cut_arr = np.asarray(sorted(cuts or []), int)
    parts = []
    for pid, g in pos.groupby("player_id"):
        g = g.groupby("frame")[["x_m", "y_m"]].mean()  # a relinked id can have two boxes at a seam
        frames = np.arange(g.index.min(), g.index.max() + 1)
        raw = g.reindex(frames)
        observed = raw.x_m.notna().to_numpy()
        seg = _segments(frames, observed, limit, cut_arr)
        sm = np.full((len(frames), 2), np.nan)
        vel = np.full((len(frames), 2), np.nan)
        for s_id in np.unique(seg[seg >= 0]):
            i = np.flatnonzero(seg == s_id)
            z = raw.to_numpy(float)[i]
            if np.isnan(z[:, 0]).all():
                continue
            if method == "moving_average":
                r = pd.DataFrame(z)
                med = r.rolling(5, center=True, min_periods=1).median().where(r.notna())
                m = med.interpolate(limit_area="inside").rolling(win, center=True, min_periods=1).mean().to_numpy()
                sm[i] = m
                vel[i] = np.gradient(m, axis=0) * fps if len(i) > 1 else 0.0
            else:
                k = kalman_path(z, fps, accel_sigma, meas_sigma, max_speed_mps=max_speed_mps,
                                backward=(method == "rts"))
                obs = np.flatnonzero(~np.isnan(z[:, 0]))
                inside = (np.arange(len(i)) >= obs[0]) & (np.arange(len(i)) <= obs[-1])
                sm[i[inside]], vel[i[inside]] = k[inside, :2], k[inside, 2:]
        out = pd.DataFrame({"frame": frames, "player_id": pid, "x_m": sm[:, 0], "y_m": sm[:, 1],
                            "raw_x_m": raw.x_m.to_numpy(), "raw_y_m": raw.y_m.to_numpy(),
                            "speed_mps": np.hypot(vel[:, 0], vel[:, 1]), "observed": observed})
        parts.append(out[out.x_m.notna()])
    cols = ["frame", "player_id", "x_m", "y_m", "raw_x_m", "raw_y_m", "speed_mps", "observed"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def basketball_limits(pos: pd.DataFrame, team_of: dict[int, int], fps: float, min_track_s: float = 0.25,
                      max_per_team: int = 5) -> pd.DataFrame:
    """Drop ids seen for under min_track_s, then keep at most max_per_team players per team per
    frame (the longest-lived ids win)."""
    if pos.empty:
        return pos
    life = pos.groupby("player_id").frame.nunique()
    pos = pos[pos.player_id.map(life) >= max(1, int(round(min_track_s * fps)))]
    if pos.empty or not max_per_team:
        return pos
    pos = pos.assign(_team=pos.player_id.map(lambda p: team_of.get(p, -1)), _life=pos.player_id.map(life))
    ids = pos.drop_duplicates(["frame", "player_id"]).sort_values(["_life", "player_id"], ascending=[False, True])
    ids = ids.assign(_rank=ids.groupby(["frame", "_team"]).cumcount())[["frame", "player_id", "_rank"]]
    pos = pos.merge(ids, on=["frame", "player_id"], how="left").set_axis(pos.index)
    keep = (pos._team < 0) | (pos._rank < max_per_team)
    return pos[keep].drop(columns=["_team", "_life", "_rank"])


def player_positions(tracks: pd.DataFrame, homographies: list, court: CourtSpec, team_of: dict[int, int],
                     fps: float, cfg, cuts: Optional[list[int]] = None, numbers=None) -> tuple[pd.DataFrame, dict[int, int]]:
    """project -> relink -> basketball limits -> smooth. Returns (positions table with team, track remap).
    numbers: an identity.Resolver; relinking then never joins two tracks with different jersey
    numbers, and afterwards joins the tracks of one number (any gap, across cuts)."""
    pos = project(tracks, homographies, court)
    remap = relink(pos, team_of, fps, cfg.relink_max_gap_s, cfg.relink_max_speed_mps,
                   cannot_link=numbers.cannot_link if numbers is not None else None)
    if numbers is not None:
        remap = numbers.link(pos, remap)
    pos = pos.assign(player_id=pos.track_id.map(lambda t: remap.get(t, t)) if len(pos) else [])
    pos = basketball_limits(pos, team_of, fps, cfg.min_track_s, cfg.max_players_per_team)
    out = smooth(pos, fps, cfg.smooth_window_s, cfg.max_fill_s, cfg.smoother, cuts, cfg.max_speed_mps,
                 cfg.accel_sigma, cfg.meas_sigma)
    out["team"] = out.player_id.map(team_of)
    return out, remap
