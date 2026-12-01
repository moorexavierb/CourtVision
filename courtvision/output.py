"""The deliverable: every on-court player and the ball, on a fixed 10 Hz clock.

The models run on every video frame (29.97 or 59.94 fps for NBA broadcasts), because the tracker
and the ball logic need consecutive frames. This module puts the per-frame positions on a uniform
clock (``hz``, 10 by default: one sample every 0.1 s, under a metre of movement for a sprinting
player) by linear interpolation between frames. A sample is left out when the nearest real
observations around it are more than ``max_gap_s`` apart, so gaps are never papered over.

tracking.parquet / tracking.csv, one row per sample per object:

    sample | time_s | frame (nearest video frame) | object (player, ball) | id (-1 for the ball)
    | team | x_m | y_m | vx_mps vy_mps | speed_mps | accel_mps2 | accel_total_mps2
    | has_ball | source (tracked; ball: held, flight, floor)

Speed and acceleration (kinematics.py) come from a Savitzky-Golay fit of the 10 Hz path, split at
gaps, camera cuts and relink seams so none of those shows up as a spike. accel_mps2 is the rate of
change of speed (negative = slowing down); accel_total_mps2 also counts changes of direction.

tracking_wide.csv (``wide_table``) is the same data with one row per 10 Hz sample and a fixed set
of columns: ten player slots, a1..a5 for Team A (team 0) and b1..b5 for Team B (team 1), each
with _id, _x_m, _y_m, _speed_mps, _accel_mps2, _has_ball, then the ball (ball_x_m, ...). A player
keeps his slot for as long as he is seen; a new id takes the lowest free slot of his team. (A
block of columns per player id does not scale: a full game has thousands of ids, since the
tracker restarts at every camera cut.) Players without a team get u1, u2... slots, only if there
are any. A cell is empty when the slot is empty in that sample.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .kinematics import add_kinematics

COLUMNS = ["sample", "time_s", "frame", "object", "id", "team", "x_m", "y_m", "vx_mps", "vy_mps", "speed_mps",
           "accel_mps2", "accel_total_mps2", "has_ball", "possession", "source"]
WIDE_FIELDS = ["x_m", "y_m", "speed_mps", "accel_mps2", "has_ball"]
SLOT_PREFIX = {0: "a", 1: "b", -1: "u"}


def resample(frames: np.ndarray, values: np.ndarray, fps: float, times: np.ndarray, max_gap_s: float = 0.2) -> np.ndarray:
    """Linear resample of per-frame values (N, k) observed at `frames` onto `times` (s).
    NaN outside the observed span and inside gaps longer than max_gap_s."""
    values = np.asarray(values, float).reshape(len(frames), -1)
    out = np.full((len(times), values.shape[1]), np.nan)
    ok = ~np.isnan(values[:, 0])
    if ok.sum() == 0:
        return out
    t = np.asarray(frames, float)[ok] / fps
    for k in range(values.shape[1]):
        out[:, k] = np.interp(times, t, values[ok, k], left=np.nan, right=np.nan)
    i = np.clip(np.searchsorted(t, times), 1, max(len(t) - 1, 1))
    lo, hi = t[np.clip(i - 1, 0, len(t) - 1)], t[np.clip(i, 0, len(t) - 1)]
    on_obs = np.isclose(times, lo) | np.isclose(times, hi)
    out[(hi - lo > max_gap_s) & ~on_obs] = np.nan
    return out


def tracking_table(positions: pd.DataFrame, ball: pd.DataFrame, n_frames: int, fps: float,
                   hz: float = 10.0, max_gap_s: float = 0.2, cuts: Iterable[int] = (),
                   seams: Optional[dict[int, list[int]]] = None, speed_window_s: float = 0.5,
                   accel_window_s: float = 1.0, possession: Optional[np.ndarray] = None) -> pd.DataFrame:
    """The 10 Hz table from the per-frame positions (positions.py) and ball (ball.py) tables, with
    speed and acceleration (kinematics.py); cuts are video frames, seams {player id: frames}."""
    times = np.arange(0, (n_frames - 1) / fps + 1e-9, 1.0 / hz)
    nearest = np.clip(np.rint(times * fps).astype(int), 0, max(n_frames - 1, 0))
    holder = ball.set_index("frame").holder.reindex(range(n_frames)).to_numpy() if len(ball) else np.full(n_frames, -1)
    parts = []
    for pid, g in positions.groupby("player_id"):
        v = resample(g.frame.to_numpy(), g[["x_m", "y_m"]].to_numpy(), fps, times, max_gap_s)
        ok = ~np.isnan(v[:, 0])
        if ok.any():
            parts.append(pd.DataFrame({
                "sample": np.flatnonzero(ok), "time_s": times[ok].round(3), "frame": nearest[ok], "object": "player",
                "id": int(pid), "team": g.team.iloc[0], "x_m": v[ok, 0].round(3), "y_m": v[ok, 1].round(3),
                "has_ball": holder[nearest[ok]] == pid, "source": "tracked"}))
    if len(ball):
        v = resample(ball.frame.to_numpy(), ball[["x_m", "y_m"]].to_numpy(), fps, times, max_gap_s)
        ok = ~np.isnan(v[:, 0])
        src = ball.source.to_numpy()
        if ok.any():
            parts.append(pd.DataFrame({
                "sample": np.flatnonzero(ok), "time_s": times[ok].round(3), "frame": nearest[ok], "object": "ball",
                "id": -1, "team": None, "x_m": v[ok, 0].round(3), "y_m": v[ok, 1].round(3),
                "has_ball": False, "source": [src[f] or "interpolated" for f in nearest[ok]]}))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    df["possession"] = possession[np.clip(df.frame.to_numpy(int), 0, len(possession) - 1)] if possession is not None and len(possession) else -1
    df = add_kinematics(df, hz, fps, cuts, seams, speed_window_s, accel_window_s)[COLUMNS]
    return df.sort_values(["sample", "object", "id"], ascending=[True, False, True]).reset_index(drop=True)


def possession_per_sample(possession: Optional[np.ndarray], n_samples: int, hz: float, fps: float) -> Optional[np.ndarray]:
    """The team in possession at each 10 Hz sample (its nearest video frame), as in wide_table."""
    if possession is None or not len(possession):
        return None
    frames = np.rint(np.arange(n_samples) / hz * fps).astype(int)
    return np.asarray(possession)[np.clip(frames, 0, len(possession) - 1)]


def wide_table(table: pd.DataFrame, n_samples: Optional[int] = None, hz: float = 10.0, fps: float = 30.0,
               events: Optional[pd.DataFrame] = None, possession: Optional[np.ndarray] = None,
               per_team: int = 5) -> pd.DataFrame:
    """One row per 10 Hz sample: sample, time_s, frame, possession_team, event (what happened since
    the previous sample, e.g. "made_shot 3pt; possession_change made_shot"), then the player slots
    a1..a5 (team 0) and b1..b5 (team 1) with <slot>_id and <slot>_<field> (see the module
    docstring), and ball_<field>. Every sample up to n_samples gets a row, even an empty one."""
    if n_samples is None:
        n_samples = int(table["sample"].max()) + 1 if len(table) else 0
    idx = pd.RangeIndex(n_samples, name="sample")
    times = idx.to_numpy() / hz
    out = pd.DataFrame({"time_s": times.round(3), "frame": np.rint(times * fps).astype(int)}, index=idx)
    if possession is not None and len(possession):
        out["possession_team"] = possession[np.clip(out.frame.to_numpy(), 0, len(possession) - 1)]
    out["event"] = None
    if events is not None and len(events):
        # an event belongs to the first sample at or after it
        s_of = np.clip(np.ceil(events.frame.to_numpy() / fps * hz - 1e-6).astype(int), 0, max(n_samples - 1, 0))
        labels = {}
        for s, e in zip(s_of, events.itertuples()):
            labels.setdefault(int(s), []).append(event_label(e))
        for s, ls in labels.items():
            if s in out.index:
                out.at[s, "event"] = "; ".join(ls)
    cols = {}
    players = table[(table.object == "player") & (table["sample"] < n_samples)]
    if len(players):
        team = pd.to_numeric(players.team, errors="coerce").fillna(-1).astype(int).to_numpy()
        team = np.where(np.isin(team, (0, 1)), team, -1)
        smp, pid = players["sample"].to_numpy(int), players.id.to_numpy(int)
        slot = assign_slots(smp, team, pid, per_team)
        groups = [0, 1] + ([-1] if (team == -1).any() else [])
        for g in groups:
            n_slots = per_team if g in (0, 1) else max(int(slot[team == -1].max()) + 1, 1)
            for k in range(n_slots):
                m = (team == g) & (slot == k)
                rows = smp[m]
                name = f"{SLOT_PREFIX[g]}{k + 1}_"
                ids = pd.array([pd.NA] * n_samples, dtype="Int64")
                ids[rows] = pid[m]
                cols[name + "id"] = ids
                for fld in WIDE_FIELDS:
                    if fld == "has_ball":
                        v = pd.array([pd.NA] * n_samples, dtype="boolean")
                        v[rows] = players.has_ball.to_numpy(bool)[m]
                    else:
                        v = np.full(n_samples, np.nan)
                        v[rows] = players[fld].to_numpy(float)[m]
                    cols[name + fld] = v
    ball = table[(table.object == "ball") & (table["sample"] < n_samples)].drop_duplicates("sample")
    if len(ball):
        b = ball.set_index("sample")
        for fld in ["x_m", "y_m", "speed_mps", "accel_mps2", "source"]:
            cols["ball_" + fld] = b[fld].reindex(idx).to_numpy()
    if cols:
        out = pd.concat([out, pd.DataFrame(cols, index=idx)], axis=1)
    return out.reset_index()


def assign_slots(sample: np.ndarray, team: np.ndarray, pid: np.ndarray, per_team: int = 5) -> np.ndarray:
    """Slot (0..per_team-1) of each player row: a player keeps his slot while he is seen in
    consecutive samples; a new one takes the lowest free slot of his team, lowest id first. Rows
    beyond per_team in a team (should not happen: positions.basketball_limits keeps five) get -1,
    and players without a team (team -1) are numbered without a limit."""
    out = np.full(len(sample), -1)
    order = np.lexsort((pid, team, sample))
    s_sorted = sample[order]
    bounds = np.flatnonzero(np.diff(s_sorted)) + 1
    held: dict[int, dict[int, int]] = {}            # team -> {player id: slot} in the previous sample
    prev_s = None
    for idx in np.split(order, bounds) if len(order) else []:
        s = int(sample[idx[0]])
        if prev_s is not None and s != prev_s + 1:
            held = {}                                # a sample with nobody in between: slots free up
        now: dict[int, dict[int, int]] = {}
        for g in np.unique(team[idx]):
            rows = idx[team[idx] == g]
            before = held.get(int(g), {})
            mine = {int(pid[r]): before[int(pid[r])] for r in rows if int(pid[r]) in before}
            used = set(mine.values())
            limit = per_team if g in (0, 1) else 10 ** 6
            free = (k for k in range(limit) if k not in used)
            for r in rows:
                p = int(pid[r])
                if p not in mine:
                    k = next(free, None)
                    if k is None:
                        continue
                    mine[p] = k
                out[r] = mine[p]
            now[int(g)] = mine
        held, prev_s = now, s
    return out


def event_label(e) -> str:
    """Short text for one events-table row: "made_shot 3pt", "missed_shot", "possession_change steal_or_turnover"."""
    if e.event == "shot":
        return f"made_shot {int(e.points)}pt" + (" (replay?)" if e.replay_suspect else "") if e.made else "missed_shot"
    return f"{e.event} {e.cause}" if isinstance(e.cause, str) else str(e.event)


def coverage(table: pd.DataFrame, n_samples: int, expected_players: int = 10) -> dict:
    """How complete the dataset is: players placed per sample, share of samples with all ten, and
    share of samples with the ball (by how it was placed)."""
    if not n_samples:
        return {}
    per = table[table.object == "player"].groupby("sample").size().reindex(range(n_samples), fill_value=0)
    ball = table[table.object == "ball"]
    return {"samples": int(n_samples),
            "players_per_sample": round(float(per.mean()), 2),
            "all_players_share": round(float((per >= expected_players).mean()), 3),
            "ball_share": round(ball["sample"].nunique() / n_samples, 3),
            "ball_sources": {k: round(v / n_samples, 3) for k, v in ball.source.value_counts().items()}}
