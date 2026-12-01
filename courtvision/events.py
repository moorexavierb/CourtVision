"""Team possession and shots (made and missed), from the ball track, the hoop and the teams.

Possession
----------
NBA rules (Rule 4, "team control"): a team is in control when one of its players holds or
dribbles a live ball; control continues through passes, and ends when the other team gains
control or a shot is released. So:

* each frame has the holding team (team of ``ball.holder``) or none (ball in the air, loose);
* a team only *gains* control after holding the ball for ``min_control_s`` in a row, so a one-
  or two-frame misassignment of the holder (a hand reaching in, boxes overlapping) is not a
  change;
* passes, shots and loose balls do not change possession; the next team to gain control does.

A change is labelled by what happened in between: ``made_shot`` (the inbound after a basket),
``defensive_rebound`` (a shot reached the rim), else ``steal_or_turnover``. The same team gaining
control again after its own shot reached the rim is an ``offensive_rebound`` event.

Shots
-----
A shot attempt is a free ball (nobody holding it) that reaches the rim area (``ball.near_hoop``),
released by the last holder before it. Whether it went in is decided in the image, where the
hoop is seen directly, rather than on the court plane (the floor homography says nothing about
height). This follows the usual approach of 2D shot detectors: the ball centre is seen above the
rim and then, within ``max_drop_s``, below it, and the straight line between the last point above
and the first point below crosses the rim height *inside* the rim's horizontal span. The ball must
also be seen inside the net (between the rim and the bottom of the hoop box) before it leaves, which
removes most balls dropping in front of or behind the rim in the picture.

Each make is then checked against the game: after a basket the other team inbounds, so a make that
is followed by the other team gaining control within ``confirm_window_s`` is ``confirmed``. Two
makes by the same team with no control by the other team in between and a camera cut between them
are most likely a replay of the same basket; the second is flagged ``replay_suspect`` (consecutive
free throws have no cut between them, so they are kept).

Points from where the shooter released it, using the court's three-point line: beyond the arc
(7.24 m NBA) or in the corner strip (0.91 m from the sideline) is three, else two. Free throws are
not told apart and count as two; ``shot_distance_m`` makes them easy to spot (about 4.2 m, after
a stoppage).

Events table, one row per event:

    frame | time_s | event (possession_change, offensive_rebound, shot) | team | player_id
    | cause (possession: made_shot, defensive_rebound, steal_or_turnover)
    | made | points | shot_distance_m | x_m y_m (release point) | confirmed | replay_suspect
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from typing import Optional

import numpy as np
import pandas as pd

from .ball import NO_HOLDER, hoop_boxes, near_hoop
from .court import CourtSpec

EVENT_COLUMNS = ["frame", "time_s", "event", "team", "player_id", "cause", "made", "points",
                 "shot_distance_m", "x_m", "y_m", "confirmed", "replay_suspect"]
NO_TEAM = -1


# --------------------------------------------------------------------------- hoop in the image

def fill_hoop(boxes: np.ndarray, cuts: list[int], max_gap: int = 15) -> np.ndarray:
    """Hoop boxes with short gaps (missed detections) interpolated, never across a cut."""
    df = pd.DataFrame(boxes)
    seg = np.zeros(len(df), int)
    for c in cuts:
        seg[c:] += 1
    out = []
    for _, g in df.groupby(seg):
        seen = g[0].notna().to_numpy()
        f = g.interpolate(limit_area="inside")
        gap_len = pd.Series(~seen).groupby(np.cumsum(seen)).transform("sum").to_numpy()
        f.loc[(~seen) & (gap_len > max_gap)] = np.nan
        out.append(f)
    return pd.concat(out).to_numpy() if out else boxes


def made_baskets(ball_uv: np.ndarray, hoops: np.ndarray, cuts: list[int], fps: float,
                 rim_frac: float = 0.25, max_drop_s: float = 0.5, debounce_s: float = 2.0) -> list[int]:
    """Frames where the ball goes through the rim (the first frame seen below the rim)."""
    n = len(ball_uv)
    cut_set = np.zeros(n + 1, int)
    for c in cuts:
        if 0 <= c < n:
            cut_set[c] = 1
    cut_count = np.cumsum(cut_set)
    max_drop, debounce = max(2, int(round(max_drop_s * fps))), int(round(debounce_s * fps))
    makes, above, last = [], None, -10 ** 9
    for f in range(n):
        u, v = ball_uv[f]
        x1, y1, x2, y2 = hoops[f]
        if np.isnan(u) or np.isnan(x1):
            continue
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        rim_y, cx = y1 + rim_frac * h, (x1 + x2) / 2
        if v < rim_y and abs(u - cx) < 2 * w and v > y1 - 4 * w:
            above = (f, u, v)
            continue
        if above is None or v < rim_y:
            continue
        fa, ua, va = above
        if f - fa > max_drop or cut_count[f] != cut_count[fa]:
            above = None
            continue
        if not (abs(u - cx) < w and v < y2 + h):
            continue
        t = (rim_y - va) / max(v - va, 1e-6)
        x_cross = ua + t * (u - ua)
        margin = 0.1 * w
        if not (x1 + margin <= x_cross <= x2 - margin):
            above = None
            continue
        # seen inside the net (rim to the bottom of the hoop box) at this or the next few frames
        in_net = False
        for g in range(f, min(n, f + max_drop)):
            ug, vg = ball_uv[g]
            if np.isnan(ug) or np.isnan(hoops[g, 0]):
                continue
            hx1, hy1, hx2, hy2 = hoops[g]
            if hx1 <= ug <= hx2 and hy1 + rim_frac * (hy2 - hy1) <= vg <= hy2:
                in_net = True
                break
        if in_net and f - last >= debounce:
            makes.append(f)
            last = f
        above = None
    return makes


# --------------------------------------------------------------------------- possession

def control_runs(holder: np.ndarray, team_of: dict[int, int], min_frames: int) -> list[tuple[int, int, int]]:
    """[(start, end_exclusive, team)] runs where one team holds the ball for at least min_frames."""
    team = np.array([team_of.get(int(h), NO_TEAM) if h != NO_HOLDER else NO_TEAM for h in holder])
    runs, f, n = [], 0, len(team)
    while f < n:
        if team[f] == NO_TEAM:
            f += 1
            continue
        s, t = f, team[f]
        while f < n and team[f] == t:
            f += 1
        if f - s >= min_frames:
            runs.append((s, f, int(t)))
    return runs


def _three(court: CourtSpec, x: float, y: float) -> tuple[bool, float]:
    hx, hy = court.nearest_hoop(x, y)
    d = float(np.hypot(x - hx, y - hy))
    corner = abs(y - court.width / 2) >= court.width / 2 - court.corner_three_offset
    return bool(d > court.three_radius or corner), d


def detect_events(ball: pd.DataFrame, dets: pd.DataFrame, positions: pd.DataFrame, team_of: dict[int, int],
                  cuts: list[int], court: CourtSpec, fps: float, cfg) -> tuple[pd.DataFrame, np.ndarray]:
    """(events table, possession team per frame (NO_TEAM before anyone has control))."""
    n = len(ball)
    possession = np.full(n, NO_TEAM)
    if not n:
        return pd.DataFrame(columns=EVENT_COLUMNS), possession
    holder = ball.holder.to_numpy()
    uv = ball[["u", "v"]].to_numpy(float)
    hoops = fill_hoop(hoop_boxes(dets, n), cuts)
    ball_px = np.column_stack([uv, uv])
    rim = near_hoop(ball_px, hoops)
    makes = set(made_baskets(uv, hoops, cuts, fps, cfg.rim_frac, cfg.max_drop_s, cfg.make_debounce_s))
    pos = {(int(r.frame), int(r.player_id)): (r.x_m, r.y_m) for r in positions.itertuples()} if len(positions) else {}
    max_flight = int(round(cfg.max_shot_flight_s * fps))

    # Shots: free-ball stretches that reach the rim (or contain a make).
    events = []
    shots = []
    f = 0
    while f < n:
        if holder[f] != NO_HOLDER:
            f += 1
            continue
        s = f
        while f < n and holder[f] == NO_HOLDER:
            f += 1
        made = sorted(g for g in makes if s <= g < f)
        if not (rim[s:f].any() or made):
            continue
        shooter = int(holder[s - 1]) if s > 0 else NO_HOLDER
        rim_f = made[0] if made else s + int(np.argmax(rim[s:f]))
        if shooter != NO_HOLDER and rim_f - s > max_flight:
            shooter = NO_HOLDER   # too long in the air to be one shot by that player
        xy = pos.get((s - 1, shooter), (np.nan, np.nan))
        three, dist = _three(court, *xy) if not np.isnan(xy[0]) else (False, np.nan)
        team = team_of.get(shooter, NO_TEAM) if shooter != NO_HOLDER else NO_TEAM
        shots.append({"frame": int(made[0] if made else rim_f), "release": s, "end": f, "team": team,
                      "player_id": shooter, "made": bool(made), "points": (3 if three else 2) if made else 0,
                      "shot_distance_m": round(dist, 2) if not np.isnan(dist) else np.nan,
                      "x_m": xy[0], "y_m": xy[1]})
        for g in made[1:]:   # another make with nobody holding the ball in between (a replay, a tip)
            shots.append({"frame": int(g), "release": s, "end": f, "team": team, "player_id": NO_HOLDER,
                          "made": True, "points": shots[-1]["points"], "shot_distance_m": np.nan,
                          "x_m": np.nan, "y_m": np.nan})

    # Possession from control runs, labelled by what happened between them.
    runs = control_runs(holder, team_of, max(1, int(round(cfg.min_control_s * fps))))
    shots.sort(key=lambda sh: sh["frame"])    # stable: a stretch's extra makes stay after its shot
    shot_frames = [sh["frame"] for sh in shots]
    current, since = NO_TEAM, 0
    for s, e, team in runs:
        between = shots[bisect_left(shot_frames, since):bisect_left(shot_frames, s)]
        if team != current:
            if current != NO_TEAM:
                if any(sh["made"] and sh["team"] in (current, NO_TEAM) for sh in between):
                    cause = "made_shot"
                elif between:
                    cause = "defensive_rebound"
                else:
                    cause = "steal_or_turnover"
                events.append({"frame": s, "event": "possession_change", "team": team,
                               "player_id": int(holder[s]), "cause": cause})
            possession[s:] = team
            current = team
        elif any(not sh["made"] for sh in between):
            events.append({"frame": s, "event": "offensive_rebound", "team": team,
                           "player_id": int(holder[s]), "cause": None})
        since = e

    # Shot team when the shooter was unknown: the team in possession at release.
    for sh in shots:
        if sh["team"] == NO_TEAM and sh["release"] > 0:
            sh["team"] = int(possession[sh["release"] - 1])

    # Confirm makes by the other team's inbound; flag likely replays.
    cut_arr = np.asarray(sorted(cuts), int)
    confirm = int(round(cfg.confirm_window_s * fps))
    prev_make = None
    run_starts = [r[0] for r in runs]
    for sh in shots:
        sh["confirmed"] = sh["replay_suspect"] = False
        if not sh["made"]:
            continue
        k = bisect_right(run_starts, sh["frame"])
        nxt = [runs[k]] if k < len(runs) and runs[k][0] <= sh["frame"] + confirm else []
        sh["confirmed"] = bool(nxt) and nxt[0][2] != sh["team"] and sh["team"] != NO_TEAM
        if prev_make is not None and prev_make["team"] == sh["team"]:
            other_between = any(r[2] != sh["team"] for r in
                                runs[bisect_right(run_starts, prev_make["frame"]):bisect_left(run_starts, sh["frame"])])
            cut_between = bool(((cut_arr > prev_make["frame"]) & (cut_arr <= sh["frame"])).any())
            sh["replay_suspect"] = (not other_between) and cut_between
        prev_make = sh
    for sh in shots:
        events.append({k: v for k, v in sh.items() if k not in ("release", "end")} | {"event": "shot", "cause": None})

    if not events:
        return pd.DataFrame(columns=EVENT_COLUMNS), possession
    ev = pd.DataFrame(events).reindex(columns=EVENT_COLUMNS)
    ev["time_s"] = (ev.frame / fps).round(3)
    ev["player_id"] = ev.player_id.fillna(NO_HOLDER).astype(int)
    ev["team"] = ev.team.fillna(NO_TEAM).astype(int)
    return ev.sort_values(["frame", "event"]).reset_index(drop=True), possession


def summarize(events: pd.DataFrame) -> dict:
    """Counts for diagnostics.json."""
    if events is None or not len(events):
        return {"possession_changes": 0, "shots": 0, "makes": 0, "makes_confirmed": 0, "replay_suspects": 0}
    shots = events[events.event == "shot"]
    made = shots[shots.made.astype(bool)]
    return {"possession_changes": int((events.event == "possession_change").sum()),
            "change_causes": events[events.event == "possession_change"].cause.value_counts().to_dict(),
            "offensive_rebounds": int((events.event == "offensive_rebound").sum()),
            "shots": int(len(shots)), "makes": int(len(made)),
            "makes_confirmed": int(made.confirmed.astype(bool).sum()),
            "replay_suspects": int(made.replay_suspect.astype(bool).sum()),
            "points_by_team": made[~made.replay_suspect.astype(bool)].groupby("team").points.sum().to_dict()}
