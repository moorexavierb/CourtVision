"""The official play-by-play joined onto the tracking data: every action at its moment in the
video, matched to what the tracker saw, with who was on the court and who had the ball.

``pbp.merge`` places each official action coarsely: the samples where the decoded game clock shows
its period and time (a whole second above the last minute, tenths below; the whole stoppage when
the clock was stopped). This module goes on from there:

1. **One moment per action** (``sample``, ``time_s``, ``frame``, ``placed_by``):

   * ``score bug``: a basket or a made free throw, where the bug's score changed to the action's
     score, ``bug_lag_s`` earlier (the bug updates a moment after the ball goes in);
   * ``tracked event``: an action matched to a detected shot, rebound or steal (step 2) moves to
     the detected event's frame, which is exact to the video frame;
   * ``game clock``: a live-ball action (a missed shot, a rebound, a steal, a block) in the middle
     of the second the clock showed its time (the play-by-play's own resolution);
   * ``clock stop``: an action that stops the clock (a foul, a violation, a turnover out of bounds,
     a timeout, a held ball) where the clock stopped; ``clock restart``: a rebound of a missed
     last free throw, where the clock started again;
   * ``stoppage order``: substitutions, missed free throws and the like, spread in play-by-play
     order between the placed actions around them within the stoppage.

   The video runs forward, so placements must follow the play-by-play's order. The longest run of
   placements that does is kept; the others (a misread clock, a replay) are spread again between
   their neighbours, or left out (``out of order``).
2. **Matching** detected events to official actions, one to one, closest first, within
   ``match_window_s`` (turnovers a second more: the tracker sees the change of control, which
   comes after the whistle or the steal): a detected shot to a field goal or free throw, an
   offensive rebound to an offensive rebound, a possession change by defensive rebound to a
   defensive rebound, one by steal or turnover to a turnover. A different team costs 2 s and a
   different result (made, missed) 1 s, so the right pair wins when several are close.
3. **Which jersey is which team**: matched made shots vote (the shooter's jersey team against the
   scoring team), together with the score bug's baskets (gamestate.jersey_sides).
4. **Names for tracked players**: a matched shot names its shooter, a rebound its rebounder, a
   steal its stealer, when the jersey team agrees. Votes per tracked player id; the name with
   at least 60% of an id's votes is its ``player_name``. Tracked ids restart at camera cuts, so
   one real player gets named on several ids.
5. **Official possession and lineups at every sample** (``pbp_possession``, ``away_on_court``,
   ``home_on_court``, ``pbp_event``): from the last action at or before the sample (lineups.py for
   the fives).
6. **Checks** (``summary``, the workbook's Game sheet): official baskets in the video the tracker
   found and the other way round, made/missed and two/three agreement, shot distance error, how
   often the tracked possession agrees with the official one, timing offsets.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import lineups as lineups_mod
from .gamestate import clock_text
from .pbp import game_key

WHISTLE = {"foul", "violation", "turnover", "timeout", "jump_ball", "ejection"}
# pbp_aligned.csv's (and the workbook's Play-by-play sheet's) first columns; the rest follow
PBP_FRONT = ["period", "game_clock", "time_s", "sample", "frame", "team", "jersey_team", "action", "sub_type", "made",
             "points", "player", "description", "assist", "steal", "block", "foul_drawn", "sub_in", "sub_out",
             "score_away", "score_home", "possession_after", "placed_by", "tracked_event", "tracked_player_id",
             "tracked_dt_s", "away_on_court", "home_on_court", "lineup_ok", "clock_s", "side"]
LIVE = {"shot", "rebound", "steal", "block"}
FT_TO_M = 0.3048
NAME_SHARE = 0.6


@dataclass
class Join:
    pbp: pd.DataFrame                  # every official action: video sample, match, lineups, possession
    events: pd.DataFrame               # detected events with the official action each matched
    per_sample: pd.DataFrame           # sample, pbp_possession, pbp_event, away_on_court, home_on_court
    names: pd.DataFrame                # tracked player id -> name (votes)
    stints: pd.DataFrame               # lineups.py stints, with video samples
    jersey_sides: dict = field(default_factory=dict)   # {"0": {"side", "team", "votes", "of"}, ...}
    summary: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- official possession

def _other(teams: list[str], t) -> Optional[str]:
    return next((x for x in teams if x != t), None) if isinstance(t, str) else None


def official_possession(df: pd.DataFrame) -> pd.Series:
    """The team with the ball (tricode) after each action, by the rules of team control: a basket,
    the last of a set of free throws (made), a defensive rebound, a turnover or steal hand the
    ball over; a missed shot keeps it until the rebound; technical free throws don't change it,
    and after flagrant or clear-path free throws the shooting team keeps the ball. At a period's
    start and after a jump ball the team is the one whose next shot, turnover or free throw shows
    it had the ball. The live data feed's own ``possession`` field wins where it is given."""
    teams = lineups_mod.teams_of(df)
    out: list[Optional[str]] = []
    cur: Optional[str] = None
    last_ft_miss_pending = False      # a missed free throw that is not the last: its "rebound" is a placeholder
    for r in df.itertuples():
        a, t = r.action, r.team if isinstance(r.team, str) else None
        text = f"{r.sub_type or ''} {r.description or ''}".lower()
        if a == "period" and ("start" in text or r.clock_s == lineups_mod.period_length(int(r.period or 1))):
            cur = None
        elif a == "jump_ball":
            cur = None
        elif a == "shot" and t:
            cur = _other(teams, t) if r.made else t
            last_ft_miss_pending = False
        elif a == "free_throw" and t:
            if "technical" in text:
                pass
            else:
                last = not (pd.notna(r.ft_n) and pd.notna(r.ft_of)) or int(r.ft_n) >= int(r.ft_of)
                keeps = "flagrant" in text or "clear path" in text
                if last and r.made and not keeps:
                    cur = _other(teams, t)
                else:
                    cur = t
                last_ft_miss_pending = (not r.made) and not last
        elif a == "rebound" and t:
            if not last_ft_miss_pending:
                cur = t
            last_ft_miss_pending = False
        elif a == "turnover" and t and "no turnover" not in text:
            cur = _other(teams, t)
        elif a == "steal" and t:
            cur = t
        pt = getattr(r, "possession_team", None)
        if isinstance(pt, str) and pt:
            cur = pt
        out.append(cur)
    # unknown stretches (a period's start, after a jump ball) take the team of the next decisive action
    reveals = np.full(len(df), None, dtype=object)
    for k, r in enumerate(df.itertuples()):
        if r.action in ("shot", "turnover") and isinstance(r.team, str):
            reveals[k] = r.team
        elif r.action == "free_throw" and isinstance(r.team, str) and "technical" not in str(r.sub_type).lower():
            reveals[k] = r.team
    vals = np.array(out, dtype=object)
    per = df.period.to_numpy()
    carry, period = None, None
    for k in range(len(vals) - 1, -1, -1):
        if per[k] != period:
            carry, period = None, per[k]
        if reveals[k] is not None:
            carry = reveals[k]
        if vals[k] is None:
            vals[k] = carry
    return pd.Series(vals, index=df.index, dtype=object)


def offensive_rebounds(df: pd.DataFrame) -> pd.Series:
    """For each rebound: True offensive (the shooting team's), False defensive, NA for the
    placeholder after a missed free throw that is not the last."""
    out = pd.Series(pd.NA, index=df.index, dtype="boolean")
    shooter, pending = None, False
    for i, r in zip(df.index, df.itertuples()):
        if r.action == "shot" and not r.made:
            shooter, pending = r.team, False
        elif r.action == "free_throw" and not r.made:
            shooter = r.team
            pending = pd.notna(r.ft_n) and pd.notna(r.ft_of) and int(r.ft_n) < int(r.ft_of)
        elif r.action == "rebound":
            if not pending and isinstance(r.team, str) and isinstance(shooter, str):
                out[i] = r.team == shooter
            pending = False
        elif r.action == "period":
            shooter, pending = None, False
    return out


# --------------------------------------------------------------------------- placement

def _lnds(vals: np.ndarray) -> np.ndarray:
    """Mask of a longest non-decreasing subsequence."""
    tails, tails_i = [], []
    prev = np.full(len(vals), -1)
    for i, v in enumerate(vals):
        pos = bisect.bisect_right(tails, v)
        if pos == len(tails):
            tails.append(v)
            tails_i.append(i)
        else:
            tails[pos], tails_i[pos] = v, i
        prev[i] = tails_i[pos - 1] if pos > 0 else -1
    keep = np.zeros(len(vals), bool)
    k = tails_i[-1] if tails_i else -1
    while k >= 0:
        keep[k] = True
        k = prev[k]
    return keep


def score_change(values: np.ndarray, target: float, lo: int, hi: int) -> Optional[int]:
    """First sample in [lo, hi] where a score read from the bug reaches target, coming from below
    (NaN: no bug read there)."""
    lo, hi = max(lo, 0), min(hi, len(values) - 1)
    if hi < lo:
        return None
    seg = values[:hi + 1]
    valid = np.flatnonzero(~np.isnan(seg))
    if not len(valid):
        return None
    i0 = np.searchsorted(valid, lo)
    for j in range(max(i0, 1), len(valid)):
        p, q = valid[j - 1], valid[j]
        if seg[p] < target <= seg[q]:
            return int(q)
    return None


def place(pbp: pd.DataFrame, state: pd.DataFrame, hz: float, bug_lag_s: float = 1.0,
          anchors: Optional[dict[int, int]] = None) -> tuple[np.ndarray, np.ndarray]:
    """(sample per action (NaN = not in the video), how it was placed). pbp: pbp.merge's aligned
    table (sample_start, sample_end); state: the game state per sample after the merge (its
    ``bug+pbp`` scores are the bug's own reads); anchors: {action position: sample} from matched
    tracked events, which win."""
    n = len(pbp)
    sample = np.full(n, np.nan)
    how = np.full(n, None, dtype=object)
    s0 = pbp.sample_start.to_numpy(float)
    s1 = pbp.sample_end.to_numpy(float)
    m = len(state)
    running = state.clock_running.astype("boolean").fillna(False).to_numpy(bool) if m else np.zeros(0, bool)
    src = state.game_state_source.astype(object).to_numpy() if m else np.zeros(0, object)
    from_bug = src == "bug+pbp"
    bug = {s: np.where(from_bug, pd.to_numeric(state[f"{s}_score"], errors="coerce").to_numpy(float), np.nan)
           for s in ("away", "home")} if m else {}
    lag = int(round(bug_lag_s * hz))
    window: dict[int, tuple[int, int]] = {}
    stopped_in: set[tuple[int, int]] = set()     # windows where a dead-ball action was already placed or seen
    actions = pbp.action.to_numpy(object)
    for i in range(n):
        if np.isnan(s0[i]):
            continue
        lo, hi = int(s0[i]), int(s1[i])
        window[i] = (lo, hi)
        # the window's running stretches: before the clock stopped (run_a) and after it restarted (run_b)
        live = np.flatnonzero(running[lo:hi + 1]) + lo
        segs = np.split(live, np.flatnonzero(np.diff(live) != 1) + 1) if len(live) else []
        dead = np.flatnonzero(~running[lo:hi + 1]) + lo
        run_a = segs[0] if segs and (not len(dead) or segs[0][0] < dead[0]) else np.zeros(0, int)
        stop = dead[dead > run_a[-1]] if len(run_a) else dead          # where the clock stopped
        run_b = segs[-1] if segs and len(dead) and segs[-1][0] > dead[0] else np.zeros(0, int)
        after_stop = (lo, hi) in stopped_in
        a = actions[i]
        if a in WHISTLE or a in ("free_throw", "substitution", "instant_replay"):
            stopped_in.add((lo, hi))
        r = pbp.iloc[i]
        if anchors and i in anchors and lo - hz / 2 <= anchors[i] <= hi + hz / 2:
            # the tracked moment, when it agrees with the clock (a possession change is seen only
            # once the new team has held the ball a moment: then the clock's second is closer)
            sample[i], how[i] = anchors[i], "tracked event"
            continue
        side = r.side if isinstance(r.side, str) else None
        if a in ("shot", "free_throw") and r.made and side in bug:
            target = float(r[f"score_{side}"])
            k = score_change(bug[side], target, lo - int(2 * hz), hi + int(8 * hz))
            if k is not None:
                sample[i], how[i] = min(max(k - lag, lo), hi), "score bug"
                continue
            seen = bug[side][lo:hi + 1]
            seen = seen[~np.isnan(seen)]
            # the bug shows the score before this basket until the video ends, or after it from the
            # start: the basket is not in the video, though its clock time is
            if len(seen) and ((seen[-1] < target and hi + 8 * hz >= m - 1) or (seen[0] >= target and lo - 2 * hz <= 0)):
                del window[i]
                how[i] = "not in the video"
                continue
        if a == "period":
            sample[i], how[i] = lo, "game clock"
        elif a in WHISTLE and not after_stop:
            if len(stop):
                sample[i], how[i] = stop[0], "clock stop"
            elif len(run_a):
                sample[i], how[i] = int(round((run_a[0] + run_a[-1]) / 2)), "game clock"
        elif a in LIVE:
            if not after_stop and len(run_a):
                sample[i], how[i] = int(round((run_a[0] + run_a[-1]) / 2)), "game clock"
            elif after_stop and a == "rebound":       # a missed last free throw: the clock starts on the rebound
                sample[i], how[i] = (run_b[0] if len(run_b) else hi), "clock restart"

    # a steal or a block goes with its turnover or shot (the row before it, at the same time), and
    # an official timeout with the team timeout before it (one break)
    per, clk = pbp.period.to_numpy(), pbp.clock_s.to_numpy(float)
    pairs = {"steal": ("turnover",), "block": ("shot",), "timeout": ("timeout",)}
    companion = {i: i - 1 for i in range(1, n) if actions[i] in pairs and i in window
                 and actions[i - 1] in pairs[actions[i]] and per[i] == per[i - 1] and clk[i] == clk[i - 1]
                 and (actions[i] != "timeout" or not np.isnan(sample[i - 1]))}
    for i in companion:
        sample[i], how[i] = np.nan, None
    for _ in range(2):
        placed = np.flatnonzero(~np.isnan(sample))
        for i in placed[~_lnds(sample[placed])]:
            sample[i], how[i] = np.nan, None
        for i, b in companion.items():
            sample[i], how[i] = sample[b], how[b]
        _spread(sample, how, window, hz)
    placed = np.flatnonzero(~np.isnan(sample))
    bad = placed[~_lnds(sample[placed])]
    sample[bad] = np.nan
    for i in window:
        if np.isnan(sample[i]):
            how[i] = "out of order"
    return sample, how


def _spread(sample: np.ndarray, how: np.ndarray, window: dict[int, tuple[int, int]], hz: float) -> None:
    """Unplaced actions in the video, in play-by-play order between the placed ones around them
    and inside their own clock window, evenly spaced."""
    n = len(sample)
    placed = np.flatnonzero(~np.isnan(sample))
    pos: dict[int, float] = {}
    for i, (lo, hi) in window.items():
        if not np.isnan(sample[i]):
            continue
        k = np.searchsorted(placed, i)
        a_i = placed[k - 1] if k > 0 else None
        b_i = placed[k] if k < len(placed) else None
        L = max(lo, sample[a_i]) if a_i is not None else lo
        H = min(hi, sample[b_i]) if b_i is not None else hi
        if L > H:
            continue
        group = [j for j in range(a_i + 1 if a_i is not None else 0, b_i if b_i is not None else n)
                 if window.get(j) == (lo, hi) and np.isnan(sample[j])]
        pos[i] = L + (H - L) * (group.index(i) + 1) / (len(group) + 1)
    for i, v in pos.items():
        sample[i] = round(v)
        how[i] = "stoppage order" if window[i][1] - window[i][0] > 1.5 * hz else "game clock"


# --------------------------------------------------------------------------- matching

def _candidates(ev, pbp: pd.DataFrame, off_reb: pd.Series) -> np.ndarray:
    """Positions of the official actions a detected event could be."""
    a = pbp.action.to_numpy(object)
    if ev.event == "shot":
        return np.flatnonzero(np.isin(a, ["shot", "free_throw"]))
    if ev.event == "offensive_rebound":
        return np.flatnonzero((a == "rebound") & (off_reb.fillna(False).to_numpy(bool)))
    if ev.event == "possession_change":
        if ev.cause == "defensive_rebound":
            return np.flatnonzero((a == "rebound") & (~off_reb.fillna(True).to_numpy(bool)))
        if ev.cause == "steal_or_turnover":
            return np.flatnonzero(a == "turnover")
    return np.zeros(0, int)


def match(events: pd.DataFrame, pbp: pd.DataFrame, sample: np.ndarray, hz: float, fps: float,
          jersey_side: Optional[dict[int, str]] = None, window_s: float = 3.0, made_only: bool = False
          ) -> list[tuple[int, int, float, bool]]:
    """[(event position, action position, detected minus official in s, team agrees)], one to one,
    closest first (see the module docstring for the costs)."""
    if events is None or not len(events) or not len(pbp):
        return []
    off_reb = offensive_rebounds(pbp)
    teams = lineups_mod.teams_of(pbp)
    side_of = {t: s for s, t in (pbp.attrs.get("teams") or {}).items()}
    pairs = []
    ev_s = events.frame.to_numpy(float) / fps * hz
    for e, ev in enumerate(events.itertuples()):
        if ev.event not in ("shot", "offensive_rebound", "possession_change"):
            continue
        if made_only and not (ev.event == "shot" and bool(ev.made)):
            continue
        cand = _candidates(ev, pbp, off_reb)
        cand = cand[~np.isnan(sample[cand])] if len(cand) else cand
        if not len(cand):
            continue
        win = (window_s + (1.0 if ev.event == "possession_change" and ev.cause == "steal_or_turnover" else 0.0)) * hz
        dt = ev_s[e] - sample[cand]
        near = np.abs(dt) <= win
        for p, d in zip(cand[near], dt[near]):
            r = pbp.iloc[p]
            if made_only and not bool(r.made):
                continue
            acting = r.team if not (ev.event == "possession_change" and ev.cause == "steal_or_turnover") \
                else _other(teams, r.team)
            agree = True
            if jersey_side and ev.team in jersey_side and isinstance(acting, str):
                agree = jersey_side[ev.team] == side_of.get(acting)
            cost = abs(d) / hz + (0.0 if agree else 2.0)
            if ev.event == "shot" and r.made is not None and bool(ev.made) != bool(r.made):
                cost += 1.0
            pairs.append((cost, e, int(p), float(d) / hz, agree))
    pairs.sort()
    used_e, used_p, out = set(), set(), []
    for cost, e, p, d, agree in pairs:
        if e in used_e or p in used_p:
            continue
        used_e.add(e)
        used_p.add(p)
        out.append((e, p, round(d, 2), agree))
    return out


def jersey_votes(events: pd.DataFrame, pbp: pd.DataFrame, pairs) -> dict[int, dict[str, int]]:
    """{jersey team: {side: made shots}} from matched made shots."""
    side_of = {t: s for s, t in (pbp.attrs.get("teams") or {}).items()}
    votes: dict[int, dict[str, int]] = {}
    for e, p, _, _ in pairs:
        ev, r = events.iloc[e], pbp.iloc[p]
        s = side_of.get(r.team)
        if ev.event == "shot" and bool(ev.made) and bool(r.made) and int(ev.team) in (0, 1) and s:
            votes.setdefault(int(ev.team), {}).setdefault(s, 0)
            votes[int(ev.team)][s] += 1
    return votes


def decide_sides(votes: dict[int, dict[str, int]], bug_sides: Optional[dict] = None, min_votes: int = 2,
                 min_share: float = 0.75) -> dict[int, dict]:
    """{jersey team: {"side", "votes", "of"}} from the made-shot votes plus the score bug's (gamestate.jersey_sides).
    Both teams on one side, or no clear majority: {}. One team decided: the other is the other side."""
    total: dict[int, dict[str, int]] = {t: dict(v) for t, v in votes.items()}
    for t, d in (bug_sides or {}).items():
        total.setdefault(int(t), {}).setdefault(d["side"], 0)
        total[int(t)][d["side"]] += int(d["votes"])
        rest = int(d["of"]) - int(d["votes"])
        if rest:
            o = "home" if d["side"] == "away" else "away"
            total[int(t)][o] = total[int(t)].get(o, 0) + rest
    out = {}
    for t, v in total.items():
        if not v:
            continue
        side, n = max(v.items(), key=lambda kv: kv[1])
        of = sum(v.values())
        if n >= min_votes and n / of >= min_share:
            out[t] = {"side": side, "votes": n, "of": of}
    if len({d["side"] for d in out.values()}) < len(out):
        return {}
    if len(out) == 1:
        (t, d), = out.items()
        out[1 - t] = {"side": "home" if d["side"] == "away" else "away", "votes": 0, "of": 0}
    return out


# --------------------------------------------------------------------------- names

def name_players(events: pd.DataFrame, pbp: pd.DataFrame, pairs, jersey_side: dict[int, str],
                 names: dict[int, str]) -> pd.DataFrame:
    """Tracked player id -> the official player, by vote over the matched events."""
    teams = lineups_mod.teams_of(pbp)
    side_of = {t: s for s, t in (pbp.attrs.get("teams") or {}).items()}
    votes: dict[int, dict[int, int]] = {}
    team_of: dict[int, int] = {}
    for e, p, _, _ in pairs:
        ev, r = events.iloc[e], pbp.iloc[p]
        pid = int(ev.player_id) if pd.notna(ev.player_id) else -1
        if pid < 0:
            continue
        if ev.event == "possession_change" and ev.cause == "steal_or_turnover":
            person, team = r.steal_id, _other(teams, r.team)
        else:
            person, team = r.person_id, r.team
        if person is None or pd.isna(person) or not isinstance(team, str):
            continue
        if jersey_side and int(ev.team) in jersey_side and jersey_side[int(ev.team)] != side_of.get(team):
            continue
        votes.setdefault(pid, {}).setdefault(int(person), 0)
        votes[pid][int(person)] += 1
        team_of[pid] = int(ev.team)
    rows = []
    for pid, v in votes.items():
        person, n = max(v.items(), key=lambda kv: kv[1])
        of = sum(v.values())
        rows.append({"player_id": pid, "team": team_of.get(pid, -1),
                     "player_name": names.get(person, str(person)) if n / of >= NAME_SHARE else None,
                     "person_id": person if n / of >= NAME_SHARE else None, "name_votes": n, "votes_total": of,
                     "candidates": "; ".join(f"{names.get(k, k)} ({c})" for k, c in sorted(v.items(), key=lambda kv: -kv[1]))})
    cols = ["player_id", "team", "player_name", "person_id", "name_votes", "votes_total", "candidates"]
    return pd.DataFrame(rows, columns=cols).sort_values("player_id").reset_index(drop=True) if rows else pd.DataFrame(columns=cols)


# --------------------------------------------------------------------------- per sample

def last_action(pbp: pd.DataFrame, sample: np.ndarray, state: pd.DataFrame) -> np.ndarray:
    """For each 10 Hz sample, the position of the last official action that has happened by then
    (-1: none, or the game clock is unknown there): placed at or before the sample, or earlier in
    game time than the clock shows."""
    n = len(state)
    per = pd.to_numeric(state.period, errors="coerce").to_numpy(float)
    clk = np.rint(pd.to_numeric(state.game_clock_s, errors="coerce").to_numpy(float) * 10)
    known = ~np.isnan(per) & ~np.isnan(clk)
    K = np.maximum.accumulate(game_key(pbp.period.to_numpy(float), np.rint(pbp.clock_s.fillna(0).to_numpy(float) * 10)))
    g = np.where(known, game_key(np.nan_to_num(per), np.nan_to_num(clk)), -np.inf)
    by_key = np.searchsorted(K, g, "left") - 1
    placed = np.flatnonzero(~np.isnan(sample))
    ps = sample[placed]
    ps = np.maximum.accumulate(ps) if len(ps) else ps
    k = np.searchsorted(ps, np.arange(n), "right") - 1
    by_place = np.where(k >= 0, placed[np.clip(k, 0, None)] if len(placed) else -1, -1)
    out = np.maximum(by_key, by_place)
    out[~known] = -1
    return out


def per_sample(pbp: pd.DataFrame, sample: np.ndarray, state: pd.DataFrame, possession: pd.Series,
               on_court: pd.DataFrame) -> pd.DataFrame:
    """sample, pbp_possession (tricode), pbp_event (the official actions placed at the sample),
    away_on_court, home_on_court (names)."""
    n = len(state)
    idx = last_action(pbp, sample, state)
    has = idx >= 0
    take = lambda arr: np.where(has, np.asarray(arr, dtype=object)[np.clip(idx, 0, None)], None) if len(arr) else np.full(n, None)
    out = pd.DataFrame({"sample": np.arange(n)})
    out["pbp_possession"] = take(possession.to_numpy(object))
    labels: dict[int, list[str]] = {}
    for p in np.flatnonzero(~np.isnan(sample)):
        r = pbp.iloc[p]
        if r.action in ("period", "game") and not str(r.description or "").strip():
            continue
        text = str(r.description or r.action)
        labels.setdefault(int(sample[p]), []).append(f"{r.team}: {text}" if isinstance(r.team, str) else text)
    ev = np.full(n, None, dtype=object)
    for s, ls in labels.items():
        if 0 <= s < n:
            ev[s] = "; ".join(ls)
    out["pbp_event"] = ev
    for side in ("away", "home"):
        col = f"{side}_on_court"
        out[col] = take(on_court[col].to_numpy(object)) if col in on_court else None
    return out


# --------------------------------------------------------------------------- checks

def _possession_agreement(tracked: np.ndarray, official_side: np.ndarray, jersey_side: dict[int, str], hz: float,
                          margin_s: float = 2.0) -> Optional[float]:
    """Share of samples where the tracked possession (jersey team) is the official team, away from
    changes of either (within margin_s the two may differ by the tracker's control delay)."""
    if not jersey_side or tracked is None or not len(tracked):
        return None
    side = np.array([jersey_side.get(int(t)) if t in (0, 1) else None for t in tracked], dtype=object)
    off = np.asarray(official_side, dtype=object)
    near = np.zeros(len(side), bool)
    m = int(round(margin_s * hz))
    for arr in (side, off):
        ch = np.flatnonzero(arr[1:] != arr[:-1]) + 1
        for c in ch:
            near[max(c - m, 0):c + m + 1] = True
    both = np.array([a is not None and b is not None for a, b in zip(side, off)]) & ~near
    if both.sum() < 10 * hz:
        return None
    return round(float((side[both] == off[both]).mean()), 3)


def checks(events: pd.DataFrame, pbp: pd.DataFrame, pairs, sample: np.ndarray, hz: float) -> dict:
    """The agreement numbers for the summary."""
    in_video = ~np.isnan(sample)
    by_p = {p: (e, d, agree) for e, p, d, agree in pairs}
    a = pbp.action.to_numpy(object)
    made = pbp.made.fillna(False).astype(bool).to_numpy() if len(pbp) else np.zeros(0, bool)
    fg_made = np.flatnonzero((a == "shot") & made & in_video)
    fg = np.flatnonzero((a == "shot") & in_video)
    out = {"official_actions_in_video": int(in_video.sum()),
           "official_baskets_in_video": int(len(fg_made)),
           "official_baskets_found": int(sum(1 for p in fg_made if p in by_p)),
           "official_shots_in_video": int(len(fg)),
           "official_shots_found": int(sum(1 for p in fg if p in by_p))}
    if events is not None and len(events):
        shots = events[events.event == "shot"]
        dm = shots[shots.made.astype(bool) & ~shots.replay_suspect.fillna(False).astype(bool)]
        action_of = {e: p for e, p, _, _ in pairs}
        out["tracked_makes"] = int(len(dm))
        out["tracked_makes_official"] = int(sum(1 for e in dm.index if e in action_of
                                                and bool(pbp.made.iloc[action_of[e]])))
        sm = [(events.iloc[e], pbp.iloc[p]) for e, p, _, _ in pairs if events.iloc[e].event == "shot"]
        if sm:
            out["shot_result_agreement"] = round(float(np.mean([bool(ev.made) == bool(r.made) for ev, r in sm])), 3)
            fgm = [(ev, r) for ev, r in sm if r.action == "shot" and bool(ev.made) and bool(r.made)]
            if fgm:
                out["points_agreement"] = round(float(np.mean([int(ev.points) == int(r.points) for ev, r in fgm])), 3)
            err = [abs(float(ev.shot_distance_m) - float(r.shot_distance_ft) * FT_TO_M) for ev, r in sm
                   if r.action == "shot" and pd.notna(ev.shot_distance_m) and pd.notna(r.shot_distance_ft)]
            if err:
                out["shot_distance_error_m"] = round(float(np.median(err)), 2)
            out["free_throws_matched"] = int(sum(1 for _, r in sm if r.action == "free_throw"))
        out["team_agreement"] = round(float(np.mean([agree for _, _, _, agree in pairs])), 3) if pairs else None
        offs: dict[str, list[float]] = {}
        for e, p, d, _ in pairs:
            ev = events.iloc[e]
            key = ev.event if ev.event != "possession_change" else f"possession_change {ev.cause}"
            offs.setdefault(key, []).append(d)
        out["matched"] = {k: len(v) for k, v in offs.items()}
        out["offset_s_median"] = {k: round(float(np.median(v)), 2) for k, v in offs.items()}
    return out


# --------------------------------------------------------------------------- all of it

def join(pbp: pd.DataFrame, state: pd.DataFrame, events: Optional[pd.DataFrame], hz: float, fps: float,
         tracked_possession: Optional[np.ndarray] = None, bug_sides: Optional[dict] = None,
         starters_override: Optional[dict] = None, game_starters: Optional[dict] = None,
         bug_lag_s: float = 1.0, match_window_s: float = 3.0) -> Join:
    """The whole join. pbp: pbp.merge's aligned table; state: the merged game state per sample;
    events: the detected events (events.py, with timeouts); tracked_possession: the jersey team in
    possession per sample (tracking_wide.possession_team); bug_sides: gamestate.jersey_sides."""
    pbp = pbp.reset_index(drop=True)
    events = events.reset_index(drop=True) if events is not None else pd.DataFrame()
    n_s = len(state)

    # 1. placement from the clock and the bug, 2.-3. matching and which jersey is which team
    sample, how = place(pbp, state, hz, bug_lag_s)
    first = match(events, pbp, sample, hz, fps, None, match_window_s, made_only=True)
    sides = decide_sides(jersey_votes(events, pbp, first), bug_sides)
    jersey_side = {t: d["side"] for t, d in sides.items()}
    pairs = match(events, pbp, sample, hz, fps, jersey_side, match_window_s)
    # matched actions move to the tracked moment, the rest are placed again around them
    anchors = {p: int(round(float(events.frame.iloc[e]) / fps * hz)) for e, p, _, _ in pairs}
    anchors = {p: min(max(s, 0), max(n_s - 1, 0)) for p, s in anchors.items()}
    sample, how = place(pbp, state, hz, bug_lag_s, anchors)

    # 4. names, lineups, possession
    starts, sources = lineups_mod.starters(pbp, starters_override, game_starters)
    on_court, stints = lineups_mod.track(pbp, starts, sources)
    names = lineups_mod.names(pbp)
    named = name_players(events, pbp, pairs, jersey_side, names)
    poss = official_possession(pbp)

    # the play-by-play table
    out = pbp.copy()
    out["sample"] = pd.array([int(s) if not np.isnan(s) else pd.NA for s in sample], dtype="Int64")
    out["time_s"] = (sample / hz).round(3)
    out["frame"] = pd.array([int(round(s / hz * fps)) if not np.isnan(s) else pd.NA for s in sample], dtype="Int64")
    out["placed_by"] = how
    out["possession_after"] = poss.to_numpy(object)
    inv = {s: t for t, s in jersey_side.items()}
    side_of = {t: s for s, t in (pbp.attrs.get("teams") or {}).items()}
    out["jersey_team"] = pd.array([inv.get(side_of.get(t)) if isinstance(t, str) else pd.NA for t in out.team], dtype="Int64")
    out["tracked_event"] = pd.array([pd.NA] * len(out), dtype="Int64")
    out["tracked_player_id"] = pd.array([pd.NA] * len(out), dtype="Int64")
    out["tracked_dt_s"] = np.nan
    for e, p, d, _ in pairs:
        out.at[p, "tracked_event"] = e
        pid = events.player_id.iloc[e]
        out.at[p, "tracked_player_id"] = int(pid) if pd.notna(pid) and int(pid) >= 0 else pd.NA
        out.at[p, "tracked_dt_s"] = d
    for c in ("away_on_court", "home_on_court", "lineup_ok"):
        if c in on_court:
            out[c] = on_court[c].to_numpy(object if c != "lineup_ok" else bool)
    out["game_clock"] = [clock_text(round(c * 10)) if pd.notna(c) else None for c in out.clock_s]
    front = [c for c in PBP_FRONT if c in out.columns]
    out = out[front + [c for c in out.columns if c not in front]]
    out.attrs = dict(pbp.attrs)

    # the detected events with the official action each matched
    ev = events.copy()
    if len(ev):
        for c, dtype in [("pbp_order", "Int64"), ("pbp_action", object), ("pbp_player", object),
                         ("pbp_description", object), ("pbp_made", "boolean"), ("pbp_points", "Int64"),
                         ("pbp_dt_s", float), ("team_agrees", "boolean")]:
            ev[c] = pd.Series([pd.NA] * len(ev), dtype=dtype) if dtype != float else np.nan
        for e, p, d, agree in pairs:
            r = pbp.iloc[p]
            who = r.steal if ev.event.iloc[e] == "possession_change" and ev.cause.iloc[e] == "steal_or_turnover" else r.player
            ev.at[e, "pbp_order"] = int(r.order) if pd.notna(r.order) else pd.NA
            ev.at[e, "pbp_action"] = r.action
            ev.at[e, "pbp_player"] = who if isinstance(who, str) else None
            ev.at[e, "pbp_description"] = r.description
            ev.at[e, "pbp_made"] = bool(r.made) if r.made is not None and pd.notna(r.made) else pd.NA
            if r.action in ("shot", "free_throw") and pd.notna(r.points):
                ev.at[e, "pbp_points"] = int(r.points)
            ev.at[e, "pbp_dt_s"] = d
            ev.at[e, "team_agrees"] = bool(agree)
        # timeouts are official actions already (pbp.merge): they take the placed moment
        if "pbp_order" in events and (ev.event == "timeout").any():
            pos_of = {o: k for k, o in enumerate(pbp.order)}
            for i in ev.index[(ev.event == "timeout") & events.pbp_order.notna()]:
                p = pos_of.get(events.pbp_order.at[i])
                if p is None:
                    continue
                ev.at[i, "pbp_order"] = int(pbp.order.iloc[p])
                ev.at[i, "pbp_action"] = "timeout"
                ev.at[i, "pbp_description"] = pbp.description.iloc[p]
                out.at[p, "tracked_event"] = i
                if not np.isnan(sample[p]):
                    ev.at[i, "frame"] = int(round(sample[p] / hz * fps))
                    ev.at[i, "time_s"] = round(sample[p] / hz, 3)
        if len(named):
            nm = dict(zip(named.player_id, named.player_name))
            ev["player_name"] = [nm.get(int(p)) if pd.notna(p) and int(p) >= 0 else None for p in ev.player_id]
        else:
            ev["player_name"] = None
        ev = ev.sort_values(["frame", "event"], kind="stable").reset_index(drop=True)

    # per sample
    ps = per_sample(pbp, sample, state, poss, on_court)

    # stints in the video
    if len(stints):
        starts_s = [sample[int(i)] if int(i) < len(sample) else np.nan for i in stints.start_order]
        stints = stints.assign(video_start_s=np.round(np.array(starts_s, float) / hz, 1))

    # 6. checks
    summary = checks(events if len(events) else None, pbp, pairs, sample, hz)
    official_side = np.array([side_of.get(t) if isinstance(t, str) else None for t in ps.pbp_possession], dtype=object)
    summary["possession_agreement"] = _possession_agreement(
        np.asarray(tracked_possession)[:n_s] if tracked_possession is not None else None, official_side, jersey_side, hz)
    summary["placed_by"] = pd.Series(how[~pd.isna(how)]).value_counts().to_dict() if len(how) else {}
    summary["jersey_sides"] = {str(t): {**d, "team": (pbp.attrs.get("teams") or {}).get(d["side"])} for t, d in sides.items()}
    summary["lineups"] = {"starters": {str(p): v for p, v in sources.items()},
                          "actions_with_both_fives": round(float(out.lineup_ok.mean()), 3) if "lineup_ok" in out and len(out) else 0.0,
                          "stints": int(len(stints))}
    summary["named_players"] = int(named.player_name.notna().sum()) if len(named) else 0
    summary["names"] = sorted({n for n in named.player_name.dropna()}) if len(named) else []
    return Join(out, ev, ps, named, stints, {str(t): d for t, d in summary["jersey_sides"].items()}, summary)


PER_SAMPLE_COLUMNS = ["pbp_possession", "pbp_event", "away_on_court", "home_on_court"]


def attach_wide(wide: pd.DataFrame, per: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The official columns in tracking_wide.csv, after the game state (before the player slots)."""
    if per is None or wide is None:
        return wide
    cols = [c for c in PER_SAMPLE_COLUMNS if c in per]
    w = wide.drop(columns=[c for c in cols if c in wide.columns]).join(per.set_index("sample")[cols], on="sample")
    from .gamestate import DATASET_COLUMNS
    present = [c for c in DATASET_COLUMNS if c in w.columns]
    after = present[-1] if present else ("event" if "event" in w.columns else "frame")
    order = [c for c in w.columns if c not in cols]
    k = order.index(after) + 1
    return w[order[:k] + cols + order[k:]]


def attach_names(table: pd.DataFrame, names: Optional[pd.DataFrame]) -> pd.DataFrame:
    """player_name on the long table's player rows (empty where the id was not named)."""
    if table is None or names is None:
        return table
    nm = {int(p): n for p, n in zip(names.player_id, names.player_name) if isinstance(n, str)}
    out = table.copy()
    ids = pd.to_numeric(out.id, errors="coerce")
    out["player_name"] = [nm.get(int(i)) if o == "player" and pd.notna(i) else None for o, i in zip(out.object, ids)]
    return out


def summary_line(s: dict) -> str:
    """One line for diagnostics.report."""
    if not s:
        return ""
    parts = []
    if "official_baskets_in_video" in s:
        parts.append(f"{s.get('official_baskets_found', 0)} of {s['official_baskets_in_video']} official baskets in the "
                     f"video found by the tracker")
    if s.get("tracked_makes") is not None:
        parts.append(f"{s.get('tracked_makes_official', 0)} of {s['tracked_makes']} tracked makes are official baskets "
                     f"or free throws")
    for k, name in [("shot_result_agreement", "made/missed agree"), ("points_agreement", "2/3 pt agree"),
                    ("possession_agreement", "possession agrees")]:
        if s.get(k) is not None:
            parts.append(f"{name} {s[k]:.0%}")
    if s.get("shot_distance_error_m") is not None:
        parts.append(f"shot distance off by {s['shot_distance_error_m']} m (median)")
    js = s.get("jersey_sides") or {}
    if js:
        parts.append(", ".join(f"jersey team {'AB'[int(t)]} = {d.get('team') or d['side']}" for t, d in sorted(js.items())))
    else:
        parts.append("which jersey is which team: unclear")
    lu = s.get("lineups") or {}
    if lu:
        parts.append(f"both fives known at {lu.get('actions_with_both_fives', 0):.0%} of actions")
    parts.append(f"{s.get('named_players', 0)} tracked ids named")
    return "official " + "; ".join(parts)
