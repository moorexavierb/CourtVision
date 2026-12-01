"""A scripted two minutes of a real-looking game, as NBA.com play-by-play (live data feed and stats
playbyplayv3), the game state a score bug would give, and the events the tracker would detect.

CLE (away, dark jerseys, tracked as team 1) at GSW (home, light jerseys, team 0), first quarter.
The video starts at the opening tip's whistle (video 0.0 s); the clock starts at 2.0 s.

    video s  clock  action
     2.0     12:00  jump ball Bogut vs T. Thompson, tip to Curry
    10.3     11:51  Curry 25' 3PT (Green assist)                     bug 0-3 at 11.2 s
    18.6     11:43  James misses a 12-footer, Green blocks it
    19.5     11:42  Bogut defensive rebound
    27.0     11:35  K. Thompson bad pass, Irving steal
    31.0     11:31  Green shooting foul on James: clock stops
    36.0            James free throw 1 of 2, made                      bug 1-3 at 36.6 s
    40.0            SUB: Iguodala for K. Thompson (GSW)
    44.0            James misses free throw 2 of 2
    48.0     11:31  Love offensive rebound: clock starts again
    50.5     11:28  Love 2' layup (James assist)                       bug 3-3 at 51.3 s
    60.0     11:19  technical foul on Jefferson (CLE, on the bench): clock stops
    63.0            Curry technical free throw, made                   bug 3-4 at 63.6 s
    66.0            clock starts
    75.0     11:10  Iguodala misses a 26' three
    76.2     11:08  T. Thompson (CLE) defensive rebound
    84.0     11:01  Smith 24' 3PT                                       bug 6-4 at 84.9 s
    90.0     10:55  GSW timeout: clock stops
    95.0            SUB: Shumpert for Smith (CLE)
   110.0            clock starts
   118.0     10:47  Curry 18' pull-up                                   bug 6-6 at 119.0 s

H. Barnes (GSW) starts and does nothing, so the play-by-play alone finds four GSW starters.
Two players are called Thompson, one on each team.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HZ, FPS, DURATION = 10.0, 30.0, 125.0
CLE, GSW = 1610612739, 1610612744
PLAYERS = {  # person id: (team, first, last)
    2544: ("CLE", "LeBron", "James"), 202681: ("CLE", "Kyrie", "Irving"), 201567: ("CLE", "Kevin", "Love"),
    2747: ("CLE", "JR", "Smith"), 202684: ("CLE", "Tristan", "Thompson"), 2210: ("CLE", "Richard", "Jefferson"),
    202697: ("CLE", "Iman", "Shumpert"),
    201939: ("GSW", "Stephen", "Curry"), 202691: ("GSW", "Klay", "Thompson"), 203110: ("GSW", "Draymond", "Green"),
    203084: ("GSW", "Harrison", "Barnes"), 101106: ("GSW", "Andrew", "Bogut"), 2738: ("GSW", "Andre", "Iguodala"),
    2733: ("GSW", "Shaun", "Livingston")}
STARTERS = {"CLE": [2544, 202681, 201567, 2747, 202684], "GSW": [201939, 202691, 203110, 203084, 101106]}
TRACKED = {201939: 11, 202691: 12, 203110: 13, 203084: 14, 101106: 15, 2738: 16,      # GSW: jersey team 0
           2544: 21, 202681: 22, 201567: 23, 202684: 24, 2747: 25, 202697: 26}         # CLE: jersey team 1
JERSEY = {"GSW": 0, "CLE": 1}

# running clock stretches (video s): the clock shows 720 - elapsed running time
RUNNING = [(2.0, 31.0), (48.0, 60.0), (66.0, 90.0), (110.0, 1e9)]
BUG = [(11.2, 0, 3), (36.6, 1, 3), (51.3, 3, 3), (63.6, 3, 4), (84.9, 6, 4), (119.0, 6, 6)]


def clock_at(t: float) -> float:
    run = sum(max(0.0, min(t, b) - a) for a, b in RUNNING)
    return round(720.0 - run, 3)


def running_at(t: float) -> bool:
    return any(a <= t + 1e-9 < b for a, b in RUNNING)


def nm(pid: int) -> str:
    t, f, last = PLAYERS[pid]
    return f"{f[0]}. {last}"


def last(pid: int) -> str:
    return PLAYERS[pid][2]


# (video s, kind, team, person, extra) in order; the clock is clock_at(video s)
SCRIPT = [
    (0.0, "period_start", None, None, {}),
    (2.0, "jump", "GSW", 101106, {"other": 202684, "tip": 201939}),
    (10.3, "fg", "GSW", 201939, {"made": True, "value": 3, "dist": 25, "assist": 203110}),
    (18.6, "fg", "CLE", 2544, {"made": False, "value": 2, "dist": 12, "block": 203110}),
    (19.5, "rebound", "GSW", 101106, {"kind": "defensive"}),
    (27.0, "turnover", "GSW", 202691, {"steal": 202681}),
    (31.0, "foul", "GSW", 203110, {"drawn": 2544, "shooting": True}),
    (36.0, "ft", "CLE", 2544, {"made": True, "n": 1, "of": 2}),
    (40.0, "sub", "GSW", None, {"in": 2738, "out": 202691}),
    (44.0, "ft", "CLE", 2544, {"made": False, "n": 2, "of": 2}),
    (48.0, "rebound", "CLE", 201567, {"kind": "offensive"}),
    (50.5, "fg", "CLE", 201567, {"made": True, "value": 2, "dist": 2, "assist": 2544}),
    (60.0, "tech", "CLE", 2210, {}),
    (63.0, "ft", "GSW", 201939, {"made": True, "technical": True}),
    (75.0, "fg", "GSW", 2738, {"made": False, "value": 3, "dist": 26}),
    (76.2, "rebound", "CLE", 202684, {"kind": "defensive"}),
    (84.0, "fg", "CLE", 2747, {"made": True, "value": 3, "dist": 24}),
    (90.0, "timeout", "GSW", None, {}),
    (95.0, "sub", "CLE", None, {"in": 202697, "out": 2747}),
    (118.0, "fg", "GSW", 201939, {"made": True, "value": 2, "dist": 18}),
]


def _score_after():
    a = h = 0
    out = []
    for t, kind, team, pid, x in SCRIPT:
        pts = 0
        if kind == "fg" and x["made"]:
            pts = x["value"]
        elif kind == "ft" and x["made"]:
            pts = 1
        if team == "CLE":
            a += pts
        elif team == "GSW":
            h += pts
        out.append((a, h, pts))
    return out


def _clock_iso(c: float, tenths: bool) -> str:
    if not tenths:
        c = float(np.floor(c + 1e-6)) if c >= 60 else c
    m, s = int(c // 60), c - 60 * int(c // 60)
    return f"PT{m:02d}M{s:05.2f}S"


def pbp_json(fmt: str = "v3") -> dict:
    """The script as NBA.com play-by-play: fmt "v3" (stats playbyplayv3: last names in the text,
    subs as one row, steals and blocks as their own untyped rows, whole seconds above a minute) or
    "live" (the live data feed: ids for everyone involved, subs as an out row and an in row)."""
    acts, num = [], 0
    tid = {"CLE": CLE, "GSW": GSW}
    for (t, kind, team, pid, x), (sa, sh, pts) in zip(SCRIPT, _score_after()):
        c = clock_at(t)
        base = {"clock": _clock_iso(c, fmt == "live"), "period": 1, "teamTricode": team or "",
                "teamId": tid.get(team, 0), "personId": pid or 0, "scoreAway": str(sa), "scoreHome": str(sh)}
        if pid:
            base.update(playerName=last(pid), playerNameI=nm(pid))
        if fmt == "live":
            base["possession"] = None
        rows = []
        if kind == "period_start":
            rows.append({**base, "actionType": "period", "subType": "start", "description": "Start of 1st Period"})
        elif kind == "jump":
            d = f"Jump Ball {last(pid)} vs. {last(x['other'])}: Tip to {last(x['tip'])}"
            rows.append({**base, "actionType": "jumpball" if fmt == "live" else "Jump Ball", "description": d,
                         **({"jumpBallWonPersonId": pid, "jumpBallLostPersonId": x["other"],
                             "jumpBallRecoverdPersonId": x["tip"]} if fmt == "live" else {})})
        elif kind == "fg":
            v = x["value"]
            what = f"{x['dist']}' {'3PT ' if v == 3 else ''}Jump Shot"
            if x["made"]:
                d = f"{last(pid)} {what} ({_points_so_far(pid, t)} PTS)"
                if x.get("assist"):
                    d += f" ({last(x['assist'])} 1 AST)"
            else:
                d = f"MISS {last(pid)} {what}"
            row = {**base, "description": d, "shotDistance": x["dist"], "shotValue": v,
                   "xLegacy": 0, "yLegacy": x["dist"] * 10}
            if fmt == "live":
                row.update(actionType=f"{v}pt", subType="Jump Shot", shotResult="Made" if x["made"] else "Missed")
                if x.get("assist"):
                    row.update(assistPersonId=x["assist"], assistPlayerNameInitial=nm(x["assist"]))
                if x.get("block"):
                    row.update(blockPersonId=x["block"], blockPlayerName=last(x["block"]))
            else:
                row.update(actionType="Made Shot" if x["made"] else "Missed Shot", subType="Jump Shot",
                           shotResult="Made" if x["made"] else "Missed", isFieldGoal=1)
            rows.append(row)
            if x.get("block"):
                other = "GSW" if team == "CLE" else "CLE"
                b = {**base, "teamTricode": other, "teamId": tid[other], "personId": x["block"],
                     "playerName": last(x["block"]), "playerNameI": nm(x["block"]),
                     "description": f"{last(x['block'])} BLOCK (1 BLK)"}
                b.update(actionType="block" if fmt == "live" else "", subType="")
                rows.append(b)
        elif kind == "rebound":
            rows.append({**base, "actionType": "rebound" if fmt == "live" else "Rebound",
                         "subType": x["kind"] if fmt == "live" else "",
                         "description": f"{last(pid)} REBOUND (Off:{int(x['kind'] == 'offensive')} "
                                        f"Def:{int(x['kind'] == 'defensive')})"})
        elif kind == "turnover":
            rows.append({**base, "actionType": "turnover" if fmt == "live" else "Turnover", "subType": "Bad Pass",
                         "description": f"{last(pid)} Bad Pass Turnover (P1.T1)",
                         **({"stealPersonId": x["steal"], "stealPlayerName": last(x["steal"])} if fmt == "live" else {})})
            other = "GSW" if team == "CLE" else "CLE"
            rows.append({**base, "teamTricode": other, "teamId": tid[other], "personId": x["steal"],
                         "playerName": last(x["steal"]), "playerNameI": nm(x["steal"]),
                         "actionType": "steal" if fmt == "live" else "", "subType": "",
                         "description": f"{last(x['steal'])} STEAL (1 STL)"})
        elif kind == "foul":
            rows.append({**base, "actionType": "foul" if fmt == "live" else "Foul",
                         "subType": "personal" if fmt == "live" else "Shooting",
                         "descriptor": "shooting" if fmt == "live" else None,
                         "description": f"{last(pid)} S.FOUL (P1.T1) (S.Foster)",
                         **({"foulDrawnPersonId": x["drawn"], "foulDrawnPlayerName": last(x["drawn"])}
                            if fmt == "live" else {})})
        elif kind == "ft":
            if x.get("technical"):
                sub, text = "technical", "Free Throw Technical"
            else:
                sub, text = f"{x['n']} of {x['of']}", f"Free Throw {x['n']} of {x['of']}"
            d = (f"{last(pid)} {text} ({_points_so_far(pid, t)} PTS)" if x["made"] else f"MISS {last(pid)} {text}")
            rows.append({**base, "actionType": "freethrow" if fmt == "live" else "Free Throw",
                         "subType": sub if fmt == "live" else text, "description": d,
                         **({"shotResult": "Made" if x["made"] else "Missed"} if fmt == "live" else {})})
        elif kind == "tech":
            rows.append({**base, "actionType": "foul" if fmt == "live" else "Foul",
                         "subType": "technical" if fmt == "live" else "Technical",
                         "description": f"{last(pid)} T.FOUL (P1.PN) (S.Foster)"})
        elif kind == "timeout":
            rows.append({**base, "actionType": "timeout" if fmt == "live" else "Timeout",
                         "subType": "full" if fmt == "live" else "Regular",
                         "description": "Warriors Timeout: Regular (Reg.1 Short 0)"})
        elif kind == "sub":
            if fmt == "live":
                for k in ("out", "in"):
                    p = x[k]
                    rows.append({**base, "personId": p, "playerName": last(p), "playerNameI": nm(p),
                                 "actionType": "substitution", "subType": k, "description": f"SUB {k}: {last(p)}"})
            else:   # one row; the person is the player going out (as in playbyplayv2's PLAYER1)
                p = x["out"]
                rows.append({**base, "personId": p, "playerName": last(p), "playerNameI": nm(p),
                             "actionType": "Substitution", "subType": "",
                             "description": f"SUB: {last(x['in'])} FOR {last(x['out'])}"})
        if fmt == "v3":
            for r in rows:     # v3: blank scores on rows that don't score
                if not (kind in ("fg", "ft") and r.get("actionType") not in ("",) and pts):
                    r["scoreAway"] = r["scoreHome"] = ""
                r.setdefault("location", {"CLE": "v", "GSW": "h"}.get(r["teamTricode"], ""))
        same_number = fmt == "v3"      # v3: a block or steal row shares its shot's or turnover's number
        for j, r in enumerate(rows):
            if not (same_number and j > 0 and r["actionType"] == ""):
                num += 1
            r["actionNumber"] = num
            r["orderNumber"] = len(acts) + 1
            acts.append(r)
    return {"game": {"gameId": "0041500407", "actions": acts}}


def _points_so_far(pid: int, t_now: float) -> int:
    pts = 0
    for t, kind, team, p, x in SCRIPT:
        if p == pid and t <= t_now:
            if kind == "fg" and x["made"]:
                pts += x["value"]
            elif kind == "ft" and x["made"]:
                pts += 1
    return pts


def roster() -> pd.DataFrame:
    """The box score's players (pbp.parse_boxscore's columns)."""
    rows = []
    for pid, (team, first, lastname) in PLAYERS.items():
        rows.append({"person_id": pid, "team": team, "first_name": first, "family_name": lastname,
                     "name_i": f"{first[0]}. {lastname}", "jersey": str(pid % 50),
                     "starter": pid in STARTERS[team], "seconds": 600.0})
    return pd.DataFrame(rows)


def boxscore_v3_json() -> dict:
    """The box score as stats boxscoretraditionalv3 sends it."""
    team = lambda code, tid: {"teamId": tid, "teamTricode": code, "players": [
        {"personId": pid, "firstName": f, "familyName": l, "nameI": f"{f[0]}. {l}", "jerseyNum": str(pid % 50),
         "position": "F" if pid in STARTERS[code] else "", "statistics": {"minutes": "10:00"}}
        for pid, (t, f, l) in PLAYERS.items() if t == code]}
    return {"boxScoreTraditional": {"gameId": "0041500407", "awayTeam": team("CLE", CLE), "homeTeam": team("GSW", GSW)}}


def state(duration: float = DURATION) -> pd.DataFrame:
    """The game state the score bug gives (gamestate.decode_reads's columns), every 0.1 s."""
    n = int(round(duration * HZ)) + 1
    t = np.arange(n) / HZ
    away = np.zeros(n)
    home = np.zeros(n)
    for when, a, h in BUG:
        away[t >= when - 1e-9] = a
        home[t >= when - 1e-9] = h
    clock = np.array([clock_at(x) for x in t])
    return pd.DataFrame({
        "sample": np.arange(n), "time_s": t.round(3), "frame": np.rint(t * FPS).astype(int),
        "period": 1.0, "game_clock": None, "game_clock_s": clock,
        "clock_running": pd.array([running_at(x) for x in t], dtype="boolean"),
        "shot_clock_s": np.nan, "away_score": away, "home_score": home,
        "away_timeouts_left": np.nan, "home_timeouts_left": np.nan, "bug_visible": True,
        "game_state_source": "bug"})


# What the tracker would report: (video s, event, jersey team, tracked player id, cause, made, points, distance m)
DETECTED = [
    (10.5, "shot", 0, 11, None, True, 3, 7.5),
    (13.0, "possession_change", 1, 22, "made_shot", None, None, None),
    (18.9, "shot", 1, 21, None, False, 0, 3.8),
    (20.0, "possession_change", 0, 15, "defensive_rebound", None, None, None),
    (27.6, "possession_change", 1, 22, "steal_or_turnover", None, None, None),
    (36.2, "shot", 1, 21, None, True, 2, 4.2),           # a free throw: the tracker counts two
    (44.1, "shot", 1, 21, None, False, 0, 4.2),
    (48.3, "offensive_rebound", 1, 23, None, None, None, None),
    (50.7, "shot", 1, 23, None, True, 2, 0.7),
    (53.0, "possession_change", 0, 13, "made_shot", None, None, None),
    (63.1, "shot", 0, 11, None, True, 2, 4.2),
    (75.2, "shot", 0, 16, None, False, 0, 8.1),
    (76.6, "possession_change", 1, 24, "defensive_rebound", None, None, None),
    (84.3, "shot", 1, 25, None, True, 3, 7.3),
    (87.0, "possession_change", 0, 11, "made_shot", None, None, None),
    (100.0, "shot", 1, 25, None, True, 3, 7.3),           # the replay of Smith's three, during the timeout
    (118.4, "shot", 0, 11, None, True, 2, 5.5),
]


def detected_events() -> pd.DataFrame:
    rows = []
    for t, ev, team, pid, cause, made, pts, dist in DETECTED:
        rows.append({"frame": int(round(t * FPS)), "time_s": t, "event": ev, "team": team, "player_id": pid,
                     "cause": cause, "made": bool(made) if made is not None else False, "points": pts or 0,
                     "shot_distance_m": dist if dist is not None else np.nan, "x_m": np.nan, "y_m": np.nan,
                     "confirmed": False, "replay_suspect": t == 100.0})
    return pd.DataFrame(rows)


def possession_per_sample(duration: float = DURATION) -> np.ndarray:
    """The jersey team in possession at every sample, as the tracker would have it."""
    n = int(round(duration * HZ)) + 1
    t = np.arange(n) / HZ
    pos = np.full(n, -1)
    for start, team in [(3.0, 0), (13.0, 1), (20.0, 0), (27.6, 1), (53.0, 0), (76.6, 1), (87.0, 0)]:
        pos[t >= start] = team
    return pos
