"""One Excel workbook per game, built from a run's output folder (pipeline.write).

Sheets:

* **Game**: which game it is (title, date, teams, NBA.com game id), whether the official
  play-by-play was used and how well it matched, how complete the data is, the stage check from
  diagnostics.json, and a guide to the columns.
* **Tracking 10 Hz**: tracking_wide.csv, one row per sample (0.1 s) where a player or the ball is on
  the court: game state (period, game clock, shot clock, score, timeouts), possession and events,
  the official play-by-play, ten player slots (a1..a5 Team A, b1..b5 Team B) with id, name, jersey
  number, x, y, speed, acceleration and has_ball, and the ball. Samples with nothing on the court
  (pregame, ads, replays, close-ups: about 40% of a broadcast) are left out, since their rows would
  be blank but for the clock; tracking_wide.csv keeps every sample.
* **Events**: possession changes, rebounds, shots (made, points, shooter), timeouts; each with the
  official action it matched (pbp_join.py): who, what, made, points.
* **Players**: one row per player id: team, when seen, time tracked, distance, speeds, time on the
  ball, and the official player's name where the play-by-play names the id.
* **Play-by-play**: the official NBA.com play-by-play, every action at its moment in the video, the
  tracked event and player it matched, who had the ball after it and both teams' five on the court.
* **Lineups**: each five on the court (stints): period, game clock on and off, game seconds.

Written row by row with XlsxWriter's constant-memory mode, so a full game (about 72,000 samples)
needs little memory. The long table (tracking.parquet / .csv, one row per sample per object, ~800,000
rows for a full game) stays next to it: Excel holds at most 1,048,576 rows.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .diagnostics import report

EXCEL_MAX_ROWS = 1_048_576

GUIDE = [
    ("Tracking 10 Hz", "sample, time_s, frame", "sample number (10 a second), video time in seconds, nearest processed video frame"),
    ("Tracking 10 Hz", "possession_team, event", "team in possession; what happened since the previous sample (made_shot 3pt, possession_change ...)"),
    ("Tracking 10 Hz", "period, game_clock_s, clock_running", "from the score bug: 1-4 (5 = OT1), seconds left in the period, live ball"),
    ("Tracking 10 Hz", "shot_clock_s, away_score, home_score", "shot clock (empty when off) and score"),
    ("Tracking 10 Hz", "away_timeouts_left, home_timeouts_left", "timeouts left (bug marks, or counted from the play-by-play)"),
    ("Tracking 10 Hz", "ball_x_m, ball_y_m, ball_speed_mps, ball_source",
     "ball on the court; source: held (at the holder), flight (pass or shot), floor (loose)"),
    ("Tracking 10 Hz", "a1..a5, b1..b5 _id _x_m _y_m",
     "player slots: a = Team A, b = Team B; player id and court position in metres (x along the sideline 0-28.65, y across 0-15.24)"),
    ("Tracking 10 Hz", "rows", "only the samples where a player or the ball is on the court (pregame, ads, replays and "
     "close-ups are left out; tracking_wide.csv has every sample)"),
    ("Tracking 10 Hz", "_name, _number", "the slot's player: name and jersey number (as on the Players sheet), where known"),
    ("Tracking 10 Hz", "_speed_mps, _accel_mps2, _has_ball",
     "speed (m/s), acceleration along the run (m/s², + speeding up), whether the player holds the ball"),
    ("Events", "event, cause, team, player_id", "possession_change (made_shot, defensive_rebound, steal_or_turnover), offensive_rebound, shot, timeout"),
    ("Events", "made, points, shot_distance_m, confirmed, replay_suspect", "shots reaching the rim; confirmed = the other team inbounded"),
    ("Players", "player_id", "one id per tracked player stretch: ids restart at camera cuts, so one real player can have several ids "
     "over a game (fewer when jersey numbers join them)"),
    ("Tracking 10 Hz", "pbp_possession, pbp_event", "official: team with the ball, and the play-by-play's actions at this sample"),
    ("Tracking 10 Hz", "away_on_court, home_on_court", "official: each team's five on the court (from substitutions)"),
    ("Events", "pbp_action, pbp_player, pbp_made, pbp_points, pbp_dt_s",
     "the official action the tracked event matched; pbp_dt_s = tracked minus official time (s)"),
    ("Events", "player_name, jersey_number", "the tracked player's name (from the jersey number, else the play-by-play) and number"),
    ("Players", "jersey_number, number_confidence", "the number read off the jersey, decided on all the id's reads, and its probability"),
    ("Players", "player_name, name_source",
     "the roster's player wearing that number for that team, else the play-by-play's vote over matched shots, rebounds "
     "and steals (name_votes of votes_total, 60% needed)"),
    ("Play-by-play", "period, game_clock, action, player, description", "NBA.com's official play-by-play"),
    ("Play-by-play", "time_s, sample, frame, placed_by",
     "where the action happens in the video, and how that was found: tracked event, score bug, clock stop, "
     "game clock (the second the clock shows), stoppage order"),
    ("Play-by-play", "tracked_event, tracked_player_id, tracked_dt_s",
     "the matching row of the Events sheet (0 = first row), its tracked player, tracked minus official time (s)"),
    ("Play-by-play", "possession_after, away_on_court, home_on_court", "team with the ball after the action; each five"),
    ("Lineups", "players, start_clock_s, end_clock_s, game_seconds, starters_source",
     "one row per five and team; how the period's starters were found (play-by-play, box score, guess)"),
]


def _clean(df: pd.DataFrame) -> list[list]:
    """Rows of plain Python values, empty cells as None (XlsxWriter writes nothing for None)."""
    obj = df.astype(object)
    obj = obj.where(df.notna(), None)
    rows = obj.values.tolist()
    for r in rows:
        for i, v in enumerate(r):
            if isinstance(v, float) and not math.isfinite(v):
                r[i] = None
            elif isinstance(v, (np.integer,)):
                r[i] = int(v)
            elif isinstance(v, (np.floating,)):
                r[i] = float(v) if math.isfinite(v) else None
            elif isinstance(v, np.bool_):
                r[i] = bool(v)
    return rows


def _bools(df: pd.DataFrame) -> pd.DataFrame:
    """CSV round trips turn nullable booleans into "True"/"False" text: make them booleans again."""
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            vals = set(df[c].dropna().unique())
            if vals and vals <= {"True", "False", True, False}:
                df[c] = df[c].map({"True": True, "False": False, True: True, False: False})
    return df


def _sheet(wb, name: str, df: pd.DataFrame, freeze_cols: int = 0, widths: Optional[dict] = None,
           chunk: int = 5000) -> None:
    ws = wb.add_worksheet(name)
    head = wb.add_format({"bold": True, "bg_color": "#DDE6F0", "border": 1, "text_wrap": False})
    ws.write_row(0, 0, [str(c) for c in df.columns], head)
    ws.freeze_panes(1, freeze_cols)
    for j, c in enumerate(df.columns):
        w = (widths or {}).get(c, min(max(len(str(c)) + 2, 9), 40))
        ws.set_column(j, j, w)
    n = min(len(df), EXCEL_MAX_ROWS - 1)
    for a in range(0, n, chunk):
        for k, row in enumerate(_clean(df.iloc[a:min(a + chunk, n)])):
            ws.write_row(a + k + 1, 0, row)
    if len(df):
        ws.autofilter(0, 0, n, len(df.columns) - 1)


SLOT_ID = re.compile(r"^[abu]\d+_id$")


def tracking_sheet(wide: pd.DataFrame, names: Optional[pd.DataFrame] = None, tracked_only: bool = True) -> pd.DataFrame:
    """The Tracking 10 Hz sheet from tracking_wide.csv: each player slot's name and jersey number
    (player_names.csv) right after its id, and, with tracked_only, only the samples where a player
    or the ball is on the court (the others are blank but for the clock)."""
    slots = [c for c in wide.columns if SLOT_ID.match(str(c))]
    out = wide
    if tracked_only:
        placed = [c for c in slots + ["ball_x_m"] if c in out.columns]
        if placed:
            out = out[out[placed].notna().any(axis=1)]
    if names is None or not len(names) or "player_id" not in names.columns or not slots:
        return out.reset_index(drop=True)
    ids = pd.to_numeric(names.player_id, errors="coerce")
    known = names[ids.notna()]
    ids = ids[ids.notna()].astype(int)
    extra = {}
    for col, field in (("player_name", "name"), ("jersey_number", "number")):
        if col not in known.columns:
            continue
        m = {i: v for i, v in zip(ids, known[col]) if isinstance(v, str) and v.strip()}
        if not m:
            continue
        for c in slots:
            pid = pd.to_numeric(out[c], errors="coerce")
            extra[c[:-2] + field] = [m.get(int(p)) if pd.notna(p) else None for p in pid]
    if not extra:
        return out.reset_index(drop=True)
    order = []
    for c in out.columns:
        order.append(c)
        if c in slots:
            order += [k for k in (c[:-2] + "name", c[:-2] + "number") if k in extra]
    return out.assign(**extra)[order].reset_index(drop=True)


def player_summary(tracking: pd.DataFrame, hz: float = 10.0) -> pd.DataFrame:
    """One row per player id: team, first and last time seen, seconds tracked, distance (m, summed
    over consecutive samples), mean and top speed (99th percentile, less noisy than the max),
    seconds with the ball."""
    p = tracking[tracking.object == "player"]
    if not len(p):
        return pd.DataFrame(columns=["player_id", "team", "first_seen_s", "last_seen_s", "seconds_tracked",
                                     "distance_m", "mean_speed_mps", "top_speed_mps", "seconds_with_ball"])
    p = p.sort_values(["id", "sample"])
    step = np.hypot(p.x_m.diff(), p.y_m.diff())
    step[(p["sample"].diff() != 1) | (p.id.diff() != 0)] = 0.0
    p = p.assign(step=step.fillna(0.0), has_ball=p.has_ball.fillna(False).astype(bool))
    g = p.groupby("id")
    out = pd.DataFrame({
        "team": g.team.first(),
        "first_seen_s": g.time_s.min().round(1),
        "last_seen_s": g.time_s.max().round(1),
        "seconds_tracked": (g.size() / hz).round(1),
        "distance_m": g.step.sum().round(1),
        "mean_speed_mps": g.speed_mps.mean().round(2),
        "top_speed_mps": g.speed_mps.quantile(0.99).round(2),
        "seconds_with_ball": (g.has_ball.sum() / hz).round(1),
    })
    out.index.name = "player_id"
    return out.reset_index().sort_values("seconds_tracked", ascending=False)


def game_rows(info: dict, diag: dict, game: dict) -> list[tuple]:
    """The Game sheet: (field, value) rows."""
    gs = diag.get("game_state") or {}
    pbp = gs.get("pbp") or game.get("pbp") or {}
    teams = game.get("teams") or gs.get("teams") or {}
    d = diag.get("dataset") or {}
    ev = diag.get("events") or {}
    rows = [
        ("Game", info.get("label")),
        ("Title", info.get("title")),
        ("Video file", info.get("file")),
        ("Date", info.get("date")),
        ("Away team", teams.get("away")),
        ("Home team", teams.get("home")),
        ("NBA.com game id", pbp.get("game_id") or info.get("game_id")),
        ("Game id found by", info.get("game_id_source")),
    ]
    if pbp.get("warning"):
        rows.append(("Official play-by-play", f"NOT used: {pbp['warning']}"))
    elif pbp.get("source"):
        rows += [("Official play-by-play", f"used ({pbp['source']})"),
                 ("  actions placed in the video", pbp.get("mapped_share")),
                 ("  score agreement with the bug", pbp.get("score_agreement")),
                 ("  timeouts in the video", pbp.get("timeouts_in_video"))]
    else:
        rows.append(("Official play-by-play", f"not used: {pbp.get('note') or 'no game id'}"))
    for team, j in (gs.get("jersey_teams") or {}).items():
        rows.append((f"Team {'AB'[int(team)]} (jersey) is", f"{j['side']} {teams.get(j['side'], '')} "
                                                            f"({j['votes']} of {j['of']} baskets)"))
    t = diag.get("teams") or {}
    if t.get("colours"):
        rows.append(("Jersey colours (Team A, Team B)", " and ".join(t["colours"])))
    rows += join_rows(gs.get("pbp_join") or game.get("pbp_join") or {})
    rows += [
        ("Video duration (min)", round(diag.get("duration_s", 0) / 60, 1)),
        ("Frames processed / fps", f"{diag.get('frames')} at {diag.get('fps')}"),
        ("Samples (10 Hz)", d.get("samples")),
        ("Players placed per sample", d.get("players_per_sample")),
        ("Samples with all ten players", d.get("all_players_share")),
        ("Samples with the ball", d.get("ball_share")),
        ("Possession changes", ev.get("possession_changes")),
        ("Shots reaching the rim", ev.get("shots")),
        ("Made shots (confirmed)", f"{ev.get('makes')} ({ev.get('makes_confirmed')})"),
        ("", ""),
        ("Stage check (read top to bottom)", ""),
    ]
    try:
        rows += [("", line) for line in report(diag).splitlines()]
    except Exception:  # noqa: BLE001 - an older diagnostics.json: skip the report, keep the workbook
        pass
    rows += [("", ""), ("Columns", "")]
    rows += [(f"{sheet}: {cols}", text) for sheet, cols, text in GUIDE]
    return rows


def join_rows(j: dict) -> list[tuple]:
    """The Game sheet's rows for the play-by-play joined to the tracking (pbp_join.checks)."""
    if not j:
        return []
    frac = lambda a, b: f"{j.get(a, 0)} of {j.get(b, 0)}" if j.get(b) is not None else None
    pct = lambda k: f"{j[k]:.0%}" if j.get(k) is not None else None
    lu = j.get("lineups") or {}
    starters = "; ".join(f"Q{p}: " + ", ".join(f"{t} {v}" for t, v in d.items())
                         for p, d in sorted((lu.get("starters") or {}).items(), key=lambda kv: int(kv[0])))
    rows = [("Play-by-play joined to the tracking", ""),
            ("  official baskets in the video found by the tracker", frac("official_baskets_found", "official_baskets_in_video")),
            ("  official shots in the video found by the tracker", frac("official_shots_found", "official_shots_in_video")),
            ("  tracked makes that are official baskets or free throws", frac("tracked_makes_official", "tracked_makes")),
            ("  made or missed: tracker agrees", pct("shot_result_agreement")),
            ("  2 or 3 points: tracker agrees", pct("points_agreement")),
            ("  shot distance: tracker off by (median, m)", j.get("shot_distance_error_m")),
            ("  possession: tracker agrees (share of samples)", pct("possession_agreement")),
            ("  matched events, by kind", ", ".join(f"{k} {v}" for k, v in (j.get("matched") or {}).items()) or None),
            ("  tracked minus official time (median s)",
             ", ".join(f"{k} {v:+.1f}" for k, v in (j.get("offset_s_median") or {}).items()) or None),
            ("  how each action was placed in the video", ", ".join(f"{k} {v}" for k, v in (j.get("placed_by") or {}).items())),
            ("  both fives known at", f"{lu.get('actions_with_both_fives', 0):.0%} of actions" if lu else None),
            ("  period starters from", starters or None),
            ("  tracked player ids named", f"{j.get('named_players', 0)}: {', '.join(j.get('names') or [])}"),
            ("  box score", j.get("boxscore"))]
    for t, d in sorted((j.get("jersey_sides") or {}).items()):
        rows.append((f"  Team {'AB'[int(t)]} (jersey) is", f"{d['side']} {d.get('team') or ''} ({d['votes']} of {d['of']} votes)"))
    return [(k, v) for k, v in rows if v is not None]


def write_workbook(out_dir: str | Path, xlsx: str | Path, info: Optional[dict] = None, hz: float = 10.0,
                   tracked_only: bool = True) -> Path:
    """The workbook for one game from its output folder. info: label, title, file, date, game_id,
    game_id_source (batch.Game.info()). tracked_only: the Tracking 10 Hz sheet leaves out samples
    with nothing on the court (tracking_sheet). Written to a temporary name and renamed, so a
    workbook under its final name is always complete."""
    import xlsxwriter
    out_dir, xlsx = Path(out_dir), Path(xlsx)
    info = info or {}
    diag = json.loads((out_dir / "diagnostics.json").read_text()) if (out_dir / "diagnostics.json").exists() else {}
    game = json.loads((out_dir / "game.json").read_text()) if (out_dir / "game.json").exists() else {}
    wide = _bools(pd.read_csv(out_dir / "tracking_wide.csv", low_memory=False))
    events = pd.read_csv(out_dir / "events.csv") if (out_dir / "events.csv").exists() else pd.DataFrame()
    tracking = pd.read_parquet(out_dir / "tracking.parquet",
                               columns=["sample", "time_s", "object", "id", "team", "x_m", "y_m", "speed_mps", "has_ball"])
    pbp = _bools(pd.read_csv(out_dir / "pbp_aligned.csv", low_memory=False)) if (out_dir / "pbp_aligned.csv").exists() else None
    lineups = pd.read_csv(out_dir / "lineups.csv") if (out_dir / "lineups.csv").exists() else None
    names = (pd.read_csv(out_dir / "player_names.csv", dtype={"jersey_number": str})   # "00" is not "0"
             if (out_dir / "player_names.csv").exists() else None)
    sheet = tracking_sheet(wide, names, tracked_only)

    xlsx.parent.mkdir(parents=True, exist_ok=True)
    tmp = xlsx.with_name(xlsx.stem + ".tmp.xlsx")
    wb = xlsxwriter.Workbook(str(tmp), {"constant_memory": True, "strings_to_numbers": False,
                                        "strings_to_formulas": False, "strings_to_urls": False})
    ws = wb.add_worksheet("Game")
    bold = wb.add_format({"bold": True})
    ws.set_column(0, 0, 44)
    ws.set_column(1, 1, 110)
    rows = game_rows(info, diag, game)
    k = next((i for i, (key, _) in enumerate(rows) if key == "Samples (10 Hz)"), len(rows) - 1)
    rows.insert(k + 1, ("Rows on the Tracking 10 Hz sheet",
                        f"{len(sheet)} of {len(wide)} samples" + (" (those with a player or the ball on the court; "
                                                                  "tracking_wide.csv has every sample)"
                                                                  if tracked_only else "")))
    for i, (k, v) in enumerate(rows):
        ws.write(i, 0, k, bold)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            ws.write(i, 1, v if isinstance(v, (int, float, str)) else str(v))
    _sheet(wb, "Tracking 10 Hz", sheet, freeze_cols=2)
    _sheet(wb, "Events", _bools(events) if len(events) else events, widths={"pbp_description": 50})
    players = player_summary(tracking, hz)
    if names is not None and len(names):
        cols = [c for c in ["player_id", "jersey_number", "number_confidence", "player_name", "name_source", "name_votes",
                            "votes_total"] if c in names.columns]
        players = players.merge(names[cols], on="player_id", how="left")
    _sheet(wb, "Players", players)
    if pbp is not None and len(pbp):
        _sheet(wb, "Play-by-play", pbp, widths={"description": 50, "away_on_court": 60, "home_on_court": 60})
    if lineups is not None and len(lineups):
        _sheet(wb, "Lineups", lineups, widths={"players": 60})
    wb.close()
    tmp.replace(xlsx)
    return xlsx
