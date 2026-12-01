"""One Excel workbook per game, built from a run's output folder (pipeline.write).

Sheets:

* **Game**: which game it is (title, date, teams, NBA.com game id), whether the official
  play-by-play was used and how well it matched, how complete the data is, the stage check from
  diagnostics.json, and a guide to the columns.
* **Tracking 10 Hz**: tracking_wide.csv, one row per sample (0.1 s): game state (period, game
  clock, shot clock, score, timeouts), possession and events, the ball, and ten player slots
  (a1..a5 Team A, b1..b5 Team B) with id, x, y, speed, acceleration and has_ball.
* **Events**: possession changes, rebounds, shots (made, points, shooter), timeouts.
* **Players**: one row per player id: team, when seen, time tracked, distance, speeds, time on the ball.
* **Play-by-play**: the official NBA.com play-by-play with the video time of each action (when used).

Written row by row with XlsxWriter's constant-memory mode, so a full game (about 72,000 samples)
needs little memory. The long table (tracking.parquet / .csv, one row per sample per object, ~800,000
rows for a full game) stays next to it: Excel holds at most 1,048,576 rows.
"""
from __future__ import annotations

import json
import math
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
    ("Tracking 10 Hz", "_speed_mps, _accel_mps2, _has_ball",
     "speed (m/s), acceleration along the run (m/s², + speeding up), whether the player holds the ball"),
    ("Events", "event, cause, team, player_id", "possession_change (made_shot, defensive_rebound, steal_or_turnover), offensive_rebound, shot, timeout"),
    ("Events", "made, points, shot_distance_m, confirmed, replay_suspect", "shots reaching the rim; confirmed = the other team inbounded"),
    ("Players", "player_id", "one id per tracked player stretch: ids restart at camera cuts, so one real player has several ids over a game"),
    ("Play-by-play", "period, clock_s, action, time_s", "NBA.com's official play-by-play; time_s = where it happens in the video"),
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
        if df[c].dtype == object:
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


def write_workbook(out_dir: str | Path, xlsx: str | Path, info: Optional[dict] = None, hz: float = 10.0) -> Path:
    """The workbook for one game from its output folder. info: label, title, file, date, game_id,
    game_id_source (batch.Game.info()). Written to a temporary name and renamed, so a workbook under
    its final name is always complete."""
    import xlsxwriter
    out_dir, xlsx = Path(out_dir), Path(xlsx)
    info = info or {}
    diag = json.loads((out_dir / "diagnostics.json").read_text()) if (out_dir / "diagnostics.json").exists() else {}
    game = json.loads((out_dir / "game.json").read_text()) if (out_dir / "game.json").exists() else {}
    wide = _bools(pd.read_csv(out_dir / "tracking_wide.csv", low_memory=False))
    events = pd.read_csv(out_dir / "events.csv") if (out_dir / "events.csv").exists() else pd.DataFrame()
    tracking = pd.read_parquet(out_dir / "tracking.parquet",
                               columns=["sample", "time_s", "object", "id", "team", "x_m", "y_m", "speed_mps", "has_ball"])
    pbp = pd.read_csv(out_dir / "pbp_aligned.csv") if (out_dir / "pbp_aligned.csv").exists() else None

    xlsx.parent.mkdir(parents=True, exist_ok=True)
    tmp = xlsx.with_name(xlsx.stem + ".tmp.xlsx")
    wb = xlsxwriter.Workbook(str(tmp), {"constant_memory": True, "strings_to_numbers": False,
                                        "strings_to_formulas": False, "strings_to_urls": False})
    ws = wb.add_worksheet("Game")
    bold = wb.add_format({"bold": True})
    ws.set_column(0, 0, 44)
    ws.set_column(1, 1, 110)
    for i, (k, v) in enumerate(game_rows(info, diag, game)):
        ws.write(i, 0, k, bold)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            ws.write(i, 1, v if isinstance(v, (int, float, str)) else str(v))
    _sheet(wb, "Tracking 10 Hz", wide, freeze_cols=2)
    _sheet(wb, "Events", events)
    _sheet(wb, "Players", player_summary(tracking, hz))
    if pbp is not None and len(pbp):
        _sheet(wb, "Play-by-play", pbp, widths={"description": 50})
    wb.close()
    tmp.replace(xlsx)
    return xlsx
