"""Annotated video for checking the tracking by eye: boxes with ids and team colours, each
player's speed and acceleration under their feet, the ball and its speed, a possession banner,
flashes for possession changes, shots and timeouts, the game state read from the score bug (top
right), and a top-down minimap with velocity arrows.

Speeds and accelerations are the 10 Hz dataset's own values (the nearest sample), so what the
video shows is exactly what tracking.parquet holds. A speed above MAX_SPEED_MPS (the clip checks'
limit) is drawn in red.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .court import CourtSpec
from .kinematics import MAX_SPEED_MPS
from .video import VideoWriter, iter_frames

FLASH_S = 2.0              # how long an event stays on screen
TICKER_S = 4.0             # how long an official play-by-play line stays on screen
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text: str, org, color, scale: float = 0.45, thick: int = 1, accent=None) -> None:
    """Text on a dark box, readable over any background. accent: a team-coloured bar on the left,
    with white text (a dark jersey colour is unreadable as text on a dark box)."""
    (w, h), base = cv2.getTextSize(text, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    pad = 10 if accent is not None else 0
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2 + pad, y + base), (20, 20, 20), -1)
    if accent is not None:
        cv2.rectangle(img, (x - 2, y - h - 3), (x + 5, y + base), accent, -1)
        cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2 + pad, y + base), accent, 2)
        color = (255, 255, 255)
    cv2.putText(img, text, (x + pad, y), FONT, scale, color, thick, cv2.LINE_AA)


def kin_text(speed, accel) -> str:
    """ "5.3 m/s +1.2" (acceleration in m/s^2; Hershey fonts have no superscript)."""
    if speed is None or np.isnan(speed):
        return ""
    a = "" if accel is None or np.isnan(accel) else f" {accel:+.1f}m/s2"
    return f"{speed:.1f}m/s{a}"


def official_lines(game, fps: float, hz: float) -> list[tuple[int, int, str]]:
    """(first frame, last frame, text) of each official play-by-play action placed in the video
    (pbp_join.py): "Q1 11:51 GSW  Curry 25' 3PT Jump Shot (3 PTS) (Green 1 AST)"."""
    pbp = getattr(game, "pbp", None)
    if pbp is None or "sample" not in pbp:
        return []
    out = []
    for r in pbp.itertuples():
        if pd.isna(r.sample) or r.action in ("period", "game") or not str(r.description or "").strip():
            continue
        f0 = int(round(float(r.sample) / hz * fps))
        q = f"Q{int(r.period)}" if r.period <= 4 else f"OT{int(r.period) - 4}"
        clock = getattr(r, "game_clock", None) or ""
        team = r.team if isinstance(r.team, str) else ""
        out.append((f0, f0 + int(TICKER_S * fps), f"{q} {clock} {team}  {r.description}"))
    return sorted(out)


def player_names(game) -> dict[int, str]:
    """{tracked player id: last name} for ids the play-by-play named (pbp_join.name_players)."""
    names = getattr(game, "names", None)
    if names is None or not len(names):
        return {}
    return {int(p): str(n).split(". ", 1)[-1] for p, n in zip(names.player_id, names.player_name) if isinstance(n, str)}


def game_text(r, teams: dict) -> str:
    """ "Q4 1:05 (running)  shot 14  LAL 88 - 91 BOS  TO 3-4" from one game_state row."""
    has = lambda v: v is not None and not (isinstance(v, float) and np.isnan(v)) and v is not pd.NA
    parts = []
    if has(r.period):
        p = int(r.period)
        parts.append(f"Q{p}" if p <= 4 else f"OT{p - 4}")
    if has(r.game_clock):
        running = r.clock_running
        stopped = running is not None and running is not pd.NA and not bool(running)
        parts.append(str(r.game_clock) + (" stopped" if stopped else ""))
    if has(r.shot_clock_s):
        parts.append(f"shot {r.shot_clock_s:.0f}" if r.shot_clock_s >= 5 else f"shot {r.shot_clock_s:.1f}")
    if has(r.away_score) and has(r.home_score):
        parts.append(f"{teams.get('away', 'AWAY')} {int(r.away_score)} - {int(r.home_score)} {teams.get('home', 'HOME')}")
    if has(r.away_timeouts_left) and has(r.home_timeouts_left):
        parts.append(f"TO {int(r.away_timeouts_left)}-{int(r.home_timeouts_left)}")
    return "  ".join(parts)


def draw_court(court: CourtSpec, px_per_m: float = 12.0, pad: int = 10) -> np.ndarray:
    W, H = int(court.length * px_per_m) + 2 * pad, int(court.width * px_per_m) + 2 * pad
    img = np.full((H, W, 3), (60, 110, 160), np.uint8)
    p = lambda x, y: (int(pad + x * px_per_m), int(pad + y * px_per_m))
    white = (240, 240, 240)
    cv2.rectangle(img, p(0, 0), p(court.length, court.width), white, 1)
    cv2.line(img, p(court.length / 2, 0), p(court.length / 2, court.width), white, 1)
    lo, hi = (court.width - court.lane_width) / 2, (court.width + court.lane_width) / 2
    for x0, x1 in [(0, court.free_throw_dist), (court.length - court.free_throw_dist, court.length)]:
        cv2.rectangle(img, p(x0, lo), p(x1, hi), white, 1)
    for hx, hy in court.hoops:
        cv2.circle(img, p(hx, hy), int(court.three_radius * px_per_m), white, 1)
    return img


def minimap(court: CourtSpec, players: pd.DataFrame, ball_xy, colors, px_per_m: float = 12.0, pad: int = 10,
            velocity: dict | None = None, arrow_s: float = 0.5):
    """Top-down court; velocity {player id: (vx, vy)} adds an arrow to where each player will be
    in arrow_s seconds at their current velocity."""
    img = draw_court(court, px_per_m, pad)
    p = lambda x, y: (int(pad + x * px_per_m), int(pad + y * px_per_m))
    velocity = velocity or {}
    for r in players.itertuples():
        c = colors[int(r.team)] if r.team in (0, 1) else (128, 128, 128)
        v = velocity.get(int(getattr(r, "player_id", -1)))
        if v is not None and not np.isnan(v[0]):
            cv2.arrowedLine(img, p(r.x_m, r.y_m), p(r.x_m + v[0] * arrow_s, r.y_m + v[1] * arrow_s), c, 1, tipLength=0.3)
        cv2.circle(img, p(r.x_m, r.y_m), 5, c, -1)
        cv2.circle(img, p(r.x_m, r.y_m), 5, (0, 0, 0), 1)
    if ball_xy is not None and not np.isnan(ball_xy[0]):
        cv2.circle(img, p(*ball_xy), 4, (0, 140, 255), -1)
    return img


def render_video(video, out_path, tracks: pd.DataFrame, remap: dict, team_of: dict, positions: pd.DataFrame,
                 ball: pd.DataFrame, court: CourtSpec, colors, fps: float, tracking: pd.DataFrame | None = None,
                 hz: float = 10.0, events: pd.DataFrame | None = None, possession=None,
                 team_names=("Team A", "Team B"), game=None, stride: int = 1, progress: bool = True) -> None:
    """game: gamestate.GameState; its period, clocks, score and timeouts are shown top right.
    stride: every how many video frames were processed (the video is drawn at fps = its own / stride).

    Per-frame lookups are array slices, not pandas groups, so a full game (~200,000 frames) renders
    at the speed of decoding and encoding."""
    from tqdm.auto import tqdm
    tracks = tracks.sort_values("frame", kind="stable")
    t_frame = tracks.frame.to_numpy(int)
    t_box = tracks[["x1", "y1", "x2", "y2"]].to_numpy(float)
    t_tid = tracks.track_id.to_numpy(int)
    t_ref = (tracks.role == "referee").to_numpy()
    positions = positions.sort_values("frame", kind="stable")
    p_frame = positions.frame.to_numpy(int) if len(positions) else np.zeros(0, int)
    kin, vel_at = {}, {}   # (sample, id) -> (speed, accel); sample -> {player id: (vx, vy)}
    if tracking is not None and len(tracking):
        cols = [tracking[c].to_numpy() for c in ("sample", "id", "speed_mps", "accel_mps2", "vx_mps", "vy_mps")]
        for smp, i, sp, ac, vx, vy in zip(*cols):
            kin[(int(smp), int(i))] = (sp, ac)
            if i >= 0:
                vel_at.setdefault(int(smp), {})[int(i)] = (vx, vy)
    b_uv = ball[["u", "v"]].to_numpy(float) if len(ball) else np.zeros((0, 2))
    b_xy = ball[["x_m", "y_m"]].to_numpy(float) if len(ball) else np.zeros((0, 2))
    game_lines = {}
    if game is not None and game.table is not None:
        for i, r in enumerate(game.table.itertuples()):
            game_lines[i] = game_text(r, game.teams)
    flashes = []   # (first frame, last frame, text, colour)
    tname = lambda t: team_names[int(t)] if t in (0, 1) else "?"
    tcol = lambda t: colors[int(t)] if t in (0, 1) else (200, 200, 200)
    if events is not None:
        for e in events.itertuples():
            if e.event == "timeout":
                text = f"TIMEOUT {e.cause.upper()}" if isinstance(e.cause, str) and e.cause != "official" else "OFFICIAL TIMEOUT"
                flashes.append((int(e.frame), int(e.frame + FLASH_S * fps), text, (200, 200, 200)))
                continue
            if e.event == "possession_change":
                text = f"POSSESSION -> {tname(e.team)} ({str(e.cause).replace('_', ' ')})"
            elif e.event == "offensive_rebound":
                text = f"OFFENSIVE REBOUND {tname(e.team)}"
            elif e.made:
                text = f"MADE {int(e.points)}PT  {tname(e.team)}" + ("  (replay?)" if e.replay_suspect else "")
            else:
                text = f"MISSED SHOT  {tname(e.team)}"
            flashes.append((int(e.frame), int(e.frame + FLASH_S * fps), text, tcol(e.team)))
    flashes.sort(key=lambda x: x[0])
    ticker, names = official_lines(game, fps, hz), player_names(game)
    writer = None
    n_total = int(ball.frame.max()) + 1 if len(ball) else None
    try:
        for f, frame in enumerate(tqdm(iter_frames(video, stride), total=n_total, desc="render", disable=not progress)):
            if writer is None:
                h, w = frame.shape[:2]
                writer = VideoWriter(out_path, fps, (w, h))
            s = int(round(f / fps * hz))
            a, b = np.searchsorted(t_frame, [f, f + 1])
            for k in range(a, b):
                x1, y1, x2, y2 = t_box[k]
                tid = int(t_tid[k])
                pid = remap.get(tid, tid)
                team = team_of.get(pid, team_of.get(tid, -1))
                c = (0, 220, 255) if t_ref[k] else (colors[team] if team in (0, 1) else (128, 128, 128))
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                tag = "REF" if t_ref[k] else (f"{pid} {names[pid]}" if pid in names else str(pid))
                cv2.putText(frame, tag, (int(x1), int(y1) - 4), FONT, 0.5, c, 2)
                if not t_ref[k] and (s, int(pid)) in kin:
                    sp, ac = kin[(s, int(pid))]
                    text = kin_text(sp, ac)
                    if text:
                        label(frame, text, (x1, y2 + 14), (60, 60, 255) if sp > MAX_SPEED_MPS else (255, 255, 255), 0.4)
            bxy = None
            if f < len(b_uv):
                bxy = tuple(b_xy[f])
                u, v = b_uv[f]
                if not np.isnan(u):
                    cv2.circle(frame, (int(u), int(v)), 8, (0, 140, 255), 2)
                    if (s, -1) in kin:
                        text = kin_text(*kin[(s, -1)])
                        if text:
                            label(frame, "ball " + text, (u + 10, v - 10), (0, 170, 255), 0.4)
            pa, pb = np.searchsorted(p_frame, [f, f + 1])
            mini = minimap(court, positions.iloc[pa:pb], bxy, colors, velocity=vel_at.get(s))
            mh, mw = mini.shape[:2]
            if mh < frame.shape[0] and mw < frame.shape[1]:
                frame[-mh - 10:-10, -mw - 10:-10] = mini
            top = f"{f}"
            if possession is not None and f < len(possession):
                t = int(possession[f])
                label(frame, f"possession: {tname(t) if t >= 0 else '-'}", (90, 25), (255, 255, 255), 0.7, 2,
                      accent=tcol(t) if t >= 0 else None)
            y = 60
            for f0, f1, text, col in flashes:
                if f0 > f:
                    break
                if f <= f1:
                    label(frame, text, (frame.shape[1] // 2 - 200, y), col, 0.9, 2, accent=col)
                    y += 36
            y = frame.shape[0] - 20
            shown = [text for f0, f1, text in ticker if f0 <= f <= f1][-3:]
            for text in reversed(shown):
                label(frame, text, (10, y), (255, 255, 255), 0.55, 1, accent=(80, 80, 80))
                y -= 26
            cv2.putText(frame, top, (10, 25), FONT, 0.7, (255, 255, 255), 2)
            text = game_lines.get(s)
            if text:
                (tw, _), _ = cv2.getTextSize(text, FONT, 0.6, 2)
                label(frame, text, (frame.shape[1] - tw - 20, 25), (255, 255, 255), 0.6, 2)
            writer.write(frame)
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    if writer is not None:
        writer.release()
