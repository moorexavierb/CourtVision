"""NBA broadcast video in, 10 Hz court tracking of every player and the ball out.

    video ─► detect (players, referees, ball, hoop)        detect.py     GPU, cached
          ─► court keypoints                               detect.py     GPU, cached
          ─► camera motion + cuts                          camera.py     cached
          ─► image -> court mapping for every frame        camera.py (smoothed, jumps rejected)
          ─► track ids through pans and cuts               track.py
          ─► teams by jersey colour, referees, ID swaps split teams.py
          ─► player court positions (relinked, smoothed)   positions.py
          ─► ball: image track, holder, court position     ball.py
          ─► possession changes, shots and makes           events.py
          ─► 10 Hz table, speed and acceleration           output.py, kinematics.py
          ─► score bug: score, period, game clock, shot clock, timeouts   scorebug.py (OCR, cached), gamestate.py
          ─► official play-by-play placed by the game clock pbp.py (NBA.com)

``run`` does the model passes (each cached per video, so re-runs only redo what changed) and
``analyze`` does the rest, which needs no GPU and is what the tests exercise. Every intermediate
table is kept on the result, so any stage can be inspected in a notebook.
"""
from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import ball as ball_mod
from . import camera, diagnostics, events as events_mod, gamestate, output, pbp as pbp_mod, positions as positions_mod
from . import teams, track
from .kinematics import seam_frames
from .config import Config
from .court import get_court
from .video import cached, cached_chunks, frame_stride, iter_frames, iter_frames_at, take, video_info

log = logging.getLogger(__name__)


@dataclass
class Result:
    fps: float
    size: tuple[int, int]
    detections: pd.DataFrame          # one row per box (detect.py)
    tracks: pd.DataFrame              # one row per tracked player/referee box (track.py)
    homographies: list                # per frame image -> court 3x3, or None
    calibration: list[dict]           # per frame: keypoints seen, mapping source (camera.py)
    cuts: list[int]
    team_of: dict[int, int]
    remap: dict[int, int]             # track id -> player id after relinking
    positions: pd.DataFrame           # players per frame, metres (positions.py)
    ball: pd.DataFrame                # ball per frame (ball.py)
    tracking: pd.DataFrame            # the 10 Hz dataset (output.py)
    team_colors: Optional[np.ndarray] = None
    diagnostics: dict = field(default_factory=dict)
    frames: Optional[pd.DataFrame] = None  # per-frame diagnostics table
    events: Optional[pd.DataFrame] = None  # possession changes and shots (events.py)
    possession: Optional[np.ndarray] = None  # team in possession per frame (-1 = nobody yet)
    wide: Optional[pd.DataFrame] = None    # the 10 Hz dataset, one row per sample (output.wide_table)
    teams: Optional[teams.Teams] = None     # per-track team confidence, referees by colour, crops (teams.py)
    game: Optional[gamestate.GameState] = None  # score, period, clocks, timeouts per sample; play-by-play
    stride: int = 1                   # every how many video frames were processed (video.frame_stride)


def run(video: str | Path, cfg: Optional[Config] = None, out_dir: str | Path | None = None,
        write_outputs: bool = True) -> Result:
    """Run the whole pipeline on one video; outputs go to out_dir (default output.dir/<video name>)."""
    cfg = cfg or Config()
    video = Path(video)
    raw_fps = video_info(video)[0]
    stride = frame_stride(raw_fps, cfg.video.max_fps)
    fps, n, size = video_info(video, stride)
    if stride > 1:
        log.info("%.2f fps video: every %d frames processed (%.2f fps)", raw_fps, stride, fps)
    c, cache = cfg, cfg.output.cache_dir
    sk = (("stride", stride),) if stride > 1 else ()      # cache keys of every-frame runs stay as they were
    # A full game is done in pieces of video.chunk_s, each saved when done, so a disconnect only
    # loses the piece it was on (video.cached_chunks).
    chunk = int(round(cfg.video.chunk_s * fps)) if cfg.video.chunk_s else 0

    from .detect import detect_keypoints, detect_objects

    def det_part(start, count, prev):
        got = [0]
        df = detect_objects(take(iter_frames(video, stride, start), count, got), c.models.detector, c.detection,
                            c.models.device, max(min(count, n - start), 0))
        return df.assign(frame=df.frame + start), got[0]
    dets = cached_chunks(cache, video, "detect", (c.models.detector, c.detection) + sk, det_part,
                         lambda ps: pd.concat(ps, ignore_index=True), chunk, n)

    def kp_part(start, count, prev):
        got = [0]
        kp = detect_keypoints(take(iter_frames(video, stride, start), count, got), c.models.court_keypoints, c.court,
                              c.models.device, total=max(min(count, n - start), 0))
        return kp, got[0]
    kps = cached_chunks(cache, video, "keypoints", (c.models.court_keypoints, c.court.keypoint_imgsz) + sk, kp_part,
                        lambda ps: np.concatenate([p.reshape(-1, 18, 3) for p in ps]), chunk, n)
    n = len(kps)  # frames actually decoded (container frame counts can be off)

    boxes = []

    def motion_part(start, count, prev):
        if not boxes:
            boxes.extend([] for _ in range(n))
            people = dets[dets.role.isin(["player", "referee"]) & (dets.frame < n)]
            for f, b in zip(people.frame.to_numpy(int), people[["x1", "y1", "x2", "y2"]].to_numpy(float)):
                boxes[f].append(tuple(b))
        state = copy.deepcopy(prev[2]) if prev is not None else {}
        got = [0]
        m, cu = camera.estimate_motion(take(iter_frames(video, stride, start), count, got), boxes,
                                       total=max(min(count, n - start), 0), state=state)
        return (m, cu, state), got[0]
    motion, cuts = cached_chunks(cache, video, "motion", (c.models.detector, c.detection, "v2") + sk, motion_part,
                                 lambda ps: ([m for p in ps for m in p[0]], [t for p in ps for t in p[1]]), chunk, n)
    bug = read_score_bug(video, cfg, fps, n, stride)
    pbp_info = load_pbp(video, cfg, bug)

    result = analyze(dets, kps[:n], motion[:n], cuts, fps, size, cfg,
                     team_frames=lambda wanted: iter_frames_at(video, wanted, stride), bug=bug, pbp_info=pbp_info)
    result.stride = stride
    if write_outputs:
        write(result, video, Path(out_dir or cfg.output.dir) / video.stem, cfg)
    return result


def read_score_bug(video: Path, cfg: Config, fps: float, n: int, stride: int = 1) -> Optional[dict]:
    """The score bug's layout and its reads at every output sample (scorebug.read_video), cached
    like the model passes. None when game_state.enabled is off; a note when RapidOCR is missing."""
    gs = cfg.game_state
    if not gs.enabled:
        return None
    from . import scorebug
    ocr = scorebug.make_ocr()
    if ocr is None:   # not cached, so installing rapidocr and re-running reads the bug
        return {"layout": None, "reads": None, "note": "rapidocr is not installed (pip install rapidocr onnxruntime)"}
    key = (gs.layout_frames, sorted((k, tuple(v)) for k, v in gs.fields.items()), cfg.output.hz, "v1")
    key = key + ((("stride", stride),) if stride > 1 else ())
    return cached(cfg.output.cache_dir, video, "scorebug", key,
                  lambda: scorebug.read_video(video, gs, fps, n, cfg.output.hz, ocr=ocr, stride=stride))


def load_pbp(video: Path, cfg: Config, bug: Optional[dict]) -> Optional[tuple]:
    """(game id, play-by-play table or None, where it came from / why not), or None when off."""
    gs = cfg.game_state
    if not (gs.enabled and gs.pbp) and not gs.pbp_file:
        return None
    reads = (bug or {}).get("reads")
    codes = []
    if reads is not None and len(reads):
        for side in ("a", "b"):
            col = reads.get(f"team_{side}")
            found = [c for c in (gamestate.parse_team(t) for t in (col if col is not None else [])) if c]
            if found:
                codes.append(max(set(found), key=found.count))
    game_id, how = pbp_mod.resolve_game_id(gs.game_id, video.stem, codes)
    if gs.pbp_file and not game_id:
        game_id = pbp_mod.parse_game_id(Path(gs.pbp_file).name) or "0000000000"
    if not game_id:
        log.info("play-by-play: %s", how)
        return None, None, how
    df, source = pbp_mod.fetch(game_id, cfg.output.cache_dir, pbp_file=gs.pbp_file)
    if df is None:
        log.warning("play-by-play for game %s not available: %s", game_id, source)
        return game_id, None, f"not available ({source})"
    log.info("play-by-play: game %s (%s) from %s, %d actions", game_id, how, source, len(df))
    return game_id, df, source


def build_game_state(bug: Optional[dict], pbp_info: Optional[tuple], n_samples: int, fps: float,
                     cfg: Config) -> Optional[gamestate.GameState]:
    """Decode the bug reads into the game state per sample, then merge the play-by-play."""
    if bug is None and pbp_info is None:
        return None
    gs, hz = cfg.game_state, cfg.output.hz
    bug = bug or {}
    layout = bug.get("layout")
    table, summary = gamestate.decode_reads(bug.get("reads"), n_samples, hz, fps, gs.home_first, gs.max_carry_s)
    if bug.get("note"):
        summary["note"] = bug["note"]
    if layout is not None:
        summary["layout"] = layout.to_dict()
    teams_ = dict(summary.get("teams_on_bug", {}))
    game = gamestate.GameState(table, teams_, None, summary, layout, None)
    game_id, df, source = pbp_info if pbp_info is not None else (None, None, "")
    if df is not None:
        table, aligned, timeouts, ps = pbp_mod.merge(table, df, game_id, hz, fps)
        ps["source"] = source
        game.pbp, summary["pbp"] = aligned, ps
        if "warning" in ps:
            log.warning("%s", ps["warning"])
        else:
            game.table, game.timeouts = table, timeouts
            game.teams = {**teams_, **ps.get("teams", {})}
    elif pbp_info is not None:
        summary["pbp"] = {"game_id": game_id, "source": None, "note": source}
    summary["teams"] = game.teams
    game.table = gamestate.finalize(game.table)
    return game


def analyze(dets: pd.DataFrame, keypoints: np.ndarray, motion: list, cuts: list[int], fps: float,
            size: tuple[int, int], cfg: Optional[Config] = None, team_frames=None,
            team_of: Optional[dict[int, int]] = None, bug: Optional[dict] = None,
            pbp_info: Optional[tuple] = None) -> Result:
    """Everything after the model passes. team_frames(frame list) supplies the frames for jersey
    colours, as {frame: image} or an iterable of (frame, image); or pass team_of directly.
    bug: the score bug reads (read_score_bug); pbp_info: (game id, play-by-play, source) (load_pbp)."""
    cfg = cfg or Config()
    court = get_court(cfg.court.standard)
    n = len(keypoints)

    H, calib = camera.track_homographies(keypoints, motion, court, cfg.court.keypoint_conf,
                                         cfg.court.max_flow_frames, cfg.court.smoothing, cfg.court.reject_m)
    cuts = camera.confirm_cuts(cuts, H, size)
    H = camera.stabilize_homographies(H, cuts, size, cfg.court.stabilize_window, cfg.court.jump_m, calib)
    tracks = track.track_people(dets, n, fps, motion, cuts, cfg.tracking.track_buffer)

    colors, splits, team_info = None, {}, None
    if team_of is None:
        team_info, tracks, splits = assign_teams(tracks, H, court, cfg, team_frames)
        team_of, colors = team_info.team_of, team_info.colors
    pos, remap = positions_mod.player_positions(tracks, H, court, team_of, fps, cfg.tracking, cuts)
    ball = ball_mod.ball_table(dets, tracks, remap, pos, H, court, fps, cfg.ball)
    ev, possession = events_mod.detect_events(ball, dets, pos, team_of, cuts, court, fps, cfg.events)
    table = output.tracking_table(pos, ball, n, fps, cfg.output.hz, cuts=cuts, seams=seam_frames(tracks, remap),
                                  speed_window_s=cfg.tracking.speed_window_s,
                                  accel_window_s=cfg.tracking.accel_window_s, possession=possession)

    n_samples = len(np.arange(0, (n - 1) / fps + 1e-9, 1.0 / cfg.output.hz)) if n else 0
    game = build_game_state(bug, pbp_info, n_samples, fps, cfg)
    if game is not None:
        hz = cfg.output.hz
        ev = gamestate.add_events(gamestate.annotate_events(ev, game.table, fps, hz),
                                  gamestate.annotate_events(game.timeouts, game.table, fps, hz))
        table = gamestate.attach(table, game.table)
    wide = output.wide_table(table, n_samples, cfg.output.hz, fps, events=ev, possession=possession)
    if game is not None:
        wide = gamestate.attach_wide(wide, game.table)
        if "possession_team" in wide:
            game.summary["jersey_teams"] = gamestate.jersey_sides(game.table, wide.possession_team.to_numpy(),
                                                                  cfg.output.hz)
    frames = diagnostics.frame_table(n, calib, dets, pos, ball)
    summary = diagnostics.summarize(frames, tracks, remap, cuts, fps, output.coverage(table, n_samples))
    summary["events"] = events_mod.summarize(ev)
    summary["players"]["team_switch_splits"] = len(splits)
    if team_info is not None:
        summary["teams"] = team_info.summary
    if game is not None:
        summary["game_state"] = game.summary
    return Result(fps, size, dets, tracks, H, calib, cuts, team_of, remap, pos, ball, table, colors, summary, frames,
                  ev, possession, wide, team_info, game)


def assign_teams(tracks: pd.DataFrame, H: list, court, cfg: Config, team_frames=None
                 ) -> tuple[teams.Teams, pd.DataFrame, dict[int, int]]:
    """Jersey colours -> (teams, tracks with referees marked and cross-team ID swaps split, splits)."""
    tc = cfg.teams
    plan = teams.sample_frames(tracks, tc.crops_per_track, tc.crops_every, tc.max_crops_per_track,
                               tc.max_occlusion, roles=("player", "referee"))
    wanted = sorted({f for fs in plan.values() for f in fs})
    samples = teams.describe(team_frames(wanted) if team_frames else {}, tracks, plan, tc.palette_size)

    def fit(tracks, crops, roles):
        return teams.assign_teams(crops, roles, teams.on_court_share(tracks, H, court), samples.palette,
                                  tc.min_on_court, tc.referee_ratio, samples.skipped)

    roles = dict(samples.roles)
    res = fit(tracks, samples.crops, roles)
    splits = {}
    if cfg.tracking.split_team_switches and res.model is not None:
        mine = {t: c for t, c in res.crops.items() if t in res.team_of}
        tracks, splits, new = teams.split_team_switches(tracks, mine, res.classify)
        if splits:
            roles.update({t: "player" for t in splits})
            res = fit(tracks, {**res.crops, **new}, roles)
    return res, teams.mark_referees(tracks, res.referees), splits


def write(result: Result, video: Path, out_dir: Path, cfg: Config) -> None:
    """tracking.parquet/.csv (the dataset), tracking_wide.csv (one row per sample), events,
    per-frame tables for debugging, diagnostics, teams.jpg (one crop per track, by team), the game
    state (write_game), video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = cfg.output.team_names
    name = lambda k: names[int(k)] if k in (0, 1) else None
    t = result.tracking.assign(team=result.tracking.team.map(name), possession=result.tracking.possession.map(name))
    t.to_parquet(out_dir / "tracking.parquet", index=False)
    t.to_csv(out_dir / "tracking.csv", index=False)
    wide = result.wide.copy()
    for c in [c for c in wide.columns if c.endswith("_team") or c == "possession_team"]:
        wide[c] = wide[c].map(name)
    wide.to_csv(out_dir / "tracking_wide.csv", index=False)
    ev = result.events.assign(team=result.events.team.map(name))
    ev.to_parquet(out_dir / "events.parquet", index=False)
    ev.to_csv(out_dir / "events.csv", index=False)
    result.positions.to_parquet(out_dir / "players_per_frame.parquet", index=False)
    result.ball.to_parquet(out_dir / "ball_per_frame.parquet", index=False)
    result.frames.to_csv(out_dir / "frames.csv", index=False)
    (out_dir / "diagnostics.json").write_text(json.dumps(result.diagnostics, indent=2, default=float))
    if result.teams is not None and result.teams.crops:
        import cv2
        cv2.imwrite(str(out_dir / "teams.jpg"), teams.team_sheet(result.teams, result.tracks, result.remap, names))
    if result.game is not None:
        write_game(result.game, video, out_dir, result.stride)
    log.info("\n%s", diagnostics.report(result.diagnostics))
    if cfg.output.write_video:
        render(result, video, out_dir / f"{video.stem}_tracked.mp4", cfg)
    log.info("Wrote %s", out_dir)


def render(result: Result, video: Path, path: Path, cfg: Config) -> None:
    """The annotated video (render.py): ids, team colours, speed and acceleration, the ball,
    possession, events, the game state and a minimap. H.264 when ffmpeg is available."""
    from .render import render_video
    render_video(video, path, result.tracks, result.remap, result.team_of, result.positions, result.ball,
                 get_court(cfg.court.standard), teams.team_bgr(result.team_colors), result.fps,
                 tracking=result.tracking, hz=cfg.output.hz, events=result.events, possession=result.possession,
                 team_names=cfg.output.team_names, game=result.game, stride=result.stride)


def write_game(game: gamestate.GameState, video: Path, out_dir: Path, stride: int = 1) -> None:
    """game_state.csv (one row per sample), game.json (teams, game id, how well the bug was read),
    pbp_aligned.csv (the official play-by-play with video times), scorebug_layout.png."""
    game.table.to_csv(out_dir / "game_state.csv", index=False)
    (out_dir / "game.json").write_text(json.dumps({"teams": game.teams, **game.summary}, indent=2, default=str))
    if game.pbp is not None:
        game.pbp.to_csv(out_dir / "pbp_aligned.csv", index=False)
    if game.layout is not None and video.exists():
        import cv2
        from .scorebug import draw_layout
        shown = game.table.frame[game.table.bug_visible.astype(bool)]
        f = int(shown.iloc[len(shown) // 2]) if len(shown) else 0
        for _, img in iter_frames_at(video, [f], stride):
            cv2.imwrite(str(out_dir / "scorebug_layout.png"), draw_layout(img, game.layout))
