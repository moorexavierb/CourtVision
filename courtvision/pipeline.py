"""NBA broadcast video in, 10 Hz court tracking of every player and the ball out.

    video ─► detect (players, referees, ball, hoop)        detect.py     GPU, cached
          ─► court keypoints                               detect.py     GPU, cached
          ─► camera motion + cuts                          camera.py     cached
          ─► image -> court mapping for every frame        camera.py (smoothed, jumps rejected)
          ─► track ids through pans and cuts               track.py
          ─► teams by jersey colour, referees, ID swaps split teams.py
          ─► jersey numbers read (OCR, cached) and matched to the rosters of the bug's teams
             (box score, roster file or NBA.com season rosters)  jerseys.py, rosters.py, identity.py
          ─► player court positions (relinked by court position and number, smoothed)  positions.py
          ─► ball: image track, holder, court position     ball.py
          ─► possession changes, shots and makes           events.py
          ─► 10 Hz table, speed and acceleration           output.py, kinematics.py
          ─► score bug: score, period, game clock, shot clock, timeouts   scorebug.py (OCR, cached), gamestate.py
          ─► official play-by-play placed by the game clock pbp.py (NBA.com)
          ─► joined to the tracking: each action at its moment, matched to detected events,
             lineups on the court, names for tracked players, official possession  pbp_join.py, lineups.py

``run`` does the model passes (each cached per video, so re-runs only redo what changed) and
``analyze`` does the rest, which needs no GPU and is what the tests exercise. Every intermediate
table is kept on the result, so any stage can be inspected in a notebook.
"""
from __future__ import annotations

import copy
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from . import ball as ball_mod
from . import camera, diagnostics, events as events_mod, gamestate, output, pbp as pbp_mod, positions as positions_mod
from . import identity as identity_mod, lineups as lineups_mod, pbp_join, rosters as rosters_mod, teams, track
from .kinematics import seam_frames
from .config import Config
from .court import get_court
from .video import _cache_path, _load, _save, cached, cached_chunks, frame_stride, iter_frames, iter_frames_at, take, video_info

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
    identity: Optional[identity_mod.Identity] = None  # jersey numbers: reads, per-player numbers and names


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
    rosters = load_rosters(video, cfg, bug, pbp_info)

    result = analyze(dets, kps[:n], motion[:n], cuts, fps, size, cfg,
                     team_frames=lambda wanted: iter_frames_at(video, wanted, stride), bug=bug, pbp_info=pbp_info,
                     jersey_reader=jersey_reader(video, cfg, stride), rosters=rosters)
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


def jersey_reader(video: Path, cfg: Config, stride: int = 1):
    """reader(tracks, plan) -> (reads, stats) for identity.build: the planned player crops read
    with jerseys.NumberReader. Every crop's reads are cached (by frame and box) in cache_dir and
    saved as they come, so a re-run, or a run picked up after a disconnect, reads only new crops.
    None when identity.enabled is off; a reader returning None (with a warning) without rapidocr."""
    ic = cfg.identity
    if not ic.enabled:
        return None
    from . import jerseys

    def read(tracks, plan):
        reader = jerseys.make_reader(ic.scales, ic.min_score)
        if reader is None:
            return None
        cache = cfg.output.cache_dir
        key = (tuple(ic.scales), ic.min_score, jerseys.READER_VERSION) + ((("stride", stride),) if stride > 1 else ())
        path = _cache_path(cache, video, "jerseys", key) if cache is not None else None
        hit = _load(path) if path is not None else None
        memo = hit[0] if hit is not None else {}
        save = (lambda m: _save(path, m)) if path is not None else None
        reads, stats = jerseys.read_numbers(lambda fs: iter_frames_at(video, fs, stride), tracks, plan, reader, memo,
                                            checkpoint=save)
        if save is not None and stats["crops_read_now"]:
            save(memo)
        return reads, stats
    return read


def load_rosters(video: Path, cfg: Config, bug: Optional[dict], pbp_info: Optional[tuple]):
    """The two teams' rosters with jersey numbers (rosters.game_rosters): the teams on the score
    bug, numbers from this game's box score, a roster file or NBA.com's season rosters. None when
    identity.enabled is off; never stops the run (no roster: numbers still join tracks)."""
    ic, gs = cfg.identity, cfg.game_state
    if not ic.enabled:
        return None
    game_id = pbp_info[0] if pbp_info is not None else None
    extra = pbp_info[3] if pbp_info is not None and len(pbp_info) > 3 else {}
    df = pbp_info[1] if pbp_info is not None and len(pbp_info) > 1 else None
    date = None
    if gs.date:
        try:
            import datetime as dt
            date = dt.date.fromisoformat(str(gs.date)[:10])
        except ValueError:
            date = pbp_mod.date_in_text(str(gs.date))
    date = date or pbp_mod.date_in_text(video.stem)
    try:
        r = rosters_mod.game_rosters(rosters_mod.bug_teams(bug, gs.home_first), extra.get("roster"), game_id, date,
                                     ic.roster_csv, ic.season_rosters, cfg.output.cache_dir,
                                     game_id_given=bool(pbp_mod.parse_game_id(gs.game_id)) if gs.game_id else False,
                                     box_teams=df.attrs.get("teams") if df is not None else None)
    except Exception as e:  # noqa: BLE001 - names are extra; the tracking goes on without them
        log.warning("rosters not loaded: %s", e)
        return None
    for note in r.notes:
        log.info("rosters: %s", note)
    return r


def load_pbp(video: Path, cfg: Config, bug: Optional[dict]) -> Optional[tuple]:
    """(game id, play-by-play table or None, where it came from / why not, lineup inputs), or None
    when off. Lineup inputs (lineup_inputs): the box score's players and starters, and the box score
    over the first seconds of each period whose starters the play-by-play does not show."""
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
    game_id, how = pbp_mod.resolve_game_id(gs.game_id, video.stem, codes, date=gs.date)
    if gs.pbp_file and not game_id:
        game_id = pbp_mod.parse_game_id(Path(gs.pbp_file).name) or "0000000000"
    if not game_id:
        log.info("play-by-play: %s", how)
        return None, None, how
    roster, box_src = None, "off (game_state.boxscore)"
    if gs.boxscore and game_id != "0000000000":
        roster, box_src = pbp_mod.fetch_boxscore(game_id, cfg.output.cache_dir)
        if roster is None:
            log.info("box score for game %s not available: %s", game_id, box_src)
    df, source = pbp_mod.fetch(game_id, cfg.output.cache_dir, pbp_file=gs.pbp_file, roster=roster)
    if df is None:
        log.warning("play-by-play for game %s not available: %s", game_id, source)
        return game_id, None, f"not available ({source})", {"roster": roster, "boxscore": box_src}
    df.attrs["game_id"] = df.attrs.get("game_id") or game_id
    log.info("play-by-play: game %s (%s) from %s, %d actions", game_id, how, source, len(df))
    extra = lineup_inputs(df, roster, box_src, cfg.output.cache_dir, gs.boxscore and roster is not None)
    return game_id, df, source, extra


def lineup_inputs(df: pd.DataFrame, roster: Optional[pd.DataFrame], box_src: str, cache_dir=None,
                  ask_box: bool = True) -> dict:
    """What lineups.starters needs besides the play-by-play: the box score's starters (period 1),
    and, for each period whose five starters the play-by-play does not show, the box score over its
    first seconds (pbp.starters_from_box). Fetched here, where the network is; analyze stays offline."""
    extra = {"boxscore": box_src, "starters_override": {}, "starters_notes": {}, "game_starters": None,
             "roster": roster}
    if roster is not None and len(roster) and roster.starter.any():
        extra["game_starters"] = {t: g.person_id.astype(int).tolist() for t, g in roster[roster.starter].groupby("team")}
    _, sources = lineups_mod.starters(df, None, extra["game_starters"])
    for period, by_team in sources.items():
        if all(v in ("play-by-play", "box score starters") for v in by_team.values()):
            continue
        if not ask_box:
            extra["starters_notes"][period] = "box score not available"
            continue
        got, why = pbp_mod.starters_from_box(df, period, cache_dir)
        if got:
            extra["starters_override"][period] = got
        else:
            extra["starters_notes"][period] = why
    return extra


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
    game_id, df, source = tuple(pbp_info)[:3] if pbp_info is not None else (None, None, "")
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
            pbp_info: Optional[tuple] = None, jersey_reader=None, jersey_reads: Optional[pd.DataFrame] = None,
            rosters: Optional[rosters_mod.Rosters] = None) -> Result:
    """Everything after the model passes. team_frames(frame list) supplies the frames for jersey
    colours, as {frame: image} or an iterable of (frame, image); or pass team_of directly.
    bug: the score bug reads (read_score_bug); pbp_info: (game id, play-by-play, source) (load_pbp).
    Jersey numbers (identity.enabled): jersey_reader(tracks, plan) reads the planned crops
    (pipeline.jersey_reader), or pass the reads table (jersey_reads, track ids of these tracks);
    rosters: load_rosters."""
    cfg = cfg or Config()
    court = get_court(cfg.court.standard)
    n = len(keypoints)
    hz = cfg.output.hz
    n_samples = len(np.arange(0, (n - 1) / fps + 1e-9, 1.0 / hz)) if n else 0
    # a full game spends about 20 minutes here: say which step is running (progress bars for the long ones)
    reads_numbers = cfg.identity.enabled and (jersey_reader is not None or jersey_reads is not None)
    t0, steps, n_steps = time.time(), iter(range(1, 9)), 6 + (team_of is None) + reads_numbers
    step = lambda what: log.info("analysis %d/%d: %s (%.0f s so far)", next(steps), n_steps, what, time.time() - t0)
    step("game state from the score bug and the play-by-play")
    # the game state first: the play-by-play's lineups narrow the jersey numbers to the five on the court
    game = build_game_state(bug, pbp_info, n_samples, fps, cfg)

    step("court mapping")
    H, calib = camera.track_homographies(keypoints, motion, court, cfg.court.keypoint_conf,
                                         cfg.court.max_flow_frames, cfg.court.smoothing, cfg.court.reject_m)
    cuts = camera.confirm_cuts(cuts, H, size)
    H = camera.stabilize_homographies(H, cuts, size, cfg.court.stabilize_window, cfg.court.jump_m, calib)
    step("tracking players")
    tracks = track.track_people(dets, n, fps, motion, cuts, cfg.tracking.track_buffer)

    colors, splits, team_info = None, {}, None
    if team_of is None:
        step("teams by jersey colour")
        team_info, tracks, splits = assign_teams(tracks, H, court, cfg, team_frames)
        team_of, colors = team_info.team_of, team_info.colors
    ident = None
    if reads_numbers:
        step("jersey numbers (crops read before come from the cache)")
        on_court = identity_mod.on_court_numbers(game, pbp_info, rosters, hz, cfg.game_state.bug_lag_s)
        ident = identity_mod.build(tracks, team_of, fps, cfg.identity, jersey_reads, jersey_reader, rosters,
                                   on_court, hz)
        if ident is not None:
            tracks, team_of = ident.tracks, ident.team_of
    step("court positions, ball and events")
    pos, remap = positions_mod.player_positions(tracks, H, court, team_of, fps, cfg.tracking, cuts,
                                                numbers=ident.resolver if ident is not None else None)
    ball = ball_mod.ball_table(dets, tracks, remap, pos, H, court, fps, cfg.ball)
    ev, possession = events_mod.detect_events(ball, dets, pos, team_of, cuts, court, fps, cfg.events)
    table = output.tracking_table(pos, ball, n, fps, cfg.output.hz, cuts=cuts, seams=seam_frames(tracks, remap),
                                  speed_window_s=cfg.tracking.speed_window_s,
                                  accel_window_s=cfg.tracking.accel_window_s, possession=possession)

    joined = None
    step("10 Hz tables and the play-by-play join")
    if game is not None:
        ev = gamestate.add_events(gamestate.annotate_events(ev, game.table, fps, hz),
                                  gamestate.annotate_events(game.timeouts, game.table, fps, hz))
        table = gamestate.attach(table, game.table)
        held = output.possession_per_sample(possession, n_samples, hz, fps)
        if held is not None:
            game.summary["jersey_teams"] = gamestate.jersey_sides(game.table, held, hz)
        joined = join_pbp(game, ev, held, pbp_info, fps, cfg)
        if joined is not None:
            ev = joined.events
    names = joined.names if joined is not None else None
    if ident is not None:
        sides = game.summary.get("jersey_teams") if game is not None else None
        identity_mod.finish(ident, remap, pos.player_id.unique() if len(pos) else [], sides)
        names = ident.names = identity_mod.merge_names(ident.numbers, names)
        if game is not None:
            game.names = names
        table = identity_mod.attach_numbers(table, ident.numbers)
        ev = identity_mod.name_events(ev, names)
    if names is not None:
        table = pbp_join.attach_names(table, names)
    wide = output.wide_table(table, n_samples, hz, fps, events=ev, possession=possession)
    if game is not None:
        wide = gamestate.attach_wide(wide, game.table)
        if joined is not None:
            wide = pbp_join.attach_wide(wide, joined.per_sample)
    step("diagnostics")
    frames = diagnostics.frame_table(n, calib, dets, pos, ball)
    summary = diagnostics.summarize(frames, tracks, remap, cuts, fps, output.coverage(table, n_samples))
    summary["events"] = events_mod.summarize(ev)
    summary["players"]["team_switch_splits"] = len(splits)
    if team_info is not None:
        summary["teams"] = team_info.summary
    if game is not None:
        summary["game_state"] = game.summary
    if ident is not None:
        summary["identity"] = ident.summary
    elif cfg.identity.enabled:
        summary["identity"] = {"note": "jersey numbers not read" + (" (rapidocr is not installed)"
                                                                    if jersey_reader is not None else "")}
    log.info("analysis done in %.0f s", time.time() - t0)
    return Result(fps, size, dets, tracks, H, calib, cuts, team_of, remap, pos, ball, table, colors, summary, frames,
                  ev, possession, wide, team_info, game, identity=ident)


def join_pbp(game: gamestate.GameState, events: pd.DataFrame, held: Optional[np.ndarray], pbp_info: Optional[tuple],
             fps: float, cfg: Config) -> Optional[pbp_join.Join]:
    """The play-by-play joined to the tracking (pbp_join.join), kept on the game state; None when
    there is no play-by-play, it is not this game's, or game_state.join is off."""
    gs = cfg.game_state
    ps = game.summary.get("pbp") or {}
    if not gs.join or game.pbp is None or not len(game.pbp) or "warning" in ps or not ps.get("source"):
        return None
    extra = pbp_info[3] if pbp_info is not None and len(pbp_info) > 3 else {}
    j = pbp_join.join(game.pbp, game.table, events, cfg.output.hz, fps, held, game.summary.get("jersey_teams"),
                      extra.get("starters_override"), extra.get("game_starters"), gs.bug_lag_s, gs.match_window_s)
    game.pbp, game.lineups, game.names, game.per_sample = j.pbp, j.stints, j.names, j.per_sample
    j.summary["boxscore"] = extra.get("boxscore")
    if extra.get("starters_notes"):
        j.summary["lineups"]["box_score_notes"] = {str(k): v for k, v in extra["starters_notes"].items()}
    game.summary["pbp_join"] = j.summary
    if j.jersey_sides:
        game.summary["jersey_teams"] = {t: {k: d[k] for k in ("side", "votes", "of")} for t, d in j.jersey_sides.items()}
    return j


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
    if result.identity is not None:
        write_identity(result.identity, video, out_dir, result.stride, result.remap)
        if result.game is None and result.identity.names is not None:
            result.identity.names.to_csv(out_dir / "player_names.csv", index=False)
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


def write_identity(ident: identity_mod.Identity, video: Path, out_dir: Path, stride: int = 1,
                   remap: Optional[dict] = None) -> None:
    """player_numbers.csv (per player id: number, confidence, name), jersey_reads.csv (every
    number read, per crop), numbers.jpg (crops that showed a number, by player id, for checking by eye)."""
    if ident.numbers is not None:
        ident.numbers.to_csv(out_dir / "player_numbers.csv", index=False)
    ident.reads.to_csv(out_dir / "jersey_reads.csv", index=False)
    if len(ident.reads) and video.exists():
        import cv2
        from .jerseys import number_sheet, sheet_frames
        remap = remap or {}
        decided = {}
        if ident.numbers is not None:
            decided = {int(r.player_id): r.jersey_number for r in ident.numbers.itertuples() if r.jersey_number}
        labels = {int(t): f"id {remap.get(int(t), int(t))} #{decided.get(remap.get(int(t), int(t)), '?')}"
                  for t in ident.reads.track_id.unique()}
        frames = dict(iter_frames_at(video, sheet_frames(ident.reads), stride))
        sheet = number_sheet(frames, ident.reads, labels)
        if sheet is not None:
            cv2.imwrite(str(out_dir / "numbers.jpg"), sheet)


def write_game(game: gamestate.GameState, video: Path, out_dir: Path, stride: int = 1) -> None:
    """game_state.csv (one row per sample), game.json (teams, game id, how well the bug was read,
    the play-by-play checks), pbp_aligned.csv (the official play-by-play with video times, matched
    tracked events and lineups), lineups.csv (stints), player_names.csv (tracked ids named by the
    play-by-play), scorebug_layout.png."""
    game.table.to_csv(out_dir / "game_state.csv", index=False)
    (out_dir / "game.json").write_text(json.dumps({"teams": game.teams, **game.summary}, indent=2, default=str))
    if game.pbp is not None:
        game.pbp.to_csv(out_dir / "pbp_aligned.csv", index=False)
    for name, df in (("lineups.csv", game.lineups), ("player_names.csv", game.names)):
        if df is not None:
            df.to_csv(out_dir / name, index=False)
    if game.layout is not None and video.exists():
        import cv2
        from .scorebug import draw_layout
        shown = game.table.frame[game.table.bug_visible.astype(bool)]
        f = int(shown.iloc[len(shown) // 2]) if len(shown) else 0
        for _, img in iter_frames_at(video, [f], stride):
            cv2.imwrite(str(out_dir / "scorebug_layout.png"), draw_layout(img, game.layout))
