"""All settings in one place. Defaults live here; configs/default.yaml overrides them."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Models:
    detector: str = "models/player_detector.pt"        # YOLO detect: Player, Ref, Ball, Hoop
    court_keypoints: str = "models/court_keypoints.pt"  # YOLO pose: 18 court landmarks (court.py)
    device: str | None = None                           # None = cuda if available


@dataclass
class Detection:
    imgsz: int = 1280            # broadcast balls are 15-30 px at 1280; smaller loses them
    conf: float = 0.25           # players and referees
    ball_conf: float = 0.10      # the ball is small and blurred, so it gets a lower bar
    batch_size: int = 16
    half: bool = True            # half-precision inference on a GPU (about twice as fast on a T4; no effect on CPU)
    # Model class names for each role, so a model with other names only needs a config change.
    class_names: dict[str, list[str]] = field(default_factory=lambda: {
        "player": ["Player"], "referee": ["Ref", "Referee"], "ball": ["Ball"], "hoop": ["Hoop"]})


@dataclass
class Video:
    max_fps: float = 30.0            # faster videos (59.94 fps broadcasts) are processed at every 2nd frame (0: every frame)
    chunk_s: float = 600.0           # model passes over a long video are saved every this many seconds of video,
                                     # so a disconnect loses at most one piece (0: one piece)


@dataclass
class Court:
    standard: str = "nba"            # nba | fiba
    keypoint_conf: float = 0.5       # keypoints below this are ignored
    keypoint_imgsz: int = 640
    max_flow_frames: int = 150       # longest stretch the mapping is carried on camera motion alone
    smoothing: float = 0.5           # weight on the camera-tracked mapping when a keypoint fit agrees
    reject_m: float = 1.5            # keypoint fits this far from the tracked mapping are rejected
    stabilize_window: int = 7        # frames in the temporal smoothing of the mapping (<= 1: off)
    jump_m: float = 1.0              # a frame whose mapping jumps this far from its neighbours is replaced


@dataclass
class Tracking:
    track_buffer: int = 60           # frames a lost track survives (screens in the paint)
    relink_max_gap_s: float = 1.0    # join a track that ends to one that starts this soon after
    relink_max_speed_mps: float = 11.0  # a track break is only refused above a humanly impossible speed
    smoother: str = "rts"            # rts (Kalman + backward pass), kalman (forward only, live), moving_average
    smooth_window_s: float = 0.3     # moving_average only
    accel_sigma: float = 4.0         # Kalman: how hard players accelerate (m/s^2, white-noise model)
    meas_sigma: float = 0.3          # Kalman: foot-point noise on the court (m)
    max_speed_mps: float = 11.0      # velocity cap: faster than any NBA sprint (kinematics.MAX_SPEED_MPS)
    min_track_s: float = 0.25        # ids seen for less than this (after relinking) are dropped
    max_players_per_team: int = 5    # extra boxes in a frame go to the shortest-lived ids
    split_team_switches: bool = True # split a track whose jersey colour changes team mid-way (an ID swap)
    max_fill_s: float = 0.5          # gaps up to this long inside a track are interpolated
    speed_window_s: float = 0.5      # Savitzky-Golay window for speed on the 10 Hz path (kinematics.py)
    accel_window_s: float = 1.0      # wider window for acceleration (a second derivative is noisier)


@dataclass
class Teams:
    crops_per_track: int = 12        # torso crops per track, spread over its life...
    crops_every: int = 60            # ...or one every this many frames on long tracks...
    max_crops_per_track: int = 40    # ...up to this many
    max_occlusion: float = 0.3       # prefer views whose torso is covered less than this by someone in front
    palette_size: int = 24           # colours the jersey histograms are built on
    min_on_court: float = 0.5        # tracks on the court less than this share of the time don't shape the teams
    referee_ratio: float = 0.7       # a "player" this much closer to the referees' colours than any team's is a referee (0: off)


@dataclass
class Ball:
    max_speed_px: float = 90.0       # per frame; faster jumps are false detections
    max_gap_frames: int = 20         # image-space gaps up to this are interpolated
    hold_distance: float = 0.35      # ball-to-hand distance, as a fraction of the player's box height
    max_rel_speed: float = 1.5       # a held ball moves with the player: under this many box heights/s
    max_flight_s: float = 3.0        # longest free-ball stretch drawn as a straight ground line


@dataclass
class Events:
    min_control_s: float = 0.3       # a team gains possession after holding the ball this long
    rim_frac: float = 0.25           # rim height inside the hoop box, from its top, as a share of its height
    max_drop_s: float = 0.5          # ball seen above the rim, then below it within this time
    make_debounce_s: float = 2.0     # at most one make per this many seconds
    max_shot_flight_s: float = 3.5   # longer from release to rim: not one shot by the last holder
    confirm_window_s: float = 12.0   # a make is confirmed when the other team gains control within this


@dataclass
class GameState:
    """The broadcast score bug and the official play-by-play (scorebug.py, gamestate.py, pbp.py)."""
    enabled: bool = True             # read the score bug (needs rapidocr; skipped with a warning if missing)
    layout_frames: int = 40          # frames spread over the video searched for the bug
    # The bug's fields by hand, if it is not found (or found wrongly): field -> [x1, y1, x2, y2] as
    # fractions of the frame. Fields: game_clock, shot_clock, period, score_a, score_b, team_a, team_b.
    fields: dict[str, list[float]] = field(default_factory=dict)
    home_first: bool = False         # US broadcasts list the away team first (left or top); True if this one doesn't
    max_carry_s: float = 5.0         # bug off screen or unreadable: the last reading is carried this long
    game_id: str | None = None       # NBA.com game id or game address; None: from the file name (id, or date + teams)
    date: str | None = None          # the game's date (YYYY-MM-DD) when the file name has none: with the teams on the bug, finds the game id
    pbp: bool = True                 # fetch the game's official play-by-play from NBA.com when the game is known
    pbp_file: str | None = None      # a play-by-play JSON saved from NBA.com, instead of fetching
    boxscore: bool = True            # also fetch the box score: full names, jersey numbers, who starts each period
    join: bool = True                # join the play-by-play to the tracking: moments, matched events, lineups, names
    bug_lag_s: float = 1.0           # the bug's score changes this long after the ball goes in
    match_window_s: float = 3.0      # a detected event and an official action this close in time (s) can be one


@dataclass
class Identity:
    """Jersey numbers matched to the game's rosters (jerseys.py, rosters.py, identity.py)."""
    enabled: bool = True             # read jersey numbers (needs rapidocr; skipped with a warning if missing)
    every_s: float = 0.2             # one crop per track this often...
    min_height_px: float = 80.0      # ...of boxes at least this tall (numbers on smaller players are unreadable)...
    max_occlusion: float = 0.5       # ...covered less than this by someone in front
    max_crops_per_track: int = 150
    max_crops: int = 15000           # per video: about an hour of OCR on Colab's CPU (a 30 s clip needs about 1,000)
    scales: list[int] = field(default_factory=lambda: [160, 256])   # text-detector input sizes (short side, px)
    min_score: float = 0.6           # OCR reads below this confidence are dropped
    min_posterior: float = 0.9       # a track's number is decided at this posterior probability
    view_gap_s: float = 0.6          # reads further apart than this are separate views (count as more evidence)
    partial: float = 0.3             # chance a two-digit number is read as one of its digits
    off_roster: float = 0.02         # prior weight on numbers not on the roster (late signings, changed numbers)
    on_court_share: float = 0.85     # prior weight on the five on the court, when the play-by-play's lineups are known
    max_overlap_s: float = 0.1       # tracks of one number joined only if on screen together at most this long
    link_llr: float = 4.0            # join two tracks when their reads say "one player" by this log-likelihood ratio (e^4 = 55 to 1)
    refuse_llr: float = 3.0          # refuse a court relink when the reads say "two players" by this (e^3 = 20 to 1)
    split_llr: float = 5.0           # split a track when its reads before and after say "two players" by this (150 to 1)
    split_switches: bool = True      # split a track where its number changes (an ID swap between teammates)
    roster_csv: str | None = None    # rosters by season or date (team, number, player, season / from-to): instead of NBA.com
    season_rosters: bool = True      # no box score: fetch the season's rosters of the bug's teams from NBA.com


@dataclass
class Output:
    dir: str = "output"
    cache_dir: str | None = "stubs"  # model passes are cached here per video; None disables
    hz: float = 10.0                 # samples per second in tracking.parquet
    team_names: list[str] = field(default_factory=lambda: ["Team A", "Team B"])
    write_video: bool = True         # annotated video with a top-down minimap, for checking by eye


@dataclass
class Config:
    models: Models = field(default_factory=Models)
    video: Video = field(default_factory=Video)
    detection: Detection = field(default_factory=Detection)
    court: Court = field(default_factory=Court)
    tracking: Tracking = field(default_factory=Tracking)
    teams: Teams = field(default_factory=Teams)
    ball: Ball = field(default_factory=Ball)
    events: Events = field(default_factory=Events)
    game_state: GameState = field(default_factory=GameState)
    identity: Identity = field(default_factory=Identity)
    output: Output = field(default_factory=Output)

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Config":
        """Defaults, then the YAML file, then keyword overrides (e.g. output={"hz": 25})."""
        cfg = cls()
        if path is not None:
            _merge(cfg, yaml.safe_load(open(path)) or {})
        _merge(cfg, overrides)
        return cfg


def _merge(obj: Any, data: dict[str, Any]) -> None:
    names = {f.name for f in fields(obj)}
    for key, value in data.items():
        if key not in names:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
