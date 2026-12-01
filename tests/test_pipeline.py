"""End to end after the models: a synthetic broadcast play with ten players and a lob pass.

Ten players (two teams, white and dark-blue jerseys) jog across a real NBA court seen by a
broadcast camera. Player 0 holds the ball, throws a one-second lob to player 1, who keeps it.
Detections and keypoints are what perfect models would report. The test checks the 10 Hz dataset:
every player and the ball in every sample, positions to within centimetres, one id per player,
teams, and the ball's ground track during the pass.
"""
import numpy as np
import pandas as pd

from courtvision.config import Config
from courtvision.court import NBA, apply_h
from courtvision.pipeline import analyze, write
from courtvision.video import save_video
from conftest import floor_homography
from players import SKIN, draw_player, finish, floor

FPS, N = 30.0, 90
JERSEY = {0: (240, 240, 240), 1: (140, 40, 20)}  # BGR
START = [(6, 4), (11, 9), (8, 12), (13, 3), (4, 7.6), (9, 5), (12, 7), (7, 10), (14, 11), (5, 2)]
VEL = 1.5  # m/s along x


def truth(i, f):
    x, y = START[i]
    return np.array([x + VEL * f / FPS, y])


def ball_pos(f):
    a, b = np.r_[truth(0, f), 1.0], np.r_[truth(1, f), 1.0]
    if f < 25:
        return a
    if f < 55:
        t = (f - 25) / FPS
        return a + (b - a) * t + np.array([0, 0, 0.5 * 9.81 * t * (1.0 - t)])
    return b


def project(P, X):
    x = P @ np.r_[X, 1.0]
    return x[:2] / x[2]


def scene(P):
    rows, kps = [], np.zeros((N, 18, 3))
    G = np.linalg.inv(floor_homography(P))
    for f in range(N):
        for i in range(10):
            x, y = truth(i, f)
            foot, head = project(P, [x, y, 0]), project(P, [x, y, 2.0])
            h = foot[1] - head[1]
            rows.append((f, "player", foot[0] - 0.15 * h, head[1], foot[0] + 0.15 * h, foot[1], 0.9))
        u, v = project(P, ball_pos(f))
        rows.append((f, "ball", u - 5, v - 5, u + 5, v + 5, 0.6))
        img = apply_h(G, NBA.keypoints)
        kps[f] = np.column_stack([img, np.full(18, 0.9)])
    return pd.DataFrame(rows, columns=["frame", "role", "x1", "y1", "x2", "y2", "conf"]), kps


def frames_for(dets, size):
    """Broadcast-like frames (tests/players.py): wood floor, players with skin, numbers and trim."""
    def render(wanted):
        rng = np.random.default_rng(0)
        skins = [SKIN[i % len(SKIN)] for i in range(10)]
        for f in wanted:   # streamed, like the real video reader
            img = floor(size[1], size[0], rng, paint=JERSEY[1])
            people = dets[(dets.frame == f) & (dets.role == "player")].reset_index(drop=True)
            for k in sorted(range(len(people)), key=lambda k: people.y2[k]):   # far players first
                r = people.iloc[k]
                draw_player(img, (r.x1 + r.x2) / 2, r.y2, r.y2 - r.y1, JERSEY[int(k >= 5)], JERSEY[int(k < 5)],
                            skins[k], rng, number=7 + k)
            yield f, finish(img, rng)
    return render


def test_synthetic_play(tmp_path, broadcast_cam):
    P, *_, size = broadcast_cam
    dets, kps = scene(P)
    motion = [None] + [np.eye(3)] * (N - 1)
    cfg = Config.load(None, output={"cache_dir": None, "write_video": True})
    r = analyze(dets, kps, motion, [], FPS, size, cfg, team_frames=frames_for(dets, size))

    # One id per player, matched to the truth by position at frame 0.
    pos = r.positions
    assert pos.player_id.nunique() == 10
    first = pos[pos.frame == 0].set_index("player_id")[["x_m", "y_m"]]
    who = {i: int(((first - truth(i, 0)) ** 2).sum(axis=1).idxmin()) for i in range(10)}
    assert len(set(who.values())) == 10
    assert len({r.team_of[who[i]] for i in range(5)}) == 1 and r.team_of[who[0]] != r.team_of[who[5]]
    assert r.team_of[who[0]] == 0 and r.teams.summary["unsure_tracks"] == 0   # team 0 = the white jerseys

    # The 10 Hz table: 30 samples (0 to 2.9 s), all ten players and the ball in each.
    t = r.tracking
    assert t["sample"].nunique() == 30 and np.allclose(np.diff(sorted(t.time_s.unique())), 0.1)
    per = t.groupby(["sample", "object"]).size().unstack()
    assert (per.player == 10).all() and (per.ball == 1).all()
    p0 = t[(t.object == "player") & (t.id == who[0])].set_index("time_s")
    assert np.allclose(p0.loc[1.5, ["x_m", "y_m"]].to_numpy(float), truth(0, 45), atol=0.05)
    assert abs(p0.speed_mps.median() - VEL) < 0.05
    players = t[t.object == "player"]
    assert np.allclose(players.speed_mps, VEL, atol=0.1)          # every sample, track ends included
    assert players.accel_mps2.abs().max() < 0.3                   # jogging at constant speed
    # A pass within one team: no possession change, no shot (no hoop in the picture).
    assert r.events.empty and set(t.possession) == {r.team_of[who[0]]}
    assert len(r.wide) == 30 and r.wide.possession_team.nunique() == 1
    assert r.diagnostics["dataset"]["all_players_share"] == 1.0

    # Ball: held by player 0, then a straight ground line during the lob, then held by player 1.
    b = r.ball
    assert b.holder[10] == who[0] and b.holder[80] == who[1]
    flight = b[(b.frame >= 25) & (b.frame < 55) & (b.source == "flight")]
    assert len(flight) >= 15, b.source[20:60].tolist()
    for row in flight.itertuples():
        assert np.hypot(row.x_m - ball_pos(row.frame)[0], row.y_m - ball_pos(row.frame)[1]) < 0.8  # an arm away
    ball10 = t[t.object == "ball"]
    assert set(ball10.source) <= {"held", "flight"} and t[t.has_ball].id.isin([who[0], who[1]]).all()

    video = tmp_path / "play.mp4"
    save_video((np.zeros((size[1], size[0], 3), np.uint8) for _ in range(N)), video, FPS)
    write(r, video, tmp_path / "out", cfg)
    out = pd.read_parquet(tmp_path / "out" / "tracking.parquet")
    assert set(out.team.dropna()) == {"Team A", "Team B"} and len(out) == len(t)
    wide = pd.read_csv(tmp_path / "out" / "tracking_wide.csv")
    assert len(wide) == 30 and sum(c.endswith("_accel_mps2") for c in wide.columns) == 11   # 10 players + ball
    for name in ["tracking.csv", "tracking_wide.csv", "events.csv", "events.parquet", "players_per_frame.parquet", "ball_per_frame.parquet", "frames.csv",
                 "diagnostics.json", "teams.jpg", "play_tracked.mp4"]:
        assert (tmp_path / "out" / name).exists(), name


def test_game_state_in_the_dataset(tmp_path, broadcast_cam):
    """The same play with a score bug read at every sample and the game's play-by-play: the clip
    starts at 59.0 in Q4, the clock stops at 58.0 after one second and GSW calls a timeout."""
    from bug_scene import bug_reads, pbp_json
    from courtvision import gamestate, pbp
    from courtvision.diagnostics import report

    P, *_, size = broadcast_cam
    dets, kps = scene(P)
    motion = [None] + [np.eye(3)] * (N - 1)
    cfg = Config.load(None, output={"cache_dir": None, "write_video": False})
    bug = {"layout": None, "reads": bug_reads(30, t0=7.0), "note": ""}
    play = ("0041700407", pbp.normalize(pbp_json("v3")), "NBA Stats playbyplayv3")
    r = analyze(dets, kps, motion, [], FPS, size, cfg, team_frames=frames_for(dets, size), bug=bug, pbp_info=play)

    t = r.tracking
    assert set(gamestate.DATASET_COLUMNS) <= set(t.columns) and t.period.eq(4).all()
    at = lambda s: t[t["sample"] == s].iloc[0]
    assert at(0).game_clock_s == 59.0 and at(0).clock_running and at(20).game_clock_s == 58.0 and not at(20).clock_running
    assert (at(0).away_score, at(0).home_score) == (90, 91)
    # timeouts left from the play-by-play (2017-18 rules: two at most under 3:00 of Q4), GSW uses one
    assert (at(0).away_timeouts_left, at(0).home_timeouts_left, at(20).home_timeouts_left) == (2, 2, 1)
    assert set(r.game.table.game_state_source) == {"bug+pbp"}       # the bug, checked against the play-by-play
    to = r.events[r.events.event == "timeout"]
    assert to.frame.tolist() == [30, 30] and to.cause.tolist() == ["GSW", "official"]
    assert (to.game_clock == "58.0").all() and (to.period == 4).all()
    w = r.wide
    i = list(w.columns).index("event")
    assert list(w.columns[i + 1:i + 1 + len(gamestate.DATASET_COLUMNS)]) == gamestate.DATASET_COLUMNS
    g = r.diagnostics["game_state"]
    assert g["pbp"]["score_agreement"] == 1.0 and g["teams"] == {"away": "CLE", "home": "GSW"}
    assert "play-by-play of game 0041700407" in report(r.diagnostics)
    # joined to the tracking (pbp_join.py): each official action in the clip at one sample, the
    # official possession and actions per sample; this play-by-play names no players, so no lineups
    j = g["pbp_join"]
    # the clip ends during the stoppage, before the bug shows the free throws: they are not in it
    assert j["official_actions_in_video"] == 2 and "official" in report(r.diagnostics)
    p = r.game.pbp
    assert p[p["sample"].notna()].action.tolist() == ["timeout", "timeout"] and (p[p.action == "timeout"]["sample"] == 10).all()
    assert (p[p.action == "free_throw"].placed_by == "not in the video").all()
    assert {"pbp_possession", "pbp_event", "away_on_court", "home_on_court"} <= set(w.columns)
    assert w.pbp_event.iloc[10].startswith("GSW: Warriors Timeout") and w.pbp_possession.iloc[25] == "GSW"

    video = tmp_path / "play.mp4"
    save_video((np.zeros((size[1], size[0], 3), np.uint8) for _ in range(N)), video, FPS)
    write(r, video, tmp_path / "out", cfg)
    out = tmp_path / "out"
    assert len(pd.read_csv(out / "game_state.csv")) == 30 and (out / "game.json").exists()
    assert (out / "pbp_aligned.csv").exists() and "timeout" in set(pd.read_csv(out / "events.csv").event)
    wide = pd.read_csv(out / "tracking_wide.csv")
    assert wide.game_clock_s.iloc[0] == 59.0 and wide.home_timeouts_left.iloc[-1] == 1

    # The game's workbook (one per game in the batch run), read back.
    import openpyxl
    from courtvision.excel import write_workbook
    info = {"label": "2018-06-08 GSW vs CLE", "title": "Warriors vs Cavaliers Game 4", "file": "04_game.mp4",
            "date": "2018-06-08", "game_id": "0041700407", "game_id_source": "NBA scoreboard"}
    xlsx = write_workbook(out, tmp_path / "2018-06-08 GSW vs CLE.xlsx", info)
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    assert wb.sheetnames == ["Game", "Tracking 10 Hz", "Events", "Players", "Play-by-play"]   # no lineups here
    game = {r[0]: r[1] for r in wb["Game"].iter_rows(values_only=True) if r[0]}
    assert game["NBA.com game id"] == "0041700407" and game["Away team"] == "CLE" and game["Home team"] == "GSW"
    assert game["Official play-by-play"].startswith("used") and game["  score agreement with the bug"] == 1
    assert "Play-by-play joined to the tracking" in game and "clock stop 2" in game["  how each action was placed in the video"]
    pbp_head = next(wb["Play-by-play"].iter_rows(values_only=True))
    assert pbp_head[:5] == ("period", "game_clock", "time_s", "sample", "frame") and "placed_by" in pbp_head
    rows = list(wb["Tracking 10 Hz"].iter_rows(values_only=True))
    head = list(rows[0])
    assert len(rows) == 31 and head[:5] == ["sample", "time_s", "frame", "possession_team", "event"]
    assert rows[1][head.index("game_clock_s")] == 59 and rows[-1][head.index("home_timeouts_left")] == 1
    assert rows[1][head.index("a1_id")] is not None and isinstance(rows[1][head.index("a1_has_ball")], bool)
    assert {"a5_speed_mps", "b5_accel_mps2", "ball_x_m", "period", "away_score"} <= set(head)
    players = list(wb["Players"].iter_rows(values_only=True))
    assert len(players) == 11 and players[0][:3] == ("player_id", "team", "first_seen_s")
    assert sum(1 for _ in wb["Events"].iter_rows()) == len(pd.read_csv(out / "events.csv")) + 1
    assert not list(tmp_path.glob("*.tmp.xlsx"))
