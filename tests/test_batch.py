"""Full games: the batch runner (which videos, which game, resuming), the Excel workbook, the
resumable model passes, frame strides, and the stages rewritten to scale to a 2-hour game, each
checked against the simple version it replaced."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

from courtvision import batch
from courtvision.ball import NO_HOLDER, hand_points, holders
from courtvision.camera import estimate_motion
from courtvision.positions import relink
from courtvision.video import cached, cached_chunks, frame_stride, iter_frames, iter_frames_at, save_video, video_info
from scene import pan_sequence, render, floor_texture

TITLE = "Cavaliers vs Warriors | 2016 NBA Finals Game 7 | NBA Classic Game | June 19, 2016"


# ------------------------------------------------------------------ which videos, which game

def _video(path, n=12, fps=10.0):
    save_video((np.full((48, 64, 3), 10 * i, np.uint8) for i in range(n)), path, fps)
    return path


def test_find_games_keeps_full_length_source_videos_only(tmp_path):
    for name in ["02_b.mp4", "01_a.mp4", "01_a_tracked.mp4", "c.mp4.part", "notes.txt"]:
        _video(tmp_path / name) if name.endswith(".mp4") else (tmp_path / name).write_text("x")
    (tmp_path / "sub").mkdir()
    _video(tmp_path / "sub" / "lebron_block.mp4")
    assert [p.name for p in batch.find_games(tmp_path, min_minutes=0.01)] == ["01_a.mp4", "02_b.mp4"]
    assert batch.find_games(tmp_path) == []            # 1.2 s videos are not games
    assert batch.find_games(tmp_path / "missing") == []


def test_title_parsing():
    slug = "07_" + batch.slug(TITLE)
    for text in (TITLE, slug):
        assert batch.teams_in_order(text) == ["CLE", "GSW"]
    assert batch.date_from_text(TITLE) == dt.date(2016, 6, 19)
    assert batch.teams_in_order("Thunder at Spurs, CLE fans") == ["OKC", "SAS", "CLE"]
    assert batch.teams_in_order("what was the min score") == []           # lower-case words are not codes
    assert batch.safe_name('a/b: "c"?') == "a b c"


def test_prepare_names_games_picks_videos_and_keeps_hand_edits(tmp_path):
    vids = tmp_path / "videos"
    vids.mkdir()
    paths = [_video(vids / f"{i:02d}_{batch.slug(t)}.mp4") for i, t in enumerate(
        [TITLE, "Raptors vs Bucks Game 6 | 2019 ECF | May 25, 2019", "Heat vs Celtics Game 7",
         "Lakers vs Heat | 2020 NBA Finals Game 6 | October 11, 2020", "Nuggets vs Heat Game 5 2023 Finals"])]
    (vids / "_games.json").write_text(json.dumps({paths[2].name: {"title": "Heat vs Celtics | Game 7 | May 29, 2023",
                                                                 "date": "2023-05-29"}}))
    out = tmp_path / "out"
    games = batch.prepare(paths, out, n_videos=3, seed=1, youtube=False, lookup_ids=False)
    assert [g.label for g in games][:4] == ["2016-06-19 CLE vs GSW", "2019-05-25 TOR vs MIL",
                                            "2023-05-29 MIA vs BOS", "2020-10-11 LAL vs MIA"]
    assert games[4].date is None and games[4].teams == "DEN MIA" and "no date" in games[4].game_id_source
    assert sum(g.marked_up_video for g in games) == 3
    picked = [g.marked_up_video for g in games]
    table = pd.read_csv(out / "games.csv", dtype=str, keep_default_na=False)
    assert len(table) == 5 and list(table.columns) == batch.COLUMNS
    # A game id pasted by hand (an nba.com address) is kept, and so are the picks.
    table.loc[0, "game_id"] = "https://www.nba.com/game/cle-vs-gsw-0041500407"
    table.loc[4, "date"] = "2023-06-12"
    table.to_csv(out / "games.csv", index=False)
    again = batch.prepare(paths, out, n_videos=3, seed=99, youtube=False, lookup_ids=False)
    assert again[0].game_id == "0041500407" and again[0].game_id_source == "games.csv"
    assert again[4].date == "2023-06-12" and [g.marked_up_video for g in again] == picked


def test_player_titles_get_teams_from_the_description_and_a_game_downloaded_twice_runs_once(tmp_path, monkeypatch):
    """Classic Games titles name players ("Lowry & Wade Duel ..."), often with no date: the
    description names the teams (and the downloader's cache has the date). Two uploads of one game
    (an NBA Classic Game and a #NBATogetherLive one) are one game: run once, never both."""
    titles = ["Lowry & Wade Duel In Thrilling ECSF Game 3 | #NBATogetherLive Classic Game",
              "The Time John Wall Forced Game 7 Against The Celtics | NBA Classic Game",
              "Wall Forces Game 7 | #NBATogetherLive Classic Game",
              "Walk-Off Winner By LBJ | #NBATogetherLive Classic Game"]
    paths = [_video(tmp_path / f"{i + 1:02d}_{batch.slug(t)}.mp4") for i, t in enumerate(titles)]
    yt = {paths[0].name: {"title": titles[0], "youtube_id": "Y9Qw4vqhXvs", "date": "2016-05-07",
                          "description": "Kyle Lowry and the Toronto Raptors take on Dwyane Wade and the Miami Heat "
                                         "in Game 3. The Heat would later face the Hornets."},
          paths[1].name: {"title": titles[1], "date": "2017-05-12",
                          "description": "The Boston Celtics visit John Wall and the Washington Wizards."},
          paths[2].name: {"title": titles[2], "date": "2017-05-12",
                          "description": "John Wall's Wizards force a Game 7 against the Celtics!"},
          paths[3].name: {"title": titles[3], "date": "2018-05-05", "description": "LeBron at the buzzer."}}
    monkeypatch.setattr(batch, "youtube_titles", lambda folder, files: yt)
    games = batch.prepare(paths, tmp_path / "out", n_videos=3, seed=0, lookup_ids=False)
    assert [g.label for g in games[:3]] == ["2016-05-07 TOR vs MIA", "2017-05-12 BOS vs WAS",
                                            "2017-05-12 WAS vs BOS"]
    assert games[2].status == "duplicate" and games[1].file in games[2].error and not games[2].marked_up_video
    assert games[3].teams == "" and games[3].date == "2018-05-05"      # the bug's team codes find it later
    assert sum(g.marked_up_video for g in games) == 3                  # three real games, not the copy
    ran = []

    def fake(g, cfg, out_root, render):
        ran.append(g.file)
        (out_root / f"{g.label}.xlsx").write_text("x")
        g.excel, g.status = f"{g.label}.xlsx", "done"
        if render:
            (out_root / f"{g.label}.mp4").write_text("x")
            g.video = f"{g.label}.mp4"
    monkeypatch.setattr(batch, "run_one", fake)
    batch.run_all(games, None, tmp_path / "out")
    assert paths[2].name not in ran and len(ran) == 3
    # A game id in the downloader's list is used as it is.
    (tmp_path / "_games.json").write_text(json.dumps({paths[3].name: {"title": titles[3], "date": "2018-05-05",
                                                                      "teams": "TOR CLE", "game_id": "0041700203"}}))
    games = batch.prepare(paths, tmp_path / "out", n_videos=3, lookup_ids=False)
    assert games[3].game_id == "0041700203" and games[3].game_id_source == "_games.json"
    assert games[3].label == "2018-05-05 TOR vs CLE" and games[2].status == "duplicate"


def test_bug_team_codes_and_a_given_date_find_the_game(monkeypatch):
    from courtvision import pbp
    monkeypatch.setattr(pbp, "games_on", lambda d, timeout=20: [{"game_id": "0041700203", "away": "TOR", "home": "CLE"}]
                        if d == dt.date(2018, 5, 5) else [])
    assert pbp.resolve_game_id(None, "03_walk_off_winner_by_lbj", ["TOR", "CLE"], date="2018-05-05")[0] == "0041700203"
    assert pbp.resolve_game_id(None, "03_walk_off_winner_by_lbj", ["TOR", "CLE"])[0] is None


def test_run_all_resumes_and_survives_a_failure(tmp_path, monkeypatch):
    paths = [_video(tmp_path / f"{i:02d}_game.mp4") for i in range(3)]
    out = tmp_path / "out"
    games = batch.prepare(paths, out, n_videos=1, seed=0, youtube=False, lookup_ids=False)
    calls = []

    def fake(g, cfg, out_root, render):
        calls.append(g.file)
        if g.file == "01_game.mp4" and calls.count(g.file) == 1:
            raise RuntimeError("CUDA out of memory")
        (out_root / f"{g.label}.xlsx").write_text("x")
        g.excel, g.status = f"{g.label}.xlsx", "done"
        if render:
            (out_root / f"{g.label}.mp4").write_text("x")
            g.video = f"{g.label}.mp4"
        return {"file": g.file}

    monkeypatch.setattr(batch, "run_one", fake)
    last_game, last = batch.run_all(games, None, out)
    assert calls == ["00_game.mp4", "01_game.mp4", "02_game.mp4"] and last == {"file": "02_game.mp4"}
    assert [g.status for g in games] == ["done", "failed", "done"] and "out of memory" in games[1].error
    assert (out / "data" / games[1].label / "error.txt").exists()
    # The rerun (a new session reads games.csv) only does the failed game.
    games = batch.prepare(paths, out, n_videos=1, youtube=False, lookup_ids=False)
    batch.run_all(games, None, out)
    assert calls[3:] == ["01_game.mp4"] and all(g.status == "done" for g in games)
    # A low drive stops before starting a game.
    (out / games[0].excel).unlink()
    games = batch.prepare(paths, out, n_videos=1, youtube=False, lookup_ids=False)
    batch.run_all(games, None, out, min_free_gb=1e12)
    assert len(calls) == 4


def test_game_ids_come_from_nba_com_when_stats_is_blocked(tmp_path, monkeypatch):
    """stats.nba.com does not answer some cloud machines: the games page on www.nba.com links each
    game as /game/<away>-vs-<home>-<id>, and a host that timed out three times in a row is not asked
    again."""
    import urllib.error
    from courtvision import pbp
    html = ('<a href="/game/bos-vs-lal-0040900407">Game 7</a><a href="/game/bos-vs-lal-0040900407/box-score">'
            '</a><a href="https://www.nba.com/game/orl-vs-lal-0040800405">x</a>')
    assert pbp.games_in_page(html) == [{"game_id": "0040900407", "away": "BOS", "home": "LAL"},
                                       {"game_id": "0040800405", "away": "ORL", "home": "LAL"}]
    asked = []

    class Reply:
        headers = {}

        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        asked.append(req.full_url)
        if "stats.nba.com" in req.full_url:
            raise urllib.error.URLError(TimeoutError("timed out"))
        return Reply(html.encode() if "date=2010-06-17" in req.full_url else b"<html></html>")
    monkeypatch.setattr(pbp, "_DOWN", set())
    monkeypatch.setattr(pbp, "_FAILS", {})
    monkeypatch.setattr(pbp.urllib.request, "urlopen", urlopen)
    for _ in range(pbp.DOWN_AFTER + 2):
        assert pbp.find_game_id(dt.date(2010, 6, 17), ["LAL", "BOS"]) == "0040900407"
    assert sum("stats.nba.com" in u for u in asked) == pbp.DOWN_AFTER   # then skipped
    assert batch.scoreboard_reachable() is False                  # 2016-06-19: no game in our fake page
    monkeypatch.setattr(batch, "scoreboard_reachable", lambda timeout=20: True)
    video = _video(tmp_path / "Celtics vs Lakers Game 7 2010 NBA Finals.mp4")
    (tmp_path / "_games.json").write_text(json.dumps({video.name: {
        "title": "Celtics vs Lakers | 2010 NBA Finals Game 7 | June 17, 2010", "date": "2010-06-17"}}))
    g, = batch.prepare([video], tmp_path / "out", n_videos=0, youtube=False)
    assert g.game_id == "0040900407" and g.game_id_source.startswith("NBA scoreboard 2010-06-17")


# ------------------------------------------------------------------ resumable passes, strides

def test_chunked_pass_resumes_after_a_disconnect_and_matches_one_pass(tmp_path):
    video = _video(tmp_path / "v.mp4", n=10)
    data = np.arange(23)
    seen_prev = []

    def part(start, count, prev, fail_at=None):
        if fail_at is not None and start >= fail_at:
            raise ConnectionError("runtime disconnected")
        seen_prev.append(None if prev is None else int(prev[-1]))
        chunk = data[start:start + count]
        return chunk, len(chunk)

    with pytest.raises(ConnectionError):
        cached_chunks(tmp_path, video, "stage", "s", lambda s, c, p: part(s, c, p, fail_at=10), np.concatenate, 5)
    assert len(list(tmp_path.glob("v_stage_*_part*.pkl"))) == 2          # frames 0-9 kept
    seen_prev.clear()
    got = cached_chunks(tmp_path, video, "stage", "s", part, np.concatenate, 5)
    assert np.array_equal(got, data) and seen_prev == [9, 14, 19]     # resumed at frame 10, previous part handed on
    assert not list(tmp_path.glob("*part*")) and len(list(tmp_path.glob("v_stage_*.pkl"))) == 1
    assert np.array_equal(cached_chunks(tmp_path, video, "stage", "s", None, None, 5), data)   # finished: one file
    assert np.array_equal(cached_chunks(None, video, "stage", "s", part, np.concatenate, 5), data)


def test_cut_short_cache_file_is_recomputed(tmp_path):
    video = _video(tmp_path / "v.mp4", n=3)
    assert cached(tmp_path, video, "x", 1, lambda: [1, 2]) == [1, 2]
    path = next(tmp_path.glob("v_x_*.pkl"))
    path.write_bytes(path.read_bytes()[:5])                            # a disconnect while writing
    assert cached(tmp_path, video, "x", 1, lambda: [3]) == [3]


def test_frame_stride_and_starting_mid_video(tmp_path):
    assert [frame_stride(f, 30) for f in (29.97, 30, 50, 59.94, 60, 120)] == [1, 1, 1, 2, 2, 4]
    assert frame_stride(59.94, 0) == 1
    video = _video(tmp_path / "v.mp4", n=10, fps=20)
    fps, n, _ = video_info(video, 2)
    assert fps == 10 and n == 5
    lum = lambda frames: [int(round(f.mean() / 10)) for f in frames]
    assert lum(iter_frames(video, 2)) == [0, 2, 4, 6, 8]
    assert lum(iter_frames(video, 2, start=2)) == [4, 6, 8] and lum(iter_frames(video, 1, start=7)) == [7, 8, 9]
    got = list(iter_frames_at(video, [3, 1], 2))
    assert [f for f, _ in got] == [1, 3] and lum(img for _, img in got) == [2, 6]


def test_camera_motion_in_pieces_equals_one_pass():
    tex = floor_texture()
    frames = [render(P, tex) for P in pan_sequence(24)]
    frames[12] = frames[12][:, ::-1].copy()                              # a cut
    one, cuts = estimate_motion(iter(frames))
    st, parts, pcuts = {}, [], []
    for a in range(0, 24, 7):
        m, c = estimate_motion(iter(frames[a:a + 7]), state=st)
        parts += m
        pcuts += c
    assert pcuts == cuts and len(parts) == len(one) and st["t"] == 24
    assert all((x is None and y is None) or np.allclose(x, y) for x, y in zip(parts, one))


# ------------------------------------------------------------------ rewritten stages vs the originals

def _relink_reference(pos, team_of, fps, max_gap_s=1.0, max_speed_mps=11.0, slack_m=1.0):
    """positions.relink before full games: every pair of tracks, one assignment matrix."""
    ends = {}
    for tid, g in pos.sort_values("frame").groupby("track_id"):
        xy = g[["x_m", "y_m"]].to_numpy()
        ends[tid] = (g.frame.iloc[0], g.frame.iloc[-1], np.median(xy[:5], 0), np.median(xy[-5:], 0))
    cands = []
    for a, (_, a_last, _, a_end) in ends.items():
        for b, (b_first, _, b_start, _) in ends.items():
            if a == b or team_of.get(a, -1) != team_of.get(b, -1):
                continue
            gap = b_first - a_last
            if gap <= 0 or gap > max_gap_s * fps:
                continue
            reach = slack_m + max_speed_mps * gap / fps
            dist = float(np.hypot(*(b_start - a_end)))
            if dist <= reach:
                cands.append((dist / reach + gap / (max_gap_s * fps), a, b))
    prv = {}
    if cands:
        heads, tails = sorted({a for _, a, _ in cands}), sorted({b for _, _, b in cands})
        hi, ti = {a: i for i, a in enumerate(heads)}, {b: j for j, b in enumerate(tails)}
        W = np.zeros((len(heads), len(tails)))
        for c, a, b in cands:
            W[hi[a], ti[b]] = c - 10.0
        for i, j in zip(*linear_sum_assignment(W)):
            if W[i, j] < 0:
                prv[tails[j]] = heads[i]
    remap = {}
    for tid in prv:
        root = tid
        while root in prv:
            root = prv[root]
        remap[int(tid)] = int(root)
    return remap


def test_windowed_relink_matches_the_all_pairs_version():
    rng = np.random.default_rng(3)
    rows, team_of, tid = [], {}, 0
    for start in rng.integers(0, 3000, 400):            # 400 short tracks, many breaks close in time
        length = int(rng.integers(5, 60))
        x0, y0 = rng.uniform(2, 26), rng.uniform(1, 14)
        rows += [(int(start + k), tid, x0 + 0.03 * k, y0) for k in range(length)]
        team_of[tid] = int(rng.integers(0, 2))
        tid += 1
    pos = pd.DataFrame(rows, columns=["frame", "track_id", "x_m", "y_m"])
    got, want = relink(pos, team_of, 30.0, slack_m=3.0), _relink_reference(pos, team_of, 30.0, slack_m=3.0)
    assert len(want) > 30 and got == want


def _holders_reference(ball_px, tracks, remap, fps=30.0, hold_distance=0.35, max_rel_speed=1.5):
    """ball.holders' per-frame loop before full games (without the hidden-ball fill, which is unchanged)."""
    n = len(ball_px)
    out = np.full(n, NO_HOLDER)
    players = tracks[tracks.role == "player"]
    by_frame = {f: g for f, g in players.groupby("frame")}
    vel = {}
    for tid, g in players.sort_values("frame").groupby("track_id"):
        c = np.column_stack([(g.x1 + g.x2) / 2, (g.y1 + g.y2) / 2])
        v = np.gradient(c, g.frame.to_numpy(), axis=0) if len(g) > 1 else np.zeros((1, 2))
        vel.update({(int(f), int(tid)): x for f, x in zip(g.frame, v)})
    centre = (ball_px[:, :2] + ball_px[:, 2:]) / 2
    ball_v = np.gradient(centre, axis=0)
    for f in range(n):
        g = by_frame.get(f)
        if g is None or np.isnan(centre[f, 0]):
            continue
        best, best_d = NO_HOLDER, np.inf
        for r in g.itertuples():
            h = max(r.y2 - r.y1, 1.0)
            d = np.min(np.linalg.norm(hand_points((r.x1, r.y1, r.x2, r.y2)) - centre[f], axis=1)) / h
            if r.x1 <= centre[f, 0] <= r.x2 and r.y1 <= centre[f, 1] <= r.y2:
                d *= 0.5
            rel = np.linalg.norm(ball_v[f] - vel.get((f, int(r.track_id)), 0)) * fps / h
            if d <= hold_distance and not rel > max_rel_speed and d < best_d:
                best, best_d = remap.get(int(r.track_id), int(r.track_id)), d
        out[f] = best
    return out


def test_vectorised_holder_matches_the_per_frame_loop():
    rng = np.random.default_rng(5)
    n, rows = 400, []
    base = rng.uniform(100, 900, (6, 2))
    for f in range(n):
        for k in range(6):
            if rng.random() < 0.9:
                x, y = base[k] + [2.0 * np.sin(f / 20 + k), 1.5 * f / 10]
                rows.append((f, k + 10 * (f // 150), "player" if k < 5 else "referee", x - 20, y - 90, x + 20, y, 0.9))
    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    ball = np.full((n, 4), np.nan)
    who = tracks[tracks.role == "player"].groupby("frame").first()
    for f in range(n):
        if f in who.index and rng.random() < 0.8:
            r = who.loc[f]
            cx, cy = r.x1 + rng.uniform(-5, 45), r.y1 + rng.uniform(10, 60)
            ball[f] = (cx - 5, cy - 5, cx + 5, cy + 5)
    remap = {13: 3, 11: 1}
    want = _holders_reference(ball, tracks, remap)
    got = holders(ball, tracks, remap, max_hidden=0)
    assert (want != NO_HOLDER).sum() > 100 and np.array_equal(got, want)


# ------------------------------------------------------------------ pipeline.run on a 60 fps "game", interrupted

def _encoded_video(path, n, size=(320, 180), fps=60.0):
    """Raw frame i shows i in two flat halves (i // 16 and i % 16, in steps of 16), so a stand-in
    model can tell which frame it was given."""
    def frames():
        for i in range(n):
            img = np.zeros((size[1], size[0], 3), np.uint8)
            img[:, : size[0] // 2] = 16 * (i // 16) + 8
            img[:, size[0] // 2:] = 16 * (i % 16) + 8
            yield img
    save_video(frames(), path, fps)
    return path


def _raw_index(img):
    w = img.shape[1]
    return int(round((img[:, : w // 2].mean() - 8) / 16)) * 16 + int(round((img[:, w // 2:].mean() - 8) / 16))


def test_run_processes_every_other_frame_in_pieces_and_resumes(tmp_path, monkeypatch, broadcast_cam):
    from test_pipeline import N, scene
    from courtvision import detect, pipeline
    from courtvision.config import Config

    P, *_, size = broadcast_cam
    dets, kps = scene(P)                                   # what the models "see" on processed frame p
    video = _encoded_video(tmp_path / "game.mp4", 2 * N, size)   # 60 fps: processed at 30, frame p = raw 2p
    seen, fail = [], {"after": None}

    def fake_objects(frames, model, cfg, device=None, total=None):
        rows = []
        for local, img in enumerate(frames):
            p = _raw_index(img) // 2
            seen.append(p)
            if fail["after"] is not None and len(seen) > fail["after"]:
                raise ConnectionError("runtime disconnected")
            rows.append(dets[dets.frame == p].assign(frame=local))
        return pd.concat(rows, ignore_index=True) if rows else dets.iloc[:0]

    def fake_keypoints(frames, model, cfg, device=None, batch_size=16, total=None):
        out = [kps[_raw_index(img) // 2] for img in frames]
        return np.stack(out) if out else np.zeros((0, 18, 3))

    monkeypatch.setattr(detect, "detect_objects", fake_objects)
    monkeypatch.setattr(detect, "detect_keypoints", fake_keypoints)
    cfg = Config.load(None, output={"cache_dir": str(tmp_path / "stubs"), "write_video": False},
                      video={"chunk_s": 1.0}, game_state={"enabled": False})   # pieces of 30 frames
    fail["after"] = 70                                     # the runtime dies in the third piece
    with pytest.raises(ConnectionError):
        pipeline.run(video, cfg, tmp_path / "out")
    assert len(list((tmp_path / "stubs").glob("game_detect_*_part*.pkl"))) == 2
    fail["after"], seen[:] = None, []
    r = pipeline.run(video, cfg, tmp_path / "out")
    assert seen == list(range(60, N))                      # only the piece that was cut short is redone
    assert r.stride == 2 and r.fps == 30.0 and len(r.homographies) == N
    assert not list((tmp_path / "stubs").glob("*part*"))
    pd.testing.assert_frame_equal(r.detections.reset_index(drop=True), dets.reset_index(drop=True), check_dtype=False)
    # Same dataset as one uninterrupted pass with no pieces.
    one = pipeline.run(video, Config.load(None, output={"cache_dir": None, "write_video": False},
                                          video={"chunk_s": 0}, game_state={"enabled": False}), write_outputs=False)
    pd.testing.assert_frame_equal(r.tracking, one.tracking)
    # The marked-up video is drawn on the processed frames, at 30 fps.
    pipeline.render(r, video, tmp_path / "marked.mp4", cfg)
    fps, n, _ = video_info(tmp_path / "marked.mp4")
    assert abs(fps - 30.0) < 0.01 and n == N


def test_one_slow_answer_does_not_cut_a_host_off(monkeypatch):
    """stats.nba.com sometimes times out and then answers: the play-by-play must still be asked for
    after a slow box score (one timeout cost a game its play-by-play)."""
    import urllib.error
    from courtvision import pbp
    replies = iter(["timeout", "ok", "timeout", "timeout", "ok"])

    class Reply:
        headers = {}

        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        if next(replies) == "timeout":
            raise urllib.error.URLError(TimeoutError("timed out"))
        return Reply()
    monkeypatch.setattr(pbp, "_DOWN", set())
    monkeypatch.setattr(pbp, "_FAILS", {})
    monkeypatch.setattr(pbp, "RETRIES", 0)            # count single requests (retries: test_mirror.py)
    monkeypatch.setattr(pbp.urllib.request, "urlopen", urlopen)
    url = "https://stats.nba.com/stats/x"
    with pytest.raises(urllib.error.URLError):
        pbp._get(url, 1)
    assert pbp._get(url, 1) == {}                      # answered after one timeout
    for _ in range(2):
        with pytest.raises(urllib.error.URLError):
            pbp._get(url, 1)
    assert pbp._get(url, 1) == {} and not pbp._DOWN    # two in a row is still not "down"


def test_run_all_writes_each_game_to_its_own_data_folder(tmp_path, monkeypatch, broadcast_cam):
    """The real pipeline through run_all: the tables land in data/<game>/ (where the workbook and
    notebook 00 read them), not in a subfolder named after the video."""
    from test_pipeline import N, scene
    from courtvision import detect
    from courtvision.config import Config

    P, *_, size = broadcast_cam
    dets, kps = scene(P)
    (tmp_path / "games").mkdir()
    video = _encoded_video(tmp_path / "games" / "01_lowry_wade_duel_in_thrilling_ecsf_game_3.mp4", N, size, fps=30.0)

    def fake_objects(frames, model, cfg, device=None, total=None):
        rows = [dets[dets.frame == _raw_index(img)].assign(frame=i) for i, img in enumerate(frames)]
        return pd.concat(rows, ignore_index=True) if rows else dets.iloc[:0]

    def fake_keypoints(frames, model, cfg, device=None, batch_size=16, total=None):
        out = [kps[_raw_index(img)] for img in frames]
        return np.stack(out) if out else np.zeros((0, 18, 3))
    monkeypatch.setattr(detect, "detect_objects", fake_objects)
    monkeypatch.setattr(detect, "detect_keypoints", fake_keypoints)
    cfg = Config.load(None, output={"cache_dir": str(tmp_path / "stubs"), "write_video": False},
                      game_state={"enabled": False})
    out = tmp_path / "out"
    games = batch.prepare([video], out, n_videos=0, youtube=False, lookup_ids=False)
    games[0].label = "2016-05-07 TOR vs MIA"
    last_game, result = batch.run_all(games, cfg, out, only=batch.pick(games, "Lowry"), min_free_gb=0)
    assert games[0].status == "done", games[0].error
    data = out / "data" / "2016-05-07 TOR vs MIA"
    for name in ("tracking.parquet", "tracking_wide.csv", "events.csv", "diagnostics.json"):
        assert (data / name).exists(), name
    assert not [p for p in data.iterdir() if p.is_dir()]
    assert (out / "2016-05-07 TOR vs MIA.xlsx").exists() and result is not None


def test_half_precision_uses_the_argument_this_ultralytics_knows(monkeypatch):
    """Newer Ultralytics replaced half=True with quantize=16 and warns on every predict call that
    passes half (thousands of lines over a game); older ones only know half."""
    import sys
    import types
    from courtvision.detect import _precision_args
    assert _precision_args(False) == {}
    cfg = types.ModuleType("ultralytics.cfg")
    pkg = types.ModuleType("ultralytics")
    pkg.cfg = cfg
    monkeypatch.setitem(sys.modules, "ultralytics", pkg)
    monkeypatch.setitem(sys.modules, "ultralytics.cfg", cfg)
    cfg.DEFAULT_CFG_DICT = {"quantize": None, "half": False}
    assert _precision_args(True) == {"quantize": 16}
    cfg.DEFAULT_CFG_DICT = {"half": False}
    assert _precision_args(True) == {"half": True}


def test_one_game_only(tmp_path, monkeypatch):
    """ONLY_GAME in notebook 00: a row number or part of the name picks one game; the others are
    left as they are and stay in games.csv."""
    titles = [TITLE, "Lowry & Wade Duel | Raptors vs Heat | May 7, 2016",
              "Kawhi Game 7 Winner | 76ers vs Raptors | May 12, 2019"]
    paths = [_video(tmp_path / f"{i + 1:02d}_{batch.slug(t)}.mp4") for i, t in enumerate(titles)]
    out = tmp_path / "out"
    games = batch.prepare(paths, out, n_videos=0, youtube=False, lookup_ids=False)
    assert batch.pick(games, None) == games and batch.pick(games, 2) == [games[2]]
    assert batch.pick(games, "lowry") == [games[1]] and batch.pick(games, "2019-05-12") == [games[2]]
    with pytest.raises(ValueError, match="matches 2 games"):
        batch.pick(games, "Raptors")
    with pytest.raises(ValueError, match="rows 0 to 2"):
        batch.pick(games, 5)
    ran = []

    def fake(g, cfg, out_root, render):
        ran.append((g.file, render))
        (out_root / f"{g.label}.xlsx").write_text("x")
        g.excel, g.status = f"{g.label}.xlsx", "done"
        return "result"
    monkeypatch.setattr(batch, "run_one", fake)
    last_game, result = batch.run_all(games, None, out, only=batch.pick(games, "Lowry"))
    assert ran == [(paths[1].name, False)] and last_game is games[1] and result == "result"
    table = pd.read_csv(out / "games.csv", dtype=str, keep_default_na=False)
    assert list(table.status) == ["to do", "done", "to do"]


def test_tracking_sheet_leaves_out_empty_samples_and_names_each_slot(tmp_path):
    """The workbook's Tracking 10 Hz sheet: samples with nobody and no ball on the court (pregame,
    ads, replays) are left out, each slot gets its player's name and jersey number next to its id
    ("00" stays "00"), and EXCEL_ONLY in notebook 00 rewrites the workbook from data/<game>/ alone."""
    import openpyxl
    from courtvision.excel import tracking_sheet
    wide = pd.DataFrame({"sample": [0, 1, 2, 3], "time_s": [0.0, 0.1, 0.2, 0.3], "frame": [0, 3, 6, 9],
                         "period": [None, 1, 1, 1],
                         "a1_id": [None, 7.0, 7.0, None], "a1_x_m": [None, 1.0, 1.1, None],
                         "b1_id": [None, None, 9.0, None], "b1_x_m": [None, None, 5.0, None],
                         "ball_x_m": [None, None, None, 3.0]})
    names = pd.DataFrame({"player_id": [7, 9], "player_name": ["K. Lowry", None], "jersey_number": ["00", None]})
    t = tracking_sheet(wide, names)
    assert t["sample"].tolist() == [1, 2, 3]                       # sample 0: nothing on the court
    assert list(t.columns[3:9]) == ["period", "a1_id", "a1_name", "a1_number", "a1_x_m", "b1_id"]
    assert t.a1_name.tolist()[:2] == ["K. Lowry", "K. Lowry"] and t.a1_number.tolist()[:2] == ["00", "00"]
    assert t.a1_name.isna().iloc[2] and t.a1_number.isna().iloc[2]
    assert t.b1_name.isna().all() and "b1_number" in t.columns
    assert tracking_sheet(wide, None, tracked_only=False).equals(wide)

    paths = [_video(tmp_path / f"01_{batch.slug(TITLE)}.mp4")]
    out = tmp_path / "out"
    games = batch.prepare(paths, out, n_videos=0, youtube=False, lookup_ids=False)
    assert batch.rebuild_workbooks(games, out) == []               # no tables yet: skipped
    data = out / "data" / games[0].label
    data.mkdir(parents=True)
    wide.to_csv(data / "tracking_wide.csv", index=False)
    names.to_csv(data / "player_names.csv", index=False)
    pd.DataFrame({"sample": [1, 2], "time_s": [0.1, 0.2], "object": ["player", "player"], "id": [7, 7],
                  "team": ["Team A", "Team A"], "x_m": [1.0, 1.1], "y_m": [2.0, 2.0], "speed_mps": [1.0, 1.0],
                  "has_ball": [False, True]}).to_parquet(data / "tracking.parquet", index=False)
    (xlsx,) = batch.rebuild_workbooks(games, out)
    assert xlsx == out / f"{games[0].label}.xlsx" and games[0].excel == xlsx.name
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    rows = list(wb["Tracking 10 Hz"].iter_rows(values_only=True))
    assert len(rows) == 4 and rows[1][rows[0].index("a1_name")] == "K. Lowry" and rows[1][rows[0].index("a1_number")] == "00"
    game = {r[0]: r[1] for r in wb["Game"].iter_rows(values_only=True) if r[0]}
    assert game["Rows on the Tracking 10 Hz sheet"].startswith("3 of 4 samples")
    players = list(wb["Players"].iter_rows(values_only=True))
    assert players[1][players[0].index("jersey_number")] == "00"
