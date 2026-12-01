"""Game state from score bug reads (gamestate.py) and the official play-by-play (pbp.py).

No OCR and no network here: the reads are what the bug shows in a scripted game moment
(tests/bug_scene.py), with misreads and gaps added, and the play-by-play is built in both NBA.com
formats.
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from bug_scene import bug_reads, clock_display, pbp_json as actions, shot_display, truth
from courtvision import gamestate as gsm
from courtvision import pbp

HZ, FPS = 10.0, 30.0


# --------------------------------------------------------------------------- parsing

def test_parse_clock_and_shot_clock():
    assert gsm.parse_clock("7:45") == [(4650, 4659, 0.0)]
    assert gsm.parse_clock("45.3") == [(453, 453, 0.0)]
    assert gsm.parse_clock(":04.2") == [(42, 42, 0.0)]
    assert gsm.parse_clock("12:00") == [(7200, 7200, 0.0)]
    assert gsm.parse_clock("1O:3S") == [(6350, 6359, 0.0)]          # O and S misread for 0 and 5
    assert gsm.parse_clock("7.45") == [(4650, 4659, 0.5)]           # colon read as a dot
    assert set(gsm.parse_clock("453")) == {(2930, 2939, 1.0), (453, 453, 1.0)}   # 4:53 or 45.3
    assert gsm.parse_clock("") == [] and gsm.parse_clock("LAL") == [] and gsm.parse_clock("13:00") == []
    assert gsm.parse_shot("14") == [(140, 149, 0.0), (131, 139, 0.3)]
    assert gsm.parse_shot("4.2") == [(42, 42, 0.0)]
    assert gsm.parse_shot("") == [] and gsm.parse_shot("99") is None


def test_parse_period_team_and_clock_text():
    for text, p in [("4TH", 4), ("Q2", 2), ("2ND QTR", 2), ("1st", 1), ("3rd", 3), ("OT", 5), ("2OT", 6),
                    ("OT2", 6), ("HALF", 2), ("END 3RD", 3), ("FINAL", None), ("LAL", None), ("", None)]:
        assert gsm.parse_period(text) == p, text
    assert gsm.parse_team("GS") == "GSW" and gsm.parse_team("LAL") == "LAL" and gsm.parse_team("UTAH") == "UTA"
    assert gsm.parse_team("XYZ") is None and gsm.parse_team("88") is None
    assert gsm.teams_in_text("02_cavaliers_vs_warriors_game_7_2016_finals") == ["CLE", "GSW"]
    assert [gsm.clock_text(t) for t in (4653, 600, 599, 453, 0)] == ["7:45", "1:00", "59.9", "45.3", "0.0"]


# --------------------------------------------------------------------------- decoders

def scripted_clock(rng=None):
    """Q1 ends (clock runs out), Q2 starts at 12:00 after a break, then a stoppage."""
    segs = [("run", 52, 80), ("stop", 0, 30), ("stop", 7200, 40), ("run", 7200, 120), ("stop", None, 50),
            ("run", None, 60)]
    out, run = [], []
    c = None
    for kind, start, n in segs:
        c = start if start is not None else c
        for _ in range(n):
            out.append(c)
            run.append(kind == "run" and c > 0)
            if kind == "run":
                c = max(c - 1, 0)
    return np.array(out, float), np.array(run)


def test_clock_decoder_reads_through_misreads_and_gaps():
    rng = np.random.default_rng(1)
    clock, running = scripted_clock()
    reads = []
    for c in clock:
        u = rng.random()
        if u < 0.1:
            reads.append([])                                         # bug hidden / unreadable
        elif u < 0.15:
            reads.append(gsm.parse_clock(f"{rng.integers(0, 12)}:{rng.integers(0, 60):02d}"))   # misread
        else:
            reads.append(gsm.parse_clock(clock_display(c)))
    dec, run = gsm.decode_clock(reads)
    # Above one minute the bug shows whole seconds, so a stop inside a second can't be placed to
    # the tenth: the decoded clock must show what the bug showed, and be within that second.
    shown = np.array([clock_display(c) for c in clock])
    assert np.mean(np.array([clock_display(c) for c in dec]) == shown) >= 0.97
    assert np.abs(dec - clock).max() <= 9 and np.mean(np.abs(dec - clock) <= 1) >= 0.8
    assert np.mean(run == running) >= 0.93
    # the 1-second display still pins the clock to 0.1 s: where "11:59" first shows, the clock is 11:59.9
    k = int(np.argmax(clock == 7199))
    assert abs(dec[k] - 7199) <= 1


def test_viterbi_chunks_do_not_change_the_answer():
    clock, _ = scripted_clock()
    reads = [gsm.parse_clock(clock_display(c)) for c in clock]
    S = gsm.CLOCK_MAX + 1
    a, _ = gsm.decode_clock(reads)
    # same decode with tiny chunks (the backward pass recomputes each chunk)
    import courtvision.gamestate as g
    orig = g.viterbi
    try:
        g.viterbi = lambda n, ns, step, em, chunk=1000: orig(n, ns, step, em, chunk=7)
        b, _ = g.decode_clock(reads)
    finally:
        g.viterbi = orig
    assert np.array_equal(a, b) and S == 7201


def test_score_shot_clock_period_and_timeouts_decoders():
    truth_score = [88] * 30 + [90] * 30 + [93] * 30
    reads = list(truth_score)
    reads[10], reads[45], reads[46] = 86, 9, None       # misreads and a gap
    assert list(gsm.decode_score(reads)) == truth_score
    p = gsm.decode_period([1] * 20 + [None] * 10 + [2] * 20 + [7] + [2] * 5)
    assert list(p) == [1] * 30 + [2] * 26 or list(p) == [1] * 20 + [2] * 36
    assert list(gsm.decode_timeouts([5] * 20 + [4] * 20 + [7] + [4] * 10)) == [5] * 20 + [4] * 31
    # shot clock: runs with the game clock, resets to 24, blank when switched off
    shot = list(range(240, 199, -1)) + [240] * 10 + [None] * 10
    running = np.array([True] * 41 + [False] * 20)
    reads = [gsm.parse_shot(shot_display(s)) if s is not None else [] for s in shot]
    dec = gsm.decode_shot_clock(reads, running)
    assert np.all(np.abs(dec[:51] - np.array(shot[:51], float)) <= 10) and np.isnan(dec[51:]).all()


def test_carry_mask():
    ok = np.array([1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
    vals = np.array([5] * 8 + [6] * 8)
    m = gsm.carry_mask(ok, vals, 2)
    assert m[:8].all()                                  # a gap with the same value on both sides
    assert m[8:10].all() and not m[10:].any()           # carried 2 samples after the last read


# --------------------------------------------------------------------------- reads table -> state

def test_decode_reads_gives_every_field():
    n = 220
    state, summary = gsm.decode_reads(bug_reads(n, rng=np.random.default_rng(0)), n, HZ, FPS)
    tr = pd.DataFrame([truth(s / HZ) for s in range(n)])
    assert np.mean(np.abs(state.game_clock_s * 10 - tr.clock) <= 1) == 1.0
    assert (state.clock_running.astype(bool) == tr.running).mean() >= 0.98
    assert (state.away_score == tr.score_a).all() and (state.home_score == tr.score_b).all()
    assert (state.away_timeouts_left == tr.to_a).all() and (state.home_timeouts_left == tr.to_b).all()
    assert (state.period == 4).all()
    assert np.nanmax(np.abs(state.shot_clock_s * 10 - tr.shot)) <= 10
    assert summary["teams_on_bug"] == {"away": "LAL", "home": "BOS"}
    assert summary["game_clock"]["consistent_share"] >= 0.9 and summary["bug_visible_share"] < 1
    assert set(state.game_state_source.dropna()) == {"bug", "carried"}
    # the 2 s replay is bridged (stopped/running clock crosses it without a jump)
    assert state.game_clock_s.notna().all()


def test_home_first_and_long_gaps():
    n = 220
    hidden = set(range(45, 160))      # 11.5 s with no bug, then the 2 s replay: the clock stops in there
    state, _ = gsm.decode_reads(bug_reads(n, sides=("b", "a"), hidden=hidden), n, HZ, FPS, home_first=True)
    tr = pd.DataFrame([truth(s / HZ) for s in range(n)])
    # the last reading carries on for 5 s (the score as last read, the clock running on as it was)
    assert (state.away_score.iloc[:95] == tr.score_a.iloc[:95]).all() and (state.home_score.iloc[:95] == 91).all()
    assert np.allclose(state.game_clock_s.iloc[:80], tr.clock.iloc[:80] / 10)
    assert state.clock_running.iloc[:80].all()
    # nothing is invented after that (the free throws and the stoppage are inside the gap), except
    # what the bug shows the same on both sides of it: the home score, the period
    gap = slice(95, 180)
    assert state[["away_score", "game_clock_s"]].iloc[gap].isna().all().all() and state.clock_running.iloc[gap].isna().all()
    assert (state.home_score == 91).all() and (state.period == 4).all()
    assert (state.game_state_source.iloc[gap] == "carried").all()
    after = slice(180, n)
    assert (state.away_score.iloc[after] == 92).all()
    assert np.allclose(state.game_clock_s.iloc[after], tr.clock.iloc[after] / 10)


def test_clock_stopped_or_running_through_a_gap_is_filled():
    clock = np.r_[np.arange(600, 500, -1), np.full(100, 500), np.arange(500, 400, -1)].astype(float)
    reads = [gsm.parse_clock(clock_display(c)) for c in clock]
    for k in list(range(20, 90)) + list(range(120, 190)):        # 7 s gaps: running, then stopped
        reads[k] = []
    dec, run, ok, keep = gsm.decode_game_clock(reads, carry=10)
    assert keep.all() and np.allclose(dec, clock)
    assert run[20:90].all() and not run[120:190].any()


# --------------------------------------------------------------------------- play-by-play

@pytest.mark.parametrize("fmt", ["live", "v3"])
def test_normalize_both_formats(fmt):
    df = pbp.normalize(actions(fmt))
    assert list(df.columns) == pbp.PBP_COLUMNS and len(df) == 9
    assert df.attrs["teams"] == {"away": "CLE", "home": "GSW"}
    assert df.clock_s.iloc[1] == 70.0 and df.action.tolist()[:4] == ["period", "shot", "shot", "timeout"]
    assert df.made.iloc[1] and df.points.iloc[1] == 2 and df.points.iloc[5] == 1
    assert (df.score_away.tolist()[-1], df.score_home.tolist()[-1]) == (92, 91)   # filled forward in v3
    charged = pbp.charged_timeouts(df)
    assert charged.tolist() == [False, False, False, True, False, False, False, False, False]


def test_timeout_rules():
    # 2017-18 rules: seven per game, four at most in Q4, two after its 3:00 mark, two per overtime
    assert pbp.timeouts_left(2, 0, 0, 0, 2, 300) == 5
    assert pbp.timeouts_left(2, 0, 0, 0, 4, 600) == 4        # enters Q4 with 5: capped at 4
    assert pbp.timeouts_left(4, 1, 0, 0, 4, 400) == 3
    assert pbp.timeouts_left(4, 1, 0, 0, 4, 170) == 2        # after 3:00: two at most
    assert pbp.timeouts_left(5, 2, 1, 0, 4, 100) == 1
    assert pbp.timeouts_left(7, 4, 2, 0, 4, 10) == 0
    assert pbp.timeouts_left(7, 4, 2, 1, 5, 200) == 1        # overtime: two of its own


def test_game_ids_and_dates(monkeypatch):
    assert pbp.parse_game_id("https://www.nba.com/game/cle-vs-gsw-0041500407/play-by-play") == "0041500407"
    assert pbp.parse_game_id("nba_0022300061.mp4") == "0022300061" and pbp.parse_game_id("clip_12.mp4") is None
    assert pbp.season_of("0041500407") == 2015 and pbp.season_of("0029800001") == 1998
    for text in ["nba_2016-06-19_cle_gsw", "20160619_finals", "01_cavaliers_vs_warriors_june_19_2016",
                 "game 7, 19 June 2016"]:
        assert pbp.date_in_text(text) == dt.date(2016, 6, 19), text
    assert pbp.resolve_game_id("0041500407", "x")[0] == "0041500407"
    assert pbp.resolve_game_id(None, "game_0041500407")[0] == "0041500407"
    monkeypatch.setattr(pbp, "games_on", lambda d, timeout=20: [{"game_id": "0041500407", "away": "CLE", "home": "GSW"}]
                        if d == dt.date(2016, 6, 19) else [])
    gid, how = pbp.resolve_game_id(None, "01_cavaliers_vs_warriors_june_19_2016")
    assert gid == "0041500407" and "scoreboard" in how
    assert pbp.resolve_game_id(None, "lebron_block")[0] is None


def test_fetch_tries_both_sources_caches_and_reads_files(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, timeout):
        calls.append(url)
        if "cdn.nba.com" in url:
            raise OSError("blocked")
        return actions("v3")
    monkeypatch.setattr(pbp, "_get", fake_get)
    df, src = pbp.fetch("0041500407", tmp_path)
    assert src == "NBA Stats playbyplayv3" and len(df) == 9 and len(calls) == 2
    again, src2 = pbp.fetch("0041500407", tmp_path)        # from the cache: no request
    assert len(calls) == 2 and src2 == src and again.equals(df)
    f = tmp_path / "game.json"
    f.write_text(json.dumps(actions("live")))
    from_file, src3 = pbp.fetch("0041500407", None, pbp_file=f)
    assert src3 == "file game.json" and len(from_file) == 9

    def offline(url, timeout):
        raise OSError("offline")
    monkeypatch.setattr(pbp, "_get", offline)
    none, why = pbp.fetch("0022300061", tmp_path)
    assert none is None and "offline" in why


def state_for_pbp(n=220, swap=False, score_offset=0):
    """Decoded bug state for the scripted moment (Q4 1:06 -> 0:49), scores as CLE 88 / GSW 91."""
    reads = bug_reads(n, sides=("b", "a") if swap else ("a", "b"))
    for c in ("score_a", "score_b"):
        reads[c] = [str(int(v) + score_offset) if isinstance(v, str) else v for v in reads[c]]
    state, _ = gsm.decode_reads(reads, n, HZ, FPS)
    return state


def test_merge_places_actions_checks_scores_and_counts_timeouts():
    df = pbp.normalize(actions("live"))
    state = state_for_pbp()
    st, aligned, timeouts, summary = pbp.merge(state, df, "0041500407", HZ, FPS)
    assert "warning" not in summary and summary["score_agreement"] >= 0.95
    assert set(st.game_state_source) == {"bug+pbp", "pbp"} or set(st.game_state_source) == {"bug+pbp"}
    # the 1:02 layup: the clock shows 1:02 from 3.1 s to 4.0 s of video
    lay = aligned[aligned.description.str.startswith("Love")].iloc[0]
    assert lay.sample_start == 31 and lay.sample_end == 40
    # everything at 58.0 happened in the stoppage (8.0 s to 13.0 s of video, both ends included)
    at58 = aligned[aligned.clock_s == 58.0]
    assert len(at58) == 4 and (at58.sample_start == 80).all() and (at58.sample_end == 130).all()
    # actions before the video (12:00, 1:10) are not placed; all the others are
    assert aligned.sample_start.iloc[:2].isna().all() and aligned.sample_start.iloc[2:].notna().all()
    assert summary["mapped_share"] == 1.0
    # 2015-16 is before the 2017-18 timeout rules: timeouts used are counted (the official one and
    # the won challenge are not charged), timeouts left stay as the bug shows them
    assert summary["season"] == "2015-16" and summary["timeouts"].startswith("used counts only")
    assert st.home_timeouts_used.iloc[0] == 0 and st.home_timeouts_used.iloc[200] == 1
    assert (st.away_timeouts_used == 0).all()
    assert st.home_timeouts_left.iloc[0] == 5 and st.home_timeouts_left.iloc[200] == 4
    # timeouts as events, at the frame their game-clock time first shows
    assert timeouts.cause.tolist() == ["GSW", "official", "GSW challenge won"]
    assert timeouts.frame.tolist() == [240, 240, 630] and summary["timeouts_in_video"] == 3


def test_merge_fixes_the_bug_side_and_rejects_the_wrong_game():
    df = pbp.normalize(actions("v3"))
    st, _, _, summary = pbp.merge(state_for_pbp(swap=True), df, "0041700407", HZ, FPS)
    assert summary.get("bug_home_first") and summary["score_agreement"] >= 0.95
    assert st.away_score.iloc[0] == 88 and st.home_score.iloc[0] == 91 and st.away_score.iloc[200] == 92
    # 2017-18 on: timeouts left counted by the rules. Under 3:00 of Q4 two at most; GSW used one.
    assert summary["timeouts"].startswith("counted")
    assert (st.away_timeouts_left == 2).all()
    assert st.home_timeouts_left.iloc[0] == 2 and st.home_timeouts_left.iloc[200] == 1
    assert summary["home_timeouts_bug_agreement"] == 0.0     # the made-up bug shows 5 and 4
    st, _, timeouts, summary = pbp.merge(state_for_pbp(score_offset=20), df, "0041700407", HZ, FPS)
    assert "warning" in summary and not len(timeouts)
    assert st.away_score.iloc[0] == 108     # the bug's own reading is kept


def test_events_and_dataset_columns():
    state = state_for_pbp()
    ev = pd.DataFrame({"frame": [30, 300], "event": ["shot", "possession_change"], "team": [0, 1]})
    out = gsm.annotate_events(ev, state, FPS, HZ)
    assert out.period.tolist() == [4, 4] and out.game_clock.iloc[0] == "1:05"
    table = pd.DataFrame({"sample": [0, 0, 100], "object": ["player", "ball", "player"]})
    t = gsm.attach(table, state)
    assert list(t.columns[-len(gsm.DATASET_COLUMNS):]) == gsm.DATASET_COLUMNS and t.period.tolist() == [4, 4, 4]
    wide = pd.DataFrame({"sample": [0, 1], "time_s": [0, 0.1], "frame": [0, 3], "possession_team": [0, 0],
                         "event": [None, None], "p1_x_m": [1.0, 1.1]})
    w = gsm.attach_wide(wide, state)
    assert list(w.columns[:5]) == ["sample", "time_s", "frame", "possession_team", "event"]
    assert list(w.columns[5:5 + len(gsm.DATASET_COLUMNS)]) == gsm.DATASET_COLUMNS and w.columns[-1] == "p1_x_m"


def test_jersey_teams_from_baskets():
    n = 200
    away = np.r_[[10] * 30, [12] * 90, [15] * 80].astype(float)       # away scores at samples 30 and 120
    home = np.r_[[8] * 80, [10] * 90, [11] * 30].astype(float)        # home at 80 and 170
    state = pd.DataFrame({"away_score": away, "home_score": home})
    pos = np.full(n, -1)
    pos[0:35], pos[40:85], pos[90:125], pos[130:175] = 1, 0, 1, 0      # the scoring team had the ball before
    sides = gsm.jersey_sides(state, pos, HZ)
    assert sides == {"1": {"side": "away", "votes": 2, "of": 2}, "0": {"side": "home", "votes": 2, "of": 2}}
    assert gsm.jersey_sides(state.iloc[:100], pos[:100], HZ) == {}    # one basket each: not enough
    pos[40:85] = 1                                                     # possession wrong at one basket
    assert gsm.jersey_sides(state, pos, HZ) == {}                      # 2 of 3 is not a clear majority
