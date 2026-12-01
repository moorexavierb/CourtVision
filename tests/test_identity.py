"""Jersey numbers matched to rosters (jerseys.py, rosters.py, identity.py): the evidence model,
rosters from the box score / a CSV / NBA Stats, which jersey is which team, relinking by number,
ID swaps between teammates, the OCR on rendered numbers and the whole thing inside analyze."""
import json

import numpy as np
import pandas as pd
import pytest

from courtvision import identity, jerseys, rosters
from courtvision.config import Config, Identity as IdentityCfg
from courtvision.jerseys import Evidence, decide, evidence_of, track_evidence
from courtvision.positions import relink
from courtvision.rosters import Rosters

FPS = 30.0


def reads_of(rows):
    """Reads table from (frame, track, number, score)."""
    return pd.DataFrame([(f, t, n, s, 0, 0, 10, 20) for f, t, n, s in rows], columns=jerseys.READ_COLUMNS)


def roster_table(numbers_by_team: dict, sides=("away", "home")) -> Rosters:
    rows = []
    for (team, nums), side in zip(numbers_by_team.items(), sides):
        for k, n in enumerate(nums):
            rows.append({"team": team, "side": side, "number": str(n), "person_id": 1000 * (side == "home") + k,
                         "name": f"{team} player {n}", "source": "box score"})
    return Rosters(pd.DataFrame(rows, columns=rosters.ROSTER_COLUMNS), dict(zip(sides, numbers_by_team)), "box score")


# --------------------------------------------------------------------------- evidence and decisions

def test_normalize_number():
    assert [jerseys.normalize_number(v) for v in ["#23", 23.0, " 7 ", "05", "00", "0", "123", "x", None]] == \
        ["23", "23", "7", "5", "00", "0", None, None, None]


def test_views_and_decisions():
    # one clear read is not enough without a roster (about 86%), a second view is
    one = evidence_of(reads_of([(0, 1, "23", 1.0)]), FPS)
    assert one.views == 1 and decide(one)[0] is None and 0.8 < decide(one)[1] < 0.9
    # reads 0.1 s apart are one view of the player: they don't add up to a decision
    same_view = evidence_of(reads_of([(0, 1, "23", 1.0), (3, 1, "23", 1.0), (6, 1, "23", 1.0)]), FPS)
    assert same_view.views == 1 and decide(same_view)[0] is None
    two = evidence_of(reads_of([(0, 1, "23", 1.0), (60, 1, "23", 0.9)]), FPS)
    assert two.views == 2 and decide(two)[0] == "23"
    # with a roster, one view decides
    prior = identity.roster_prior(["0", "3", "11", "23", "30"])
    assert decide(one, prior)[0] == "23"
    # a two-digit number read as one of its digits points at the roster's number holding it
    partial = evidence_of(reads_of([(0, 1, "3", 1.0), (60, 1, "3", 1.0), (120, 1, "23", 0.8)]), FPS)
    assert decide(partial, identity.roster_prior(["11", "23", "30", "7"]))[0] == "23"
    # one wrong read among right ones
    noisy = evidence_of(reads_of([(0, 1, "8", 0.9), (60, 1, "33", 0.8), (120, 1, "8", 0.95), (180, 1, "8", 0.7)]), FPS)
    assert decide(noisy)[0] == "8"
    # "6" and "8": both digits of 68, which the reads can't rule out without a roster
    two_digits = evidence_of(reads_of([(0, 1, "8", 0.9), (60, 1, "6", 0.8), (120, 1, "8", 0.95)]), FPS)
    assert decide(two_digits)[0] is None and "68" in two_digits.top_reads()
    assert decide(two_digits, identity.roster_prior(["6", "8", "11", "23"]))[0] == "8"
    assert (one + two).views == 3 and (one + two).first == 0 and (one + two).last == 60
    assert "23" in two.top_reads()


def test_plan_spreads_and_caps_crops():
    rows = [(f, 1, "player", 0, 0, 50, 120, 0.9) for f in range(300)] + \
           [(f, 2, "player", 400, 0, 430, 60, 0.9) for f in range(300)] + \
           [(f, 3, "referee", 600, 0, 650, 120, 0.9) for f in range(300)]
    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    p = jerseys.plan(tracks, FPS, every_s=0.2, min_height_px=80, per_track=20, total=1000)
    assert set(p) == {1}                         # track 2 is too small, track 3 a referee
    assert len(p[1]) == 20 and p[1][0] == 0 and p[1][-1] >= 290
    assert len(jerseys.plan(tracks, FPS, total=10)[1]) == 10


# --------------------------------------------------------------------------- rosters

def test_rosters_from_the_box_score_only_for_the_bug_teams():
    from pbp_game import roster
    box = roster()
    r = rosters.game_rosters({"away": "CLE", "home": "GSW"}, box, "0041500407")
    assert r.source == "box score" and r.teams == {"away": "CLE", "home": "GSW"}
    assert r.player("CLE", str(2544 % 50))["name"] == "LeBron James"
    assert set(r.table.side) == {"away", "home"} and r.side_team("home") == "GSW"
    # the bug shows other teams: the box score is of another game and is not used
    wrong = rosters.game_rosters({"away": "LAL", "home": "BOS"}, box, "0041500407", season_rosters=False)
    assert wrong.source == "none" and not len(wrong.table) and "not the teams on the score bug" in wrong.notes[0]
    # no teams on the bug (a clip without a score bug): only a game id set by hand is trusted
    assert rosters.game_rosters({}, box, "0041500407").source == "none"
    given = rosters.game_rosters({}, box, "0041500407", game_id_given=True, box_teams={"away": "CLE", "home": "GSW"})
    assert given.source == "box score" and given.teams == {"away": "CLE", "home": "GSW"}


def test_bug_teams_from_the_reads():
    reads = pd.DataFrame({"team_a": ["LAL", "LAL", "1AL", None], "team_b": ["BOS", "BOS", "BOS", "B0S"]})
    assert rosters.bug_teams({"reads": reads}) == {"away": "LAL", "home": "BOS"}
    assert rosters.bug_teams({"reads": reads}, home_first=True) == {"away": "BOS", "home": "LAL"}
    assert rosters.bug_teams({"reads": None}) == {} and rosters.bug_teams(None) == {}


def test_roster_csv_by_season_and_by_dates(tmp_path):
    p = tmp_path / "rosters.csv"
    pd.DataFrame({"Tm": ["GSW", "GSW", "GSW", "CLE", "CLE", "LAL"],
                  "No.": ["30", "11", "30", "23", "0", "24"],
                  "Player": ["Stephen Curry", "Klay Thompson", "Someone Else", "LeBron James", "Kevin Love", "Kobe Bryant"],
                  "Season": ["2016", "2016", "2010", "2015-16", "2015-16", "2016"]}).to_csv(p, index=False)
    t, note = rosters.from_csv(p, {"away": "CLE", "home": "GSW"}, season=2015)
    assert note == "season 2015-16" and sorted(t.name) == ["Kevin Love", "Klay Thompson", "LeBron James", "Stephen Curry"]
    assert set(t[t.team == "CLE"].side) == {"away"}
    # dated stints: a player traded mid-season is listed with the team of that day
    q = tmp_path / "stints.csv"
    pd.DataFrame({"team": ["Cleveland Cavaliers", "CLE", "BKN"], "number": ["#1", "1", "1"],
                  "player": ["A", "B", "C"], "from": ["2016-10-01", "2017-02-01", "2016-10-01"],
                  "to": ["2017-01-31", "2017-06-30", "2017-06-30"]}).to_csv(q, index=False)
    import datetime as dt
    t, note = rosters.from_csv(q, {"away": "CLE", "home": "BKN"}, date=dt.date(2017, 3, 1))
    assert sorted(t.name) == ["B", "C"] and note.startswith("stints covering")
    r = rosters.game_rosters({"away": "CLE", "home": "GSW"}, None, "0041500407", roster_csv=p, season_rosters=False)
    assert r.source.startswith("roster file rosters.csv") and len(r.numbers("GSW")) == 2


def test_nba_stats_team_roster(tmp_path):
    js = {"resultSets": [{"name": "CommonTeamRoster", "headers": ["TeamID", "PLAYER", "NUM", "PLAYER_ID"],
                          "rowSet": [[1610612744, "Stephen Curry", "30", 201939], [1610612744, "Kevon Looney", "5", 1626172]]},
                         {"name": "Coaches", "headers": [], "rowSet": []}]}
    t = rosters.parse_team_roster(js, "GSW")
    assert t.number.tolist() == ["30", "5"] and t.person_id.tolist() == [201939, 1626172]
    (tmp_path / "roster_GSW_2015.json").write_text(json.dumps(js))
    got, src = rosters.fetch_team_roster("GSW", 2015, tmp_path)
    assert src == "cache" and len(got) == 2
    assert rosters.season_of_date(__import__("datetime").date(2016, 6, 19)) == 2015 and rosters.season_label(1999) == "1999-00"


# --------------------------------------------------------------------------- which jersey is which team

def test_teams_by_numbers():
    r = roster_table({"CLE": [0, 1, 2, 5, 8, 23], "GSW": [11, 23, 30, 34, 35, 9]})
    two = lambda n, t: [(0, t, n, 0.95), (90, t, n, 0.95)]
    rows = two("8", 1) + two("0", 2) + two("5", 3) + two("30", 4) + two("11", 5) + two("23", 6)
    ev = track_evidence(reads_of(rows), FPS)
    team_of = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0, 6: 0}
    code_of, llr = identity.teams_by_numbers(ev, team_of, r)
    assert code_of == {0: "GSW", 1: "CLE"} and llr < -3
    # only a number both teams wear: can't tell
    code_of, llr = identity.teams_by_numbers(track_evidence(reads_of(two("23", 6)), FPS), team_of, r)
    assert code_of == {} and abs(llr) < 3
    assert identity.teams_by_numbers(ev, team_of, None) == ({}, None)


# --------------------------------------------------------------------------- relinking by number

def positions_of(segments):
    """Court positions table from (track, first frame, last frame, x0, y0, vx m/s)."""
    rows = []
    for tid, f0, f1, x0, y0, vx in segments:
        for f in range(f0, f1 + 1):
            rows.append((f, tid, x0 + vx * (f - f0) / FPS, y0))
    return pd.DataFrame(rows, columns=["frame", "track_id", "x_m", "y_m"])


def resolver(reads_rows, team_of, rosters_=None, code_of=None, **kw):
    ev = track_evidence(reads_of(reads_rows), FPS)
    return identity.Resolver(ev, team_of, rosters_, code_of or {}, fps=FPS, **kw)


def test_relink_refuses_two_numbers_and_numbers_join_any_gap():
    # track 1 ends at frame 60; track 2 starts right there (court relinking would join them) but
    # shows another number; track 3, same number as 1, comes back 10 s later on the other side
    pos = positions_of([(1, 0, 60, 5.0, 5.0, 1.0), (2, 63, 120, 7.1, 5.0, 1.0), (3, 360, 420, 20.0, 9.0, -1.0),
                        (4, 0, 420, 10.0, 2.0, 0.0)])
    team_of = {1: 0, 2: 0, 3: 0, 4: 1}
    assert relink(pos, team_of, FPS) == {2: 1}                       # by position alone: wrongly joined
    two = lambda f, t, n: [(f, t, n, 0.95), (f + 30, t, n, 0.95)]
    res = resolver(two(10, 1, "23") + two(80, 2, "7") + two(380, 3, "23"), team_of)
    remap = relink(pos, team_of, FPS, cannot_link=res.cannot_link)
    assert remap == {} and res.stats["relinks_refused"] == 1
    remap = res.link(pos, remap)
    assert remap == {3: 1} and res.stats["links_by_number"] == 1
    table = res.table(remap, [1, 2, 4]).set_index("player_id")
    # "7" twice is not decided without a roster (17, 27, 70...), but it is surely not 23
    assert table.jersey_number[1] == "23" and pd.isna(table.jersey_number[2]) and pd.isna(table.jersey_number[4])
    assert table.tracks[1] == 2 and table.number_views[1] == 4


def test_link_cuts_a_chain_with_two_numbers_and_keeps_two_on_screen_apart():
    pos = positions_of([(1, 0, 60, 5.0, 5.0, 1.0), (2, 63, 120, 7.1, 5.0, 1.0),
                        (5, 0, 120, 12.0, 8.0, 0.0), (6, 0, 120, 15.0, 8.0, 0.0)])
    team_of = {1: 0, 2: 0, 5: 0, 6: 0}
    two = lambda f, t, n: [(f, t, n, 0.95), (f + 30, t, n, 0.95)]
    # 5 and 6 are on screen together, both read as 30: one of them is wrong; they stay apart
    res = resolver(two(10, 1, "23") + two(80, 2, "7") + two(10, 5, "30") + two(40, 6, "30") + [(100, 6, "30", 0.9)], team_of)
    remap = res.link(pos, {2: 1})                    # as if court relinking had joined 1 and 2
    assert remap == {} and res.stats["chains_cut"] == 1 and res.stats["contested"] == 1
    t = res.table(remap, [1, 2, 5, 6]).set_index("player_id")
    assert t.contested.tolist() == [False, False, True, False]   # 6 has more reads: 5 is the unsure one


def test_lineups_narrow_the_prior():
    r = roster_table({"CLE": [0, 1, 2, 5, 8, 23, 30], "GSW": [11, 31, 34, 35, 9]})
    reads = [(0, 1, "3", 0.9), (60, 1, "3", 0.9)]  # a "3" twice on a CLE player: #23 or #30 with a digit hidden
    res = resolver(reads, {1: 1}, r, {1: "CLE"})
    n, p = res.decide(res.evidence[1], 1)
    assert n is None and 0.4 < p < 0.6               # either
    on = [("0", "1", "2", "5", "23")] * 100           # #30 is on the bench
    res = resolver(reads, {1: 1}, r, {1: "CLE"}, on_court={"away": on, "home": [None] * 100})
    post = jerseys.posterior(res.evidence[1].ll, res.log_prior(1, [0, 60]))
    assert post[jerseys.INDEX["23"]] > 0.65 > post[jerseys.INDEX["30"]] * 2


def test_same_player_llr():
    pri = np.full(jerseys.K, 1.0 / jerseys.K)
    post = lambda rows: jerseys.posterior(evidence_of(reads_of(rows), FPS).ll)
    seven = post([(0, 1, "7", 0.95)])
    clear = lambda n: post([(0, 1, n, 0.95), (60, 1, n, 0.95)])
    llr = identity.same_player_llr
    assert 1.5 < llr(seven, seven, pri) < 3.5                 # a lone "7" each: could be 17, 27, 70...
    assert llr(clear("23"), clear("23"), pri) > 7
    assert llr(clear("23"), clear("7"), pri) < -5
    assert llr(clear("23"), seven, pri) < -3                  # a "7" is no part of 23
    assert abs(llr(clear("23"), pri, pri)) < 1e-6             # no reads: no evidence either way
    assert llr(post([(0, 1, "3", 0.9)]), clear("23"), pri) > -1   # "3" can be half of 23


# --------------------------------------------------------------------------- ID swaps between teammates

def test_split_number_switches():
    rows = []
    for f in range(0, 200):         # two teammates crossing at frame 100: their boxes overlap most there
        x1 = 100 + 2 * f
        x2 = 500 - 2 * f
        rows += [(f, 1, "player", x1, 100, x1 + 60, 260, 0.9), (f, 2, "player", x2, 100, x2 + 60, 260, 0.9)]
    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    two = lambda f, t, n: [(f, t, n, 0.95), (f + 30, t, n, 0.95)]
    reads = reads_of(two(10, 1, "7") + two(150, 1, "12") + two(20, 2, "12") + two(140, 2, "12"))
    t2, r2, born = jerseys.split_number_switches(tracks, reads, FPS, {1: 0, 2: 0})
    assert born == {3: 1}
    assert t2[t2.track_id == 3].frame.min() == 100 and t2[t2.track_id == 1].frame.max() == 99
    assert set(r2[r2.track_id == 3].number) == {"12"} and set(r2[r2.track_id == 1].number) == {"7"}
    # "2" then "12": one digit hidden, not a swap; and a lone odd read is not enough
    reads = reads_of(two(10, 1, "2") + two(150, 1, "12"))
    assert jerseys.split_number_switches(tracks, reads, FPS, {1: 0, 2: 0})[2] == {}
    reads = reads_of(two(10, 1, "12") + [(150, 1, "7", 0.7)])
    assert jerseys.split_number_switches(tracks, reads, FPS, {1: 0, 2: 0})[2] == {}


# --------------------------------------------------------------------------- names

def test_names_from_numbers_first_then_the_play_by_play():
    r = roster_table({"CLE": [23, 0], "GSW": [30, 11]})
    numbers = pd.DataFrame([{"player_id": 1, "team": 1, "jersey_number": "23", "number_confidence": 0.99, "contested": False},
                            {"player_id": 2, "team": 0, "jersey_number": "30", "number_confidence": 0.95, "contested": True},
                            {"player_id": 3, "team": 0, "jersey_number": None, "number_confidence": None, "contested": False}])
    numbers = numbers.reindex(columns=identity.NUMBER_COLUMNS)
    named = identity.name_players(numbers, r, {0: "GSW", 1: "CLE"})
    assert named.player_name.tolist()[:2] == ["CLE player 23", None]      # a contested number names nobody
    pbp_names = pd.DataFrame({"player_id": [1, 3], "team": [1, 0], "player_name": ["L. James", "S. Curry"],
                              "person_id": [0, 1000], "name_votes": [2, 3], "votes_total": [2, 3], "candidates": ["", ""]})
    m = identity.merge_names(named, pbp_names).set_index("player_id")
    assert m.player_name[1] == "CLE player 23" and pd.isna(m.player_name[2]) and m.player_name[3] == "S. Curry"
    assert m.name_source[3] == "play-by-play" and m.name_source[1].startswith("jersey number")
    assert bool(m.names_agree[1]) and m.jersey_number[2] == "30"
    assert identity.code_of_from_sides({"0": {"side": "home"}, "1": {"side": "away"}}, r) == {0: "GSW", 1: "CLE"}


# --------------------------------------------------------------------------- the OCR

def test_reader_reads_rendered_numbers():
    pytest.importorskip("rapidocr")
    from players import MATCHUPS, SKIN, draw_player, finish, floor
    reader = jerseys.make_reader()
    rng = np.random.default_rng(3)
    got = []
    for h, num, (jersey, trim) in [(180, 23, MATCHUPS["white_vs_purple"][0]), (240, 8, MATCHUPS["white_vs_purple"][1]),
                                   (200, 41, MATCHUPS["white_vs_purple"][0])]:
        img = floor(720, 1280, rng)
        box = draw_player(img, 640, 620, h, jersey, trim, SKIN[3], rng, number=num)
        got.append(reader.read(finish(img, rng), box)[:1])
    assert [g[0][0] if g else None for g in got] == ["23", "8", "41"]
    # an unnumbered referee shirt reads as nothing
    img = floor(720, 1280, rng)
    box = draw_player(img, 640, 620, 220, None, None, SKIN[1], rng, referee=True)
    assert reader.read(finish(img, rng), box) == []


# --------------------------------------------------------------------------- inside the pipeline

def lost_player(broadcast_cam):
    """The synthetic play of test_pipeline with player 3 missing for 1.3 s (frames 30-69), a
    reader that reads every number right, and the teams from the truth (perfect jersey colours)."""
    from types import SimpleNamespace
    from test_pipeline import FPS as PFPS, N, scene, truth
    from courtvision import track

    P, *_, size = broadcast_cam
    full, kps = scene(P)
    foot = lambda r: np.array([(r.x1 + r.x2) / 2, r.y2])
    who_px = lambda f: np.array([[*(P @ np.r_[truth(i, f), 0.0, 1.0])[:2] / (P @ np.r_[truth(i, f), 0.0, 1.0])[2]] for i in range(10)])
    who = lambda r: int(np.argmin(np.hypot(*(who_px(int(r.frame)) - foot(r)).T)))
    gt_id = [who(r) if r.role == "player" else -1 for r in full.itertuples()]
    gone = [(r.role == "player") and 30 <= r.frame <= 69 and g == 3 for r, g in zip(full.itertuples(), gt_id)]
    dets = full[~np.array(gone)].reset_index(drop=True)
    motion = [None] + [np.eye(3)] * (N - 1)
    number = {i: str(7 + i) for i in range(10)}

    def perfect_reader(tracks, plan):
        rows = []
        p = tracks.set_index(["frame", "track_id"])
        for tid, frames in plan.items():
            for f in frames[::4]:     # 0.8 s apart: separate views
                r = p.loc[(f, tid)]
                rows.append((f, tid, number[who(r.to_frame().T.assign(frame=f).iloc[0])], 0.95, r.x1, r.y1, r.x2, r.y2))
        reads = pd.DataFrame(rows, columns=jerseys.READ_COLUMNS)
        return reads, {"crops": len(rows), "crops_with_a_number": len(rows)}

    cfg = Config.load(None, output={"cache_dir": None, "write_video": False}, tracking={"track_buffer": 10},
                      identity={"min_height_px": 40})
    tracks = track.track_people(dets, N, PFPS, motion, [], cfg.tracking.track_buffer)
    first = tracks[tracks.role == "player"].groupby("track_id").first()
    team_of = {int(t): int(who(r.to_frame().T.assign(frame=int(r.frame)).iloc[0]) >= 5) for t, r in first.iterrows()}
    gt = {}
    for r, g in zip(full.itertuples(), gt_id):
        if g >= 0:
            gt.setdefault(int(r.frame) + 1, {})[g] = [r.x1, r.y1, r.x2, r.y2]
    return SimpleNamespace(dets=dets, kps=kps, motion=motion, size=size, fps=PFPS, n=N, cfg=cfg, team_of=team_of,
                           reader=perfect_reader, number=number, gt=gt)


def test_numbers_join_a_player_lost_for_longer_than_relinking_reaches(tmp_path, broadcast_cam):
    """Player 3 is missing for 1.3 s, longer than court relinking joins: without numbers the
    player comes back with a new id; with the numbers read off the jerseys the id is kept, and
    the roster names everyone."""
    from courtvision.pipeline import analyze, write
    from courtvision.video import save_video

    c = lost_player(broadcast_cam)
    dets, kps, motion, size, PFPS, N, cfg, team_of, perfect_reader, number = \
        c.dets, c.kps, c.motion, c.size, c.fps, c.n, c.cfg, c.team_of, c.reader, c.number
    without = analyze(dets, kps, motion, [], PFPS, size, cfg, team_of=team_of)
    assert without.positions.player_id.nunique() == 11            # player 3 came back as someone new
    r = roster_table({"CLE": [7, 8, 9, 10, 11, 4], "GSW": [12, 13, 14, 15, 16, 30]}, sides=("home", "away"))
    with_ = analyze(dets, kps, motion, [], PFPS, size, cfg, team_of=team_of, jersey_reader=perfect_reader, rosters=r)
    assert with_.positions.player_id.nunique() == 10
    num = with_.identity.numbers.set_index("player_id")
    assert sorted(num.jersey_number.dropna()) == sorted(number.values()) and not num.contested.any()
    s = with_.diagnostics["identity"]
    assert s["links_by_number"] == 1 and s["jersey_teams"] == {"0": "CLE", "1": "GSW"} and s["which_team_by"] == "jersey numbers"
    assert s["players_named"] == 10
    t = with_.tracking
    assert set(t[t.object == "player"].jersey_number) == set(number.values())
    assert t[t.object == "player"].player_name.str.startswith("CLE player").sum() > 0
    from courtvision.diagnostics import report
    assert "numbers  " in report(with_.diagnostics) and "1 tracks joined by number" in report(with_.diagnostics)

    video = tmp_path / "play.mp4"
    save_video((np.zeros((size[1], size[0], 3), np.uint8) for _ in range(N)), video, PFPS)
    write(with_, video, tmp_path / "out", cfg)
    out = tmp_path / "out"
    assert len(pd.read_csv(out / "player_numbers.csv")) == 10 and len(pd.read_csv(out / "jersey_reads.csv"))
    assert (out / "numbers.jpg").exists() and (out / "player_names.csv").exists()   # no game state: names written here
    # identity off: the run is as before
    off = Config.load(None, output={"cache_dir": None, "write_video": False}, tracking={"track_buffer": 10},
                      identity={"enabled": False})
    again = analyze(dets, kps, motion, [], PFPS, size, off, team_of=team_of, jersey_reader=perfect_reader, rosters=r)
    assert again.positions.player_id.nunique() == 11 and again.identity is None and "identity" not in again.diagnostics


def test_compare_identity_on_a_labelled_clip(tmp_path, broadcast_cam, monkeypatch):
    """The before/after comparison (training.clip_eval.compare_identity) on the lost-player play,
    with the model passes stood in for: the numbers remove the one ID change."""
    from courtvision import pipeline
    from courtvision.training import clip_eval
    from courtvision.video import save_video

    c = lost_player(broadcast_cam)

    def fake_run(video, cfg, out_dir=None, write_outputs=True):
        r = pipeline.analyze(c.dets, c.kps, c.motion, [], c.fps, c.size, cfg, team_of=c.team_of, jersey_reader=c.reader)
        if write_outputs:
            pipeline.write(r, video, out_dir, cfg)
        return r

    monkeypatch.setattr(pipeline, "run", fake_run)
    video = tmp_path / "clip.mp4"
    save_video((np.zeros((c.size[1], c.size[0], 3), np.uint8) for _ in range(c.n)), video, c.fps)
    clip_eval.write_mot(c.gt, tmp_path / "gt_mot.txt")
    assert clip_eval.read_mot(tmp_path / "gt_mot.txt").keys() == c.gt.keys()
    got = clip_eval.compare_identity(video, tmp_path / "gt_mot.txt", c.cfg, tmp_path / "cmp")
    t = got["table"]
    assert t.loc["without numbers", "id_changes"] == 1 and t.loc["with numbers", "id_changes"] == 0
    assert t.loc["without numbers", "track_ids"] == 11 and t.loc["with numbers", "track_ids"] == 10
    assert t.loc["with numbers", "idf1"] > t.loc["without numbers", "idf1"]
    for f in ["compare.json", "id_timeline_compare.png", "with_numbers/players_image.csv", "with_numbers/player_numbers.csv",
              "without_numbers/tracking.parquet"]:
        assert (tmp_path / "cmp" / f).exists(), f
    both = clip_eval.compare_table({"clip": got})
    assert both["clip"].tolist() == ["clip", "clip", "overall", "overall"]
    assert both.run.tolist() == ["without numbers", "with numbers"] * 2
    assert both.set_index(["clip", "run"]).loc[("overall", "with numbers"), "id_changes"] == 0
