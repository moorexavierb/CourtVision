"""The official play-by-play joined onto the tracking (pbp.py's parser, lineups.py, pbp_join.py), on
a scripted stretch of a game (tests/pbp_game.py) in both NBA.com formats."""
import json

import numpy as np
import pandas as pd
import pytest

import pbp_game as G
from courtvision import lineups, pbp, pbp_join
from courtvision.config import Config


def joined(fmt="v3", with_roster=True, events=None, possession=None):
    df = pbp.normalize(G.pbp_json(fmt), G.roster() if with_roster else None)
    st, aligned, timeouts, summary = pbp.merge(G.state(), df, "0041500407", G.HZ, G.FPS)
    assert "warning" not in summary and summary["score_agreement"] == 1.0
    ev = G.detected_events() if events is None else events
    ev = pd.concat([ev, timeouts], ignore_index=True).sort_values("frame", kind="stable").reset_index(drop=True)
    game_starters = G.STARTERS if with_roster else None
    j = pbp_join.join(aligned, st, ev, G.HZ, G.FPS, G.possession_per_sample() if possession is None else possession,
                      None, None, game_starters)
    return df, st, j


def row(j, action, who=None, n=0):
    p = j.pbp[(j.pbp.action == action) & ((j.pbp.player == who) if who else True)]
    return p.iloc[n]


@pytest.mark.parametrize("fmt", ["v3", "live"])
def test_parser_finds_everyone_involved(fmt):
    df = pbp.normalize(G.pbp_json(fmt))
    assert df.attrs["teams"] == {"away": "CLE", "home": "GSW"} and df.attrs["game_id"] == "0041500407"
    three = df[(df.action == "shot") & (df.player == "S. Curry")].iloc[0]
    assert three.made and three.points == 3 and three.shot_value == 3 and three.shot_distance_ft == 25
    assert three.assist == "D. Green" and three.assist_id == 203110          # v3: from "(Green 1 AST)"
    miss = df[(df.action == "shot") & (df.player == "L. James")].iloc[0]
    assert not miss.made and miss.block_id == 203110                         # v3: from the BLOCK row
    to = df[df.action == "turnover"].iloc[0]
    assert to.person_id == 202691 and to.steal_id == 202681 and to.steal == "K. Irving"
    assert set(df.action) >= {"steal", "block", "jump_ball", "foul", "free_throw", "substitution", "timeout"}
    fts = df[df.action == "free_throw"]
    assert fts.ft_n.tolist()[:2] == [1, 2] and fts.ft_of.tolist()[:2] == [2, 2] and pd.isna(fts.ft_n.iloc[2])
    # GSW's sub: Iguodala for Klay Thompson. There is a Thompson on each team: the team decides.
    subs = df[(df.action == "substitution") & (df.team == "GSW")]
    assert set(subs.sub_in_id.dropna()) == {2738} and set(subs.sub_out_id.dropna()) == {202691}
    reb = df[(df.action == "rebound") & (df.player == "T. Thompson")].iloc[0]
    assert reb.person_id == 202684 and reb.team == "CLE"


def test_names_without_an_id_and_with_the_box_score():
    df = pbp.normalize(G.pbp_json("v3"))                     # Shumpert never acts: only named in "SUB: Shumpert FOR Smith"
    sub = df[(df.action == "substitution") & (df.team == "CLE")].iloc[0]
    assert sub.sub_out_id == 2747 and sub.sub_in_id < 0 and sub.sub_in == "Shumpert"
    df = pbp.normalize(G.pbp_json("v3"), G.roster())         # with the box score he has his id and name
    sub = df[(df.action == "substitution") & (df.team == "CLE")].iloc[0]
    assert sub.sub_in_id == 202697 and sub.sub_in == "I. Shumpert"
    players = pbp.players_in(df, G.roster())
    assert pbp.resolve_name("Thompson", "GSW", players) == 202691 and pbp.resolve_name("Thompson", None, players) is None
    assert pbp.resolve_name("T. Thompson", "CLE", players) == 202684
    assert pbp.resolve_name("Klay Thompson", "GSW", players) == 202691
    assert pbp.name_key("D'Angelo Russell Jr.") == "dangelo russell"


def test_box_score_formats(tmp_path, monkeypatch):
    box = pbp.parse_boxscore(G.boxscore_v3_json())
    assert len(box) == 14 and box.starter.sum() == 10 and (box.seconds == 600).all()
    assert set(box[box.starter & (box.team == "GSW")].person_id) == set(G.STARTERS["GSW"])
    v2 = {"resultSets": [{"name": "PlayerStats", "headers": ["PLAYER_ID", "PLAYER_NAME", "TEAM_ABBREVIATION",
                                                             "START_POSITION", "MIN"],
                          "rowSet": [[2544, "LeBron James", "CLE", "F", "12:30"], [2210, "Richard Jefferson", "CLE", "", None]]}]}
    b2 = pbp.parse_boxscore(v2)
    assert b2.starter.tolist() == [True, False] and b2.seconds.iloc[0] == 750 and b2.family_name.iloc[0] == "James"
    live = {"game": {"homeTeam": {"teamTricode": "GSW", "players": [
        {"personId": 201939, "firstName": "Stephen", "familyName": "Curry", "nameI": "S. Curry", "jerseyNum": "30",
         "starter": "1", "statistics": {"minutes": "PT36M12.00S"}}]}, "awayTeam": {"teamTricode": "CLE", "players": []}}}
    b3 = pbp.parse_boxscore(live)
    assert b3.jersey.iloc[0] == "30" and b3.starter.iloc[0] and b3.seconds.iloc[0] == 2172

    # fetch: live data first for a whole game, cached; a range goes to NBA Stats
    asked = []

    def get(url, timeout):
        asked.append(url)
        if "liveData" in url:
            raise ConnectionError("blocked")
        return G.boxscore_v3_json()
    monkeypatch.setattr(pbp, "_get", get)
    got, src = pbp.fetch_boxscore("0041500407", tmp_path)
    assert len(got) == 14 and src == "NBA Stats boxscoretraditionalv3" and len(asked) == 2
    again, _ = pbp.fetch_boxscore("0041500407", tmp_path)
    assert len(again) == 14 and len(asked) == 2                               # from the cache
    pbp.fetch_boxscore("0041500407", tmp_path, start=7200, end=7210)
    assert "RangeType=2" in asked[-1] and "StartRange=7200" in asked[-1] and "liveData" not in asked[-1]


def test_starters_from_the_play_by_play_the_box_score_or_a_guess(monkeypatch):
    df = pbp.normalize(G.pbp_json("v3"))
    team_of = lineups.team_of_players(df)
    found = lineups.infer_starters(df[df.period == 1], team_of)
    # Jefferson's technical from the bench does not make him a starter; Barnes never shows up
    assert set(found["CLE"]) == set(G.STARTERS["CLE"]) and 2210 not in found["CLE"]
    assert set(found["GSW"]) == set(G.STARTERS["GSW"]) - {203084}
    starts, src = lineups.starters(df)
    assert src[1] == {"CLE": "play-by-play", "GSW": "incomplete (4 found)"}
    starts, src = lineups.starters(df, game_starters=G.STARTERS)
    assert src[1]["GSW"] == "box score starters" and set(starts[1]["GSW"]) == set(G.STARTERS["GSW"])
    starts, src = lineups.starters(df, overrides={1: {"GSW": G.STARTERS["GSW"]}})
    assert src[1]["GSW"] == "box score"

    # period 2, where Barnes again never shows up: from the box score over its first seconds
    js = G.pbp_json("v3")
    p2 = [dict(a, period=2, actionNumber=a["actionNumber"] + 100, orderNumber=a["orderNumber"] + 100)
          for a in js["game"]["actions"]]
    p2[0]["description"] = "Start of 2nd Period"
    two = pbp.normalize({"game": {"gameId": "0041500407", "actions": js["game"]["actions"] + p2}})
    starts, src = lineups.starters(two, game_starters=G.STARTERS)
    # without the box score: the five on the court at the end of period 1 who were not subbed: a guess
    assert src[2]["GSW"] == "previous period (guess)" and 203084 in starts[2]["GSW"]
    asked = []

    def box(game_id, cache_dir, timeout, start, end):
        asked.append((start, end))
        r = G.roster()
        return r[r.person_id.isin(G.STARTERS["CLE"] + G.STARTERS["GSW"])], "NBA Stats boxscoretraditionalv3"
    monkeypatch.setattr(pbp, "fetch_boxscore", box)
    got, how = pbp.starters_from_box(two, 2)
    assert set(got["GSW"]) == set(G.STARTERS["GSW"]) and asked == [(7200, 7290)]   # until the first later action (11:51)


def test_lineups_follow_substitutions():
    df = pbp.normalize(G.pbp_json("live"), G.roster())
    starts, src = lineups.starters(df, game_starters=G.STARTERS)
    on, stints = lineups.track(df, starts, src)
    assert on.lineup_ok.all()
    # the live feed has a sub as an out row and an in row: both show the lineup after the change
    sub = df.index[(df.action == "substitution") & (df.team == "GSW")]
    assert all("A. Iguodala" in on.home_on_court[i] and "K. Thompson" not in on.home_on_court[i] for i in sub)
    assert "K. Thompson" in on.home_on_court[sub[0] - 1]
    assert len(stints) == 4 and (stints.n_players == 5).all()
    gsw = stints[stints.team == "GSW"]
    assert gsw.start_clock_s.tolist() == [720.0, 691.0] and gsw.starters_source.iloc[0] == "box score starters"
    assert gsw.game_seconds.iloc[0] == 29.0


def test_official_possession():
    df = pbp.normalize(G.pbp_json("v3"))
    poss = pbp_join.official_possession(df)
    at = lambda i: poss.iloc[i]
    a = df.action.tolist()
    assert at(0) == "GSW" and at(1) == "GSW"                     # the tip went to GSW: their first shot shows it
    assert at(a.index("shot")) == "CLE"                          # Curry's three: CLE's ball
    assert at(a.index("rebound")) == "GSW" and at(a.index("turnover")) == "CLE"
    ft = df.index[df.action == "free_throw"]
    assert at(ft[0]) == "CLE" and at(ft[1]) == "CLE"             # missed last free throw: until the rebound
    assert at(ft[2]) == "GSW"                                    # a technical free throw doesn't hand the ball over
    off = pbp_join.offensive_rebounds(df)
    reb = df.index[df.action == "rebound"]
    assert off[reb].tolist() == [False, True, False]


@pytest.mark.parametrize("fmt", ["v3", "live"])
def test_each_action_at_its_moment_and_matched(fmt):
    df, st, j = joined(fmt)
    p = j.pbp
    in_video = p[p["sample"].notna()]
    assert len(in_video) == len(p) and not (p.placed_by == "out of order").any()
    assert (np.diff(in_video["sample"].astype(int)) >= 0).all()                # in order through the video
    # matched shots move to the tracked frame
    curry = row(j, "shot", "S. Curry")
    assert curry.placed_by == "tracked event" and curry["sample"] == 105 and curry.tracked_player_id == 11
    assert curry.tracked_dt_s == pytest.approx(0.3, abs=0.11)                 # tracked 10.5 s, score bug says 10.2 s
    # the foul stops the clock; the sub is between the two free throws; the rebound restarts the clock
    assert row(j, "foul", "D. Green").placed_by == "clock stop" and row(j, "foul", "D. Green")["sample"] == 310
    ft1, ft2 = row(j, "free_throw", "L. James", 0), row(j, "free_throw", "L. James", 1)
    sub = p[(p.action == "substitution") & (p.team == "GSW")]
    assert (ft1["sample"] < sub["sample"]).all() and (sub["sample"] < ft2["sample"]).all()
    assert set(sub.placed_by) == {"stoppage order"}
    assert row(j, "rebound", "K. Love").tracked_player_id == 23
    # a steal goes with its turnover; a block with its shot
    assert row(j, "steal")["sample"] == row(j, "turnover")["sample"]
    assert row(j, "block")["sample"] == row(j, "shot", "L. James")["sample"]
    # the turnover's tracked possession change comes a second late: the clock's second is kept
    to = row(j, "turnover")
    assert to.placed_by == "game clock" and 261 <= to["sample"] <= 270 and to.tracked_dt_s > 0.5
    # lineups and possession on every action
    assert "A. Iguodala" in row(j, "free_throw", "L. James", 1).home_on_court and p.lineup_ok.all()
    assert row(j, "shot", "J. Smith").possession_after == "GSW"
    assert list(p.columns[:5]) == ["period", "game_clock", "time_s", "sample", "frame"]
    assert curry.game_clock == "11:51" and curry.jersey_team == 0


def test_detected_events_get_the_official_action_and_names():
    df, st, j = joined()
    ev = j.events
    shot = lambda t: ev[(ev.event == "shot") & (ev.time_s == t)].iloc[0]
    assert shot(10.5).pbp_player == "S. Curry" and shot(10.5).pbp_points == 3 and shot(10.5).team_agrees
    ft = shot(36.2)
    assert ft.pbp_action == "free_throw" and ft.pbp_points == 1 and ft.points == 2     # the tracker said 2; officially 1
    assert pd.isna(shot(100.0).pbp_action)                         # the replay matches nothing
    stl = ev[ev.cause == "steal_or_turnover"].iloc[0]
    assert stl.pbp_action == "turnover" and stl.pbp_player == "K. Irving" and stl.player_name == "K. Irving"
    to = ev[ev.event == "timeout"].iloc[0]
    assert to.pbp_action == "timeout" and to.frame == 2700
    names = j.names.set_index("player_id")
    want = {11: "S. Curry", 15: "A. Bogut", 16: "A. Iguodala", 21: "L. James", 22: "K. Irving", 23: "K. Love",
            24: "T. Thompson", 25: "J. Smith"}
    assert names.player_name.to_dict() == want
    assert names.name_votes[11] == 3 and names.votes_total[11] == 3
    assert j.jersey_sides == {"0": {"side": "home", "votes": 3, "of": 3, "team": "GSW"},
                              "1": {"side": "away", "votes": 3, "of": 3, "team": "CLE"}}


def test_wrong_team_votes_do_not_name_and_disagreeing_ids_are_left_unnamed():
    ev = G.detected_events()
    ev.loc[ev.time_s == 118.4, "player_id"] = 21     # Curry's last basket credited to James's id by the tracker
    ev.loc[ev.time_s == 118.4, "team"] = 1           # ... on the other team: the team disagrees, no vote
    _, _, j = joined(events=ev)
    names = j.names.set_index("player_id")
    assert names.player_name[21] == "L. James" and names.votes_total[21] == 3
    ev = G.detected_events()
    for t in (50.7, 48.3, 84.3):                    # Love's layup and rebound and Smith's three on James's id
        ev.loc[ev.time_s == t, "player_id"] = 21     # (same team): James 3 of 6 votes, under 60%: no name
    _, _, j = joined(events=ev)
    names = j.names.set_index("player_id")
    assert names.votes_total[21] == 6 and pd.isna(names.player_name[21]) and "K. Love (2)" in names.candidates[21]


def test_per_sample_columns_and_checks():
    df, st, j = joined()
    ps = j.per_sample.set_index("sample")
    assert ps.pbp_possession[25] == "GSW" and ps.pbp_possession[150] == "CLE" and ps.pbp_possession[250] == "GSW"
    assert ps.pbp_possession[300] == "CLE" and ps.pbp_possession[1200] == "CLE"
    assert "K. Thompson" in ps.home_on_court[300] and "A. Iguodala" in ps.home_on_court[450]
    assert "I. Shumpert" in ps.away_on_court[1100] and "J. Smith" in ps.away_on_court[900]
    assert ps.pbp_event[105].startswith("GSW: Curry 25' 3PT")
    s = j.summary
    assert (s["official_baskets_in_video"], s["official_baskets_found"]) == (4, 4)
    assert (s["tracked_makes"], s["tracked_makes_official"]) == (6, 6)       # the replay is not counted
    assert s["shot_result_agreement"] == 1.0 and s["points_agreement"] == 1.0 and s["free_throws_matched"] == 3
    assert s["shot_distance_error_m"] < 0.3 and s["team_agreement"] == 1.0
    assert s["possession_agreement"] > 0.9 and s["lineups"]["actions_with_both_fives"] == 1.0
    assert s["named_players"] == 8 and "official" in pbp_join.summary_line(s)
    wide = pd.DataFrame({"sample": range(len(ps)), "time_s": 0.0, "frame": 0, "possession_team": 0, "event": None,
                         "period": 1, "away_score": 0, "home_score": 0, "a1_id": 1})
    w = pbp_join.attach_wide(wide, j.per_sample)
    k = list(w.columns).index("home_score")
    assert list(w.columns[k + 1:k + 5]) == pbp_join.PER_SAMPLE_COLUMNS and w.columns[-1] == "a1_id"
    table = pd.DataFrame({"sample": [0, 0], "object": ["player", "ball"], "id": [11, -1]})
    named = pbp_join.attach_names(table, j.names).player_name
    assert named.iloc[0] == "S. Curry" and pd.isna(named.iloc[1])


def test_a_tracker_without_events_still_gets_lineups_and_possession():
    _, _, j = joined(events=G.detected_events().iloc[:0], possession=np.full(1251, -1))
    assert j.pbp["sample"].notna().all() and j.pbp.tracked_event.isna().sum() == len(j.pbp) - 1   # the timeout
    assert j.summary["official_baskets_found"] == 0 and j.summary["possession_agreement"] is None
    assert j.jersey_sides == {} and j.names.empty and j.pbp.lineup_ok.all()
    placed = j.pbp.set_index("description").placed_by
    assert placed["Curry 25' 3PT Jump Shot (3 PTS) (Green 1 AST)"] == "score bug"


def test_pipeline_wiring(monkeypatch, tmp_path):
    """load_pbp fetches the box score and the play-by-play (NBA.com, monkeypatched here) and asks the
    box score for period starters the play-by-play does not show; join_pbp keeps it all on the game."""
    from courtvision import gamestate, pipeline
    asked = []

    def get(url, timeout):
        asked.append(url)
        if "liveData" in url:
            raise ConnectionError("blocked")
        if "boxscore" in url:
            if "RangeType=2" in url:
                raise AssertionError("period 1 starters come from the whole game's box score")
            return G.boxscore_v3_json()
        return G.pbp_json("v3")
    monkeypatch.setattr(pbp, "_get", get)
    monkeypatch.setattr(pbp, "_DOWN", set())
    cfg = Config.load(None, output={"cache_dir": str(tmp_path)}, game_state={"game_id": "0041500407"})
    from pathlib import Path
    info = pipeline.load_pbp(Path("game.mp4"), cfg, None)
    game_id, df, source, extra = info
    assert game_id == "0041500407" and source == "NBA Stats playbyplayv3" and extra["boxscore"].startswith("NBA Stats")
    assert extra["game_starters"]["GSW"] == G.STARTERS["GSW"] and extra["starters_override"] == {}
    assert (df.sub_in == "I. Shumpert").any()                       # names from the box score
    state, _ = G.state(), None
    n = len(state)
    game = pipeline.build_game_state(None, info, n, G.FPS, cfg)
    assert game.pbp is not None and game.summary["pbp"]["source"] == "NBA Stats playbyplayv3"
    # build_game_state decodes the (absent) bug reads; use the scripted state instead
    st, aligned, timeouts, ps = pbp.merge(state, df, game_id, G.HZ, G.FPS)
    game = gamestate.GameState(st, ps["teams"], aligned, {"pbp": {**ps, "source": source}}, None, timeouts)
    j = pipeline.join_pbp(game, pd.concat([G.detected_events(), timeouts], ignore_index=True), G.possession_per_sample(),
                          info, G.FPS, cfg)
    assert j is not None and game.lineups is not None and len(game.names) == 8
    assert game.summary["pbp_join"]["lineups"]["starters"]["1"]["GSW"] == "box score starters"
    assert game.summary["jersey_teams"]["0"]["side"] == "home"
    out = tmp_path / "out"
    out.mkdir()
    pipeline.write_game(game, Path("missing.mp4"), out)
    assert {"pbp_aligned.csv", "lineups.csv", "player_names.csv", "game.json"} <= {p.name for p in out.iterdir()}
    assert json.loads((out / "game.json").read_text())["pbp_join"]["official_baskets_found"] == 4
    cfg.game_state.join = False
    assert pipeline.join_pbp(game, G.detected_events(), None, info, G.FPS, cfg) is None


def test_render_helpers():
    from courtvision.render import official_lines, player_names
    _, _, j = joined()

    class Game:
        pbp, names = j.pbp, j.names
    lines = official_lines(Game, G.FPS, G.HZ)
    first = next(t for f0, f1, t in lines if "Curry 25'" in t)
    assert first.startswith("Q1 11:51 GSW") and all(f1 > f0 for f0, f1, _ in lines)
    assert player_names(Game)[11] == "Curry" and player_names(None) == {}
