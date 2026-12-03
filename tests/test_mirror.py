"""NBA.com answers from Colab: stats.nba.com headers and retries, and the GitHub copies (mirror.py)
used when NBA.com does not answer. Served from small hand-built files in the copies' formats."""
import datetime as dt
import io
import json
import tarfile
import urllib.error

import pandas as pd
import pytest

from courtvision import mirror, pbp, rosters
from courtvision.mirror import _download as real_download

GID, ESPN_GID = "0041500213", "400875892"
TOR, MIA = 1610612761, 1610612748
V3 = ["actionNumber", "clock", "period", "teamId", "teamTricode", "personId", "playerName", "playerNameI",
      "xLegacy", "yLegacy", "shotDistance", "shotResult", "isFieldGoal", "scoreHome", "scoreAway", "pointsTotal",
      "location", "description", "actionType", "subType", "videoAvailable", "actionId", "gameId"]


def _pbp_archive() -> bytes:
    """nbastatsv3_po_2015: this game and another, rows as the copy has them (a team's own actions
    with teamId 0, no tricode and the team id as personId; no shotValue)."""
    nan = float("nan")
    rows = [
        [0, "PT12M00.00S", 1, 0, nan, 0, nan, nan, 0, 0, 0, nan, 0, 0, 0, 0, nan, "Start of 1st Period", "period", "start"],
        [2, "PT11M46.00S", 1, MIA, "MIA", 202355, "Whiteside", "H. Whiteside", 0, 1, 0, "Made", 1, 2, 0, 2, "h",
         "Whiteside Alley Oop Dunk (2 PTS) (Wade 1 AST)", "Made Shot", "Alley Oop Dunk Shot"],
        [3, "PT11M21.00S", 1, TOR, "TOR", 200768, "Lowry", "K. Lowry", 186, 169, 25, "Made", 1, 2, 3, 5, "v",
         "Lowry 25' 3PT Jump Shot (3 PTS)", "Made Shot", "Jump Shot"],
        [4, "PT11M20.00S", 1, 0, nan, TOR, nan, nan, 0, 0, 0, nan, 0, nan, nan, 0, "v", "Raptors Rebound",
         "Rebound", nan],
        [5, "PT11M00.00S", 1, 0, nan, MIA, nan, nan, 0, 0, 0, nan, 0, nan, nan, 0, "h",
         "HEAT Timeout: Regular (Full 1 Short 0)", "Timeout", nan],
        [6, "PT00M00.00S", 1, 0, nan, 0, nan, nan, 0, 0, 0, nan, 0, 2, 3, 5, nan, "End of 1st Period", "period", "end"],
    ]
    df = pd.DataFrame([r + [1, i + 1, int(GID)] for i, r in enumerate(rows)], columns=V3)
    other = df.assign(gameId=41500101)
    csv = pd.concat([other, df]).to_csv(index=False).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as tar:
        info = tarfile.TarInfo("nbastatsv3_po_2015.csv")
        info.size = len(csv)
        tar.addfile(info, io.BytesIO(csv))
    return buf.getvalue()


def _parquet(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def _files() -> dict:
    sched = pd.DataFrame({"season": [2016, 2016], "season_type": ["Playoffs"] * 2,
                          "game_date": pd.to_datetime(["2016-05-07", "2016-05-07"]).date,
                          "home_espn_team_id": [14, 22], "away_espn_team_id": [28, 9],
                          "espn_game_id": [ESPN_GID, "400875808"], "nba_game_id": [GID, "0041500223"],
                          "nba_home_team_id": [str(MIA), "1610612757"], "nba_away_team_id": [str(TOR), "1610612744"]})
    ros = pd.DataFrame({"season": 2016, "game_id": ESPN_GID, "team_id": [28, 28, 28, 14, 14],
                        "athlete_id": [3012, 3978, 3462, 1987, 4262],
                        "athlete_display_name": ["Kyle Lowry", "DeMar DeRozan", "Jason Thompson", "Dwyane Wade",
                                                 "Hassan Whiteside"],
                        "athlete_short_name": ["K. Lowry", "D. DeRozan", "J. Thompson", "D. Wade", "H. Whiteside"],
                        "athlete_first_name": [None] * 5, "athlete_last_name": [None] * 5,
                        "athlete_jersey": ["7", "10", "1", "3", "21"],
                        "starter": [True, True, False, True, True], "did_not_play": [False, False, True, False, False]})
    players = pd.DataFrame({"season": 2016, "espn_team_id": [28, 28, 28, 14, 14],
                            "espn_athlete_id": ["3012", "3978", "3462", "1987", "4262"],
                            "espn_full_name": ["Kyle Lowry", "DeMar DeRozan", "Jason Thompson", "Dwyane Wade",
                                               "Hassan Whiteside"],
                            "espn_jersey": ["7", "10", "1", "3", "21"],
                            "nba_player_id": ["200768", "201942", "201574", "2548", "202355"],
                            "nba_player_name": ["Kyle Lowry", "DeMar DeRozan", "Jason Thompson", "Dwyane Wade",
                                                "Hassan Whiteside"]})
    return {"nbastatsv3_po_2015.tar.xz": _pbp_archive(),
            "nba_schedule_crosswalk_2016.parquet": _parquet(sched),
            "game_rosters_2016.parquet": _parquet(ros),
            "nba_player_crosswalk_2016.parquet": _parquet(players)}


@pytest.fixture
def copies(monkeypatch):
    """NBA.com refuses or stalls (live data 403, stats.nba.com times out); GitHub serves the files.
    Returns the list of URLs asked for."""
    files, asked = _files(), []

    def fetch(url, timeout, headers=None):
        asked.append(url)
        if "cdn.nba.com" in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if "nba.com" in url:
            raise urllib.error.URLError(TimeoutError("timed out"))
        name = url.rsplit("/", 1)[-1]
        if "raw.githubusercontent.com" in url and name in files:
            return files[name]
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
    monkeypatch.setattr(mirror, "_download", real_download)
    monkeypatch.setattr(pbp, "_fetch", fetch)
    return asked


def test_play_by_play_from_the_copy_when_nba_com_does_not_answer(tmp_path, copies):
    df, src = pbp.fetch(GID, tmp_path)
    assert src == mirror.PBP_SOURCE and len(df) == 6
    assert df.attrs["teams"] == {"home": "MIA", "away": "TOR"} and df.attrs["game_id"] == GID
    lowry = df[df.player == "K. Lowry"].iloc[0]
    assert lowry.made and lowry.points == 3 and lowry.shot_value == 3          # no shotValue: from "3PT"
    assert df[df.description == "Raptors Rebound"].team.iloc[0] == "TOR"        # the team put back
    assert df[df.action == "timeout"].team.iloc[0] == "MIA"
    assert pbp.charged_timeouts(df).sum() == 1
    assert (tmp_path / f"pbp_{GID}.json").exists() and (tmp_path / "nba_mirror" / "nbastatsv3_po_2015.tar.xz").exists()
    n = len(copies)
    again, src2 = pbp.fetch(GID, tmp_path)                   # from the cache: nothing asked
    assert len(copies) == n and src2 == src and again.equals(df)
    mirror._MEMO.clear()                                     # a new session: the season file is on disk
    none, why = pbp.fetch("0041500215", tmp_path)
    assert none is None and "no rows for 0041500215" in why
    assert sum("nbastatsv3_po_2015" in u for u in copies) == 1    # downloaded once


def test_box_score_and_rosters_from_the_copy(tmp_path, copies):
    box, src = pbp.fetch_boxscore(GID, tmp_path)
    assert src == mirror.BOX_SOURCE
    assert set(box.person_id) == {200768, 201942, 201574, 2548, 202355}       # NBA.com ids, not ESPN's
    lowry = box[box.person_id == 200768].iloc[0]
    assert (lowry.team, lowry.jersey, lowry.first_name, lowry.family_name, lowry.starter) == \
        ("TOR", "7", "Kyle", "Lowry", True)
    assert box[box.person_id == 201574].seconds.iloc[0] == 0                   # did not play
    r = rosters.game_rosters({"away": "TOR", "home": "MIA"}, box, GID, None, None, True, tmp_path)
    assert r.source == "box score" and r.player("TOR", "10")["name"] == "DeMar DeRozan"
    # the whole game's box score only: a time range is NBA Stats' alone
    got, why = pbp.fetch_boxscore(GID, tmp_path, start=0, end=120)
    assert got is None and "GitHub" not in why


def test_season_roster_and_game_ids_from_the_copy(tmp_path, copies):
    t, src = rosters.fetch_team_roster("TOR", 2015, tmp_path)
    assert src.startswith("season roster copy") and dict(zip(t.number, t.name))["7"] == "Kyle Lowry"
    assert set(t.person_id) == {200768, 201942, 201574}
    r = rosters.game_rosters({"away": "TOR", "home": "MIA"}, None, GID, None, None, True, tmp_path)
    assert "season roster copy" in r.source and len(r.table) == 5
    games = pbp.games_on(dt.date(2016, 5, 7))
    assert {"game_id": GID, "away": "TOR", "home": "MIA"} in games
    assert pbp.find_game_id(dt.date(2016, 5, 7), ["MIA", "TOR"]) == GID


def test_full_pipeline_load_uses_the_copies(tmp_path, copies):
    from pathlib import Path
    from courtvision import pipeline
    from courtvision.config import Config
    cfg = Config.load(None, output={"cache_dir": str(tmp_path)}, game_state={"game_id": GID})
    game_id, df, source, extra = pipeline.load_pbp(Path("game.mp4"), cfg, None)
    assert game_id == GID and source == mirror.PBP_SOURCE and extra["boxscore"] == mirror.BOX_SOURCE
    assert extra["game_starters"] == {"TOR": [200768, 201942], "MIA": [2548, 202355]}


class _Reply:
    def __init__(self, body=b"{}"):
        self.body, self.headers = body, {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_stats_nba_com_gets_browser_headers(monkeypatch):
    sent = {}

    def urlopen(req, timeout):
        sent[req.full_url.split("/")[2]] = {k.lower(): v for k, v in req.header_items()}
        return _Reply()
    monkeypatch.setattr(pbp.urllib.request, "urlopen", urlopen)
    pbp._get("https://stats.nba.com/stats/playbyplayv3?GameID=1", 1)
    pbp._get("https://cdn.nba.com/static/json/x.json", 1)
    assert sent["stats.nba.com"]["x-nba-stats-origin"] == "stats" and sent["stats.nba.com"]["referer"]
    assert "x-nba-stats-origin" not in sent["cdn.nba.com"] and "Chrome" in sent["cdn.nba.com"]["user-agent"]


def test_retries_a_host_that_answers_but_not_one_that_never_did(monkeypatch):
    replies = []

    def urlopen(req, timeout):
        r = replies.pop(0)
        if r == "timeout":
            raise urllib.error.URLError(TimeoutError("timed out"))
        if r == "busy":
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, None)
        return _Reply()
    monkeypatch.setattr(pbp.urllib.request, "urlopen", urlopen)
    url = "https://stats.nba.com/stats/x"
    replies[:] = ["timeout", "ok"]
    with pytest.raises(urllib.error.URLError):            # never answered: one wait, no retry
        pbp._get(url, 1)
    assert replies == ["ok"]
    assert pbp._get(url, 1) == {}                          # it answers now
    replies[:] = ["timeout", "busy", "ok"]                 # a slow moment, then busy: asked again
    assert pbp._get(url, 1) == {} and not replies
    replies[:] = ["timeout"] * 3                           # stalls for good: down after DOWN_AFTER
    with pytest.raises(urllib.error.URLError):
        pbp._get(url, 1)
    assert "stats.nba.com" in pbp._DOWN and not replies
    with pytest.raises(ConnectionError):
        pbp._get(url, 1)


def test_box_score_without_numbers_takes_them_from_the_game_roster_copy(tmp_path, copies):
    """NBA Stats v2 box scores have no jerseyNum: the numbers worn that night come from the copy."""
    v2 = {"resultSets": [{"name": "PlayerStats", "headers": ["PLAYER_ID", "TEAM_ABBREVIATION", "PLAYER_NAME",
                                                            "START_POSITION", "MIN"],
                          "rowSet": [[200768, "TOR", "Kyle Lowry", "G", "45:00"], [2548, "MIA", "Dwyane Wade", "G", "40:00"]]}]}
    box = pbp.parse_boxscore(v2)
    assert box.jersey.isna().all()
    r = rosters.game_rosters({"away": "TOR", "home": "MIA"}, box, GID, None, None, True, tmp_path)
    assert r.source == "game roster copy (ESPN, GitHub)" and r.player("TOR", "10")["name"] == "DeMar DeRozan"
    assert any("no jersey numbers" in n for n in r.notes)
    # the wrong game's copy (other teams) is not used: season rosters instead
    r2 = rosters.game_rosters({"away": "GSW", "home": "POR"}, box.assign(team=["GSW", "POR"]), GID, None, None,
                              True, tmp_path)
    assert r2.source != "game roster copy (ESPN, GitHub)"
