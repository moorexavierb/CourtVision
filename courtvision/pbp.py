"""The game's official play-by-play from NBA.com, placed in the video by the game clock.

Sources, tried in order:

1. NBA.com live data feed, ``https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_<id>.json``
   (the feed behind NBA.com game pages; a CDN, so it usually answers from Colab; recent seasons
   only: older games answer 403).
2. NBA Stats, ``https://stats.nba.com/stats/playbyplayv3?GameID=<id>`` (every season since
   1996-97; the endpoint the ``nba_api`` package wraps; blocked or stalled from many cloud
   machines, Colab included).
3. A public copy of NBA Stats' playbyplayv3 on GitHub (mirror.py), which answers from Colab.

Or a JSON file saved from any of them (``pbp_file``). The box score (players, the number each wore,
starters) is tried the same way, the copy being ESPN's game rosters with NBA.com ids (mirror.py). The game id is the
10-digit number at the end of the game's NBA.com address, e.g. https://www.nba.com/game/cle-vs-gsw-0041500407
(00 + 4 for playoffs / 2 for regular season + the season's first year + the game number).

``normalize`` turns either format into one table, one row per action:

    order | period | clock_s (seconds left in the period) | team (tricode) | side (home, away)
    | action (shot, free_throw, rebound, turnover, foul, timeout, substitution, violation,
      jump_ball, instant_replay, period, ...) | sub_type | made | points | score_away | score_home
    | player | description

``align`` finds each action in the video: the samples where the decoded game clock (gamestate.py)
shows the action's period and time. ``timeouts`` counts each team's charged timeouts with the
NBA's rules (from 2017-18: seven per game, at most four in the fourth period, at most two after
its three-minute mark, two per overtime; Rule 5 Section VI, https://official.nba.com/rule-no-5-scoring-and-timing,
and https://pr.nba.com/nba-rules-changes-2017-18).
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .gamestate import NBA_TEAMS, TEAM_ALIASES, teams_in_text

log = logging.getLogger(__name__)

LIVE_URL = "https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_{game_id}.json"
STATS_URL = "https://stats.nba.com/stats/playbyplayv3?GameID={game_id}&StartPeriod=0&EndPeriod=0"
SCOREBOARD_URL = "https://stats.nba.com/stats/scoreboardv2?DayOffset=0&GameDate={date}&LeagueID=00"
SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
GAMES_PAGE_URL = "https://www.nba.com/games?date={date}"
GAME_LINK = re.compile(r"/game/([a-z]{3})-vs-([a-z]{3})-(00\d{8})")   # NBA.com game address: away-vs-home-id
HEADERS = {   # what a browser on NBA.com sends; NBA Stats refuses requests without them
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip", "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
}
# stats.nba.com stalls requests that don't look like NBA.com's own pages calling it: these are the
# headers Chrome sends from www.nba.com/stats (and the two x-nba-stats ones nba_api sends).
STATS_HEADERS = {
    **HEADERS, "Cache-Control": "no-cache", "Pragma": "no-cache",
    "x-nba-stats-origin": "stats", "x-nba-stats-token": "true",
    "Sec-Ch-Ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0", "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "empty", "Sec-Fetch-Mode": "cors", "Sec-Fetch-Site": "same-site",
}
TIMEOUT = 45           # seconds per NBA.com request: stats.nba.com can take half a minute to answer
PBP_COLUMNS = ["order", "period", "clock_s", "team", "side", "action", "sub_type", "made", "points",
               "score_away", "score_home", "player", "description",
               # who else took part, and more about the shot (empty where the source does not say)
               "action_number", "person_id", "assist", "assist_id", "steal", "steal_id", "block", "block_id",
               "foul_drawn", "foul_drawn_id", "sub_in", "sub_in_id", "sub_out", "sub_out_id",
               "shot_value", "shot_distance_ft", "x_legacy", "y_legacy", "ft_n", "ft_of", "possession_team"]
RULES_2017_SEASON = 2017   # first season of the current timeout rules (2017-18)


# --------------------------------------------------------------------------- game ids

def parse_game_id(text) -> Optional[str]:
    """The NBA.com game id in a URL, file name or id string ("0041500407"), or None."""
    m = re.search(r"(?<!\d)(00[1-6]\d{7})(?!\d)", str(text or ""))
    return m[1] if m else None


def season_of(game_id: str) -> int:
    """First year of the season: 0041500407 -> 2015 (the 2015-16 season)."""
    yy = int(game_id[3:5])
    return 1900 + yy if yy >= 46 else 2000 + yy


_MONTHS = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                                            "oct", "nov", "dec"])}


def date_in_text(text: str) -> Optional[dt.date]:
    """A game date in a file name or title: 2016-06-19, 20160619, june_19_2016, 19 jun 2016."""
    t = str(text).lower()
    for pat, order in [(r"(?<!\d)(20\d{2}|19\d{2})[-_. ]?([01]\d)[-_. ]?([0-3]\d)(?!\d)", "ymd"),
                       (r"([a-z]{3})[a-z]*[-_. ]+([0-3]?\d)(?:st|nd|rd|th)?[-_., ]+(20\d{2}|19\d{2})", "mdy"),
                       (r"(?<!\d)([0-3]?\d)[-_. ]+([a-z]{3})[a-z]*[-_., ]+(20\d{2}|19\d{2})", "dmy")]:
        for m in re.finditer(pat, t):
            try:
                if order == "ymd":
                    return dt.date(int(m[1]), int(m[2]), int(m[3]))
                if order == "mdy" and m[1] in _MONTHS:
                    return dt.date(int(m[3]), _MONTHS[m[1]], int(m[2]))
                if order == "dmy" and m[2] in _MONTHS:
                    return dt.date(int(m[3]), _MONTHS[m[2]], int(m[1]))
            except ValueError:
                continue
    return None


# A host that blocks this machine (stats.nba.com blocks many cloud servers) makes every request
# wait for its timeout; after DOWN_AFTER failures in a row it is not asked again this session. One
# slow answer is not enough: stats.nba.com sometimes takes longer than the timeout and then answers.
# A host that has answered this session is asked again after a timeout or a busy answer (RETRIES);
# one that never answered is not, so a blocked host costs DOWN_AFTER waits, not more.
DOWN_AFTER = 3
RETRIES = 2
RETRY_WAIT = 3.0
RETRY_STATUS = {429, 500, 502, 503, 504}
_FAILS: dict[str, int] = {}
_DOWN: set[str] = set()
_ANSWERED: set[str] = set()


def _headers(host: str) -> dict:
    return STATS_HEADERS if host == "stats.nba.com" else HEADERS


def _fetch(url: str, timeout: float, headers: Optional[dict] = None) -> bytes:
    host = urllib.parse.urlsplit(url).netloc
    for attempt in range(RETRIES + 1):
        if host in _DOWN:
            raise ConnectionError(f"{host} did not answer {DOWN_AFTER} requests in a row earlier")
        req = urllib.request.Request(url, headers=headers or _headers(host))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                if r.headers.get("Content-Encoding", "") == "gzip" or data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
        except urllib.error.HTTPError as e:
            _FAILS.pop(host, None)     # the host answers (a missing game, a refused request)
            _ANSWERED.add(host)
            if e.code in RETRY_STATUS and attempt < RETRIES:
                time.sleep(RETRY_WAIT * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            _FAILS[host] = _FAILS.get(host, 0) + 1
            if _FAILS[host] >= DOWN_AFTER:
                _DOWN.add(host)
            if host in _ANSWERED and host not in _DOWN and attempt < RETRIES:
                time.sleep(RETRY_WAIT * (attempt + 1))
                continue
            raise
        _FAILS.pop(host, None)
        _ANSWERED.add(host)
        return data
    raise AssertionError("unreachable")


def _get(url: str, timeout: float) -> dict:
    return json.loads(_fetch(url, timeout).decode("utf-8"))


def games_in_page(html: str) -> list[dict]:
    """[{game_id, away, home}] from the game addresses linked in an NBA.com page."""
    out, seen = [], set()
    for away, home, gid in GAME_LINK.findall(html):
        if gid not in seen:
            seen.add(gid)
            out.append({"game_id": gid, "away": away.upper(), "home": home.upper()})
    return out


def games_on(date: dt.date, timeout: float = 30) -> list[dict]:
    """[{game_id, away, home}] of every NBA game on a date: the NBA Stats scoreboard, then NBA.com's
    games page for the date (its game addresses hold the ids), then the GitHub copy of ESPN's
    schedule with NBA.com ids (mirror.py), then the current season's schedule."""
    try:
        js = _get(SCOREBOARD_URL.format(date=date.isoformat()), timeout)
        rs = {r["name"]: r for r in js["resultSets"]}["GameHeader"]
        rows = [dict(zip(rs["headers"], row)) for row in rs["rowSet"]]
        out = []
        for r in rows:
            code = str(r.get("GAMECODE", "")).split("/")[-1]   # "20160619/CLEGSW": visitor, then home
            if len(code) == 6:
                out.append({"game_id": r["GAME_ID"], "away": code[:3], "home": code[3:]})
        return out
    except Exception as e:  # noqa: BLE001 - any network or format problem: try the next source
        log.info("NBA Stats scoreboard for %s: %s", date, e)
    try:
        html = _fetch(GAMES_PAGE_URL.format(date=date.isoformat()), timeout,
                      {**HEADERS, "Accept": "text/html,application/xhtml+xml"}).decode("utf-8", "replace")
        out = games_in_page(html)
        if out:
            return out
    except Exception as e:  # noqa: BLE001
        log.info("NBA.com games page for %s: %s", date, e)
    try:
        from . import mirror
        out = mirror.games_on(date)
        if out:
            return out
    except Exception as e:  # noqa: BLE001
        log.info("schedule copy for %s: %s", date, e)
    try:
        js = _get(SCHEDULE_URL, timeout)
        out = []
        for day in js["leagueSchedule"]["gameDates"]:
            for g in day["games"]:
                if str(g.get("gameCode", "")).startswith(date.strftime("%Y%m%d")):
                    out.append({"game_id": g["gameId"], "away": g["awayTeam"]["teamTricode"],
                                "home": g["homeTeam"]["teamTricode"]})
        return out
    except Exception as e:  # noqa: BLE001
        log.info("NBA.com schedule: %s", e)
    return []


def find_game_id(date: dt.date, teams: list[str], timeout: float = 30) -> Optional[str]:
    """The id of the game between these teams (NBA.com tricodes) on this date (or a day either side,
    for dates written in another time zone)."""
    want = {TEAM_ALIASES.get(t, t) for t in teams}
    for d in (date, date - dt.timedelta(days=1), date + dt.timedelta(days=1)):
        for g in games_on(d, timeout):
            have = {TEAM_ALIASES.get(g["away"], g["away"]), TEAM_ALIASES.get(g["home"], g["home"])}
            if want and want <= have:
                return g["game_id"]
    return None


def resolve_game_id(setting, video_name: str, bug_teams: Optional[list[str]] = None,
                    timeout: float = 30, date=None) -> tuple[Optional[str], str]:
    """(game id, how it was found). In order: the setting (an id or NBA.com game address), an id
    in the file name, or the date (given, else from the file name) plus the teams (from the bug or
    the name) looked up on the NBA's scoreboard."""
    gid = parse_game_id(setting)
    if gid:
        return gid, "setting"
    gid = parse_game_id(video_name)
    if gid:
        return gid, "file name"
    if isinstance(date, str):
        try:
            date = dt.date.fromisoformat(date.strip()[:10])
        except ValueError:
            date = None
    date = date or date_in_text(video_name)
    teams = [t for t in (bug_teams or []) if t] or teams_in_text(video_name)
    if date and len(teams) >= 2:
        gid = find_game_id(date, teams[:2], timeout)
        if gid:
            return gid, f"scoreboard {date} {'/'.join(teams[:2])}"
        return None, f"no game found for {'/'.join(teams[:2])} on {date} (or the scoreboard did not answer)"
    return None, "no game id: set game_state.game_id (the number at the end of the game's NBA.com address)"


# --------------------------------------------------------------------------- fetch and normalise

def fetch(game_id: str, cache_dir: Optional[str | Path] = None, timeout: float = TIMEOUT,
          pbp_file: Optional[str | Path] = None, roster: Optional[pd.DataFrame] = None
          ) -> tuple[Optional[pd.DataFrame], str]:
    """(normalised play-by-play, source) or (None, reason). The raw JSON is kept in cache_dir so
    a re-run does not fetch again. roster: the box score's players (fetch_boxscore), for names."""
    from . import mirror
    if pbp_file:
        return normalize(json.loads(Path(pbp_file).read_text()), roster), f"file {Path(pbp_file).name}"
    cache = Path(cache_dir) / f"pbp_{game_id}.json" if cache_dir else None
    if cache is not None and cache.exists():
        js = json.loads(cache.read_text())
        return normalize(js, roster), js.get("_source", "cache")
    errors = []
    sources = [("NBA.com live data", lambda: _get(LIVE_URL.format(game_id=game_id), timeout)),
               ("NBA Stats playbyplayv3", lambda: _get(STATS_URL.format(game_id=game_id), timeout)),
               (mirror.PBP_SOURCE, lambda: mirror.pbp_json(game_id, cache_dir))]
    for name, get in sources:
        try:
            js = get()
            df = normalize(js, roster)
            if not len(df):
                raise ValueError("no actions")
            df.attrs["game_id"] = df.attrs.get("game_id") or game_id
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({**js, "_source": name}))
            return df, name
        except Exception as e:  # noqa: BLE001 - try the next source
            errors.append(f"{name}: {type(e).__name__} {e}"[:200])
    return None, "; ".join(errors)


# --------------------------------------------------------------------------- box score: players and starters

BOX_V3_URL = ("https://stats.nba.com/stats/boxscoretraditionalv3?GameID={game_id}&LeagueID=00&StartPeriod=0"
              "&EndPeriod=0&StartRange={start}&EndRange={end}&RangeType={range_type}")
BOX_V2_URL = ("https://stats.nba.com/stats/boxscoretraditionalv2?GameID={game_id}&StartPeriod=0&EndPeriod=0"
              "&StartRange={start}&EndRange={end}&RangeType={range_type}")
BOX_LIVE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
BOX_COLUMNS = ["person_id", "team", "first_name", "family_name", "name_i", "jersey", "starter", "seconds"]


def _minutes_s(v) -> float:
    """ "PT24M10.00S", "24:10" or "24" (minutes) -> seconds; NaN when blank."""
    s = str(v if v is not None else "").strip()
    if not s:
        return np.nan
    c = _clock_s(s)
    if not np.isnan(c):
        return c
    try:
        return float(s) * 60
    except ValueError:
        return np.nan


def parse_boxscore(js: dict) -> pd.DataFrame:
    """Players from any of the three box score formats (stats v3, stats v2, live data)."""
    rows = []
    if "boxScoreTraditional" in js:                                   # stats v3
        b = js["boxScoreTraditional"]
        for side in ("awayTeam", "homeTeam"):
            t = b.get(side) or {}
            for p in t.get("players") or []:
                st = p.get("statistics") or {}
                rows.append({"person_id": p.get("personId"), "team": t.get("teamTricode"),
                             "first_name": p.get("firstName"), "family_name": p.get("familyName"),
                             "name_i": p.get("nameI"), "jersey": p.get("jerseyNum"),
                             "starter": bool(str(p.get("position") or "").strip()),
                             "seconds": _minutes_s(st.get("minutes"))})
    elif "resultSets" in js:                                          # stats v2
        rs = {r["name"]: r for r in js["resultSets"]}.get("PlayerStats") or js["resultSets"][0]
        for row in rs["rowSet"]:
            r = dict(zip(rs["headers"], row))
            name = str(r.get("PLAYER_NAME") or "")
            first, _, family = name.partition(" ")
            rows.append({"person_id": r.get("PLAYER_ID"), "team": r.get("TEAM_ABBREVIATION"), "first_name": first,
                         "family_name": family or first, "name_i": f"{first[:1]}. {family}" if family else name,
                         "jersey": None, "starter": bool(str(r.get("START_POSITION") or "").strip()),
                         "seconds": _minutes_s(r.get("MIN"))})
    elif "game" in js:                                                # live data
        g = js["game"]
        for side in ("awayTeam", "homeTeam"):
            t = g.get(side) or {}
            for p in t.get("players") or []:
                st = p.get("statistics") or {}
                rows.append({"person_id": p.get("personId"), "team": t.get("teamTricode"),
                             "first_name": p.get("firstName"), "family_name": p.get("familyName"),
                             "name_i": p.get("nameI"), "jersey": p.get("jerseyNum"),
                             "starter": str(p.get("starter")) in ("1", "True", "true"),
                             "seconds": _minutes_s(st.get("minutes"))})
    df = pd.DataFrame(rows, columns=BOX_COLUMNS)
    df["person_id"] = pd.to_numeric(df.person_id, errors="coerce")
    df = df[df.person_id.notna() & df.team.notna()].copy()
    df["person_id"] = df.person_id.astype(int)
    for c in ("first_name", "family_name", "name_i", "jersey"):
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df.reset_index(drop=True)


def fetch_boxscore(game_id: str, cache_dir: Optional[str | Path] = None, timeout: float = TIMEOUT,
                   start: int = 0, end: int = 0) -> tuple[Optional[pd.DataFrame], str]:
    """(players, source) or (None, reason): the whole game's box score, or (start, end in tenths of a
    second of game time from the opening tip) only who played in that range (NBA Stats only).
    Cached like the play-by-play. The whole game's falls back to ESPN's game rosters (mirror.py)."""
    from . import mirror
    ranged = bool(start or end)
    name = f"box_{game_id}" + (f"_{start}_{end}" if ranged else "") + ".json"
    cache = Path(cache_dir) / name if cache_dir else None
    if cache is not None and cache.exists():
        js = json.loads(cache.read_text())
        return parse_boxscore(js), js.get("_source", "cache")
    nba = lambda url: lambda: _get(url.format(game_id=game_id, start=start, end=end,
                                              range_type=2 if ranged else 0), timeout)
    sources = [("NBA Stats boxscoretraditionalv3", nba(BOX_V3_URL)), ("NBA Stats boxscoretraditionalv2", nba(BOX_V2_URL))]
    if not ranged:
        sources = ([("NBA.com live data", nba(BOX_LIVE_URL))] + sources
                   + [(mirror.BOX_SOURCE, lambda: mirror.box_json(game_id, cache_dir))])
    errors = []
    for src, get in sources:
        try:
            js = get()
            df = parse_boxscore(js)
            if not len(df):
                raise ValueError("no players")
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({**js, "_source": src}))
            return df, src
        except Exception as e:  # noqa: BLE001 - try the next source
            errors.append(f"{src}: {type(e).__name__} {e}"[:200])
    return None, "; ".join(errors)


def period_start_tenths(period: int) -> int:
    """Game time at a period's start, in tenths of a second from the opening tip."""
    return 7200 * (period - 1) if period <= 4 else 4 * 7200 + 3000 * (period - 5)


def starters_from_box(df: pd.DataFrame, period: int, cache_dir=None, timeout: float = TIMEOUT
                      ) -> tuple[Optional[dict], str]:
    """({tricode: [5 ids]}, source) for a period from the box score over its first seconds (until
    the first action with a later game clock, as pbpstats does), or (None, why)."""
    rows = df[df.period == period]
    length = 720.0 if period <= 4 else 300.0
    later = rows.clock_s[rows.clock_s < length - 1e-6]
    first = float(later.iloc[0]) if len(later) else length - 1.0
    start = period_start_tenths(period)
    end = start + max(int(round((length - first) * 10)), 10)
    box, src = fetch_boxscore(str(df.attrs.get("game_id") or ""), cache_dir, timeout, start, end) \
        if df.attrs.get("game_id") else (None, "no game id")
    if box is None:
        return None, src
    played = box[box.seconds.fillna(0) > 0]
    out = {t: g.person_id.astype(int).tolist() for t, g in played.groupby("team")}
    if len(out) != 2 or any(len(v) != 5 for v in out.values()):
        return None, f"{src}: {', '.join(f'{t} {len(v)}' for t, v in out.items()) or 'nobody'} played in the range"
    return out, src


def _clock_s(v) -> float:
    """ "PT11M47.00S" -> 707.0; "11:47" -> 707.0."""
    s = str(v or "")
    if m := re.fullmatch(r"PT(\d+)M([\d.]+)S", s):
        return 60 * int(m[1]) + float(m[2])
    if m := re.fullmatch(r"(\d+):(\d+(?:\.\d+)?)", s):
        return 60 * int(m[1]) + float(m[2])
    return np.nan


_ACTIONS = {"madeshot": "shot", "missedshot": "shot", "2pt": "shot", "3pt": "shot", "freethrow": "free_throw",
            "jumpball": "jump_ball", "instantreplay": "instant_replay"}
_KNOWN = {"shot", "free_throw", "rebound", "turnover", "steal", "block", "foul", "violation", "substitution",
          "timeout", "jump_ball", "instant_replay", "ejection", "period", "game", "stoppage", "memo"}
# Rows without an action type (playbyplayv3 gives a steal or a block its own row, typed ""), by text.
_BY_TEXT = [(re.compile(p, re.I), a) for p, a in [
    (r"^SUB\b", "substitution"), (r"\bSTEAL\b", "steal"), (r"\bBLOCK\b", "block"), (r"\bREBOUND\b", "rebound"),
    (r"\bTimeout\b", "timeout"), (r"^Jump Ball", "jump_ball"), (r"\bTurnover\b", "turnover"),
    (r"\bFree Throw\b", "free_throw"), (r"\bFOUL\b", "foul"), (r"\bViolation\b", "violation"),
    (r"\bEjection\b", "ejection"), (r"Instant Replay", "instant_replay"), (r"\(\d+ PTS\)|^MISS ", "shot")]]
_SUB = re.compile(r"^SUB:\s*(.+?)\s+FOR\s+(.+?)\s*$", re.I)                 # v3: "SUB: Iguodala FOR Green"
_SUB_LIVE = re.compile(r"^SUB\s+(in|out)\s*:\s*(.+?)\s*$", re.I)            # live: "SUB in: Iguodala"
_AST = re.compile(r"\(([^()]+?)\s+\d+\s+AST\)")                             # "... (3 PTS) (Green 2 AST)"
_FT = re.compile(r"(\d)\s*of\s*(\d)", re.I)                                 # "Free Throw 2 of 2"
_DIST = re.compile(r"(\d+)'")
_TEAM_IDS = (1610612700, 1610612799)    # NBA team ids: a team rebound's or team turnover's "person"


def _person(v) -> Optional[int]:
    """A player's NBA.com person id; None for 0, blanks and team ids."""
    try:
        i = int(float(v))
    except (TypeError, ValueError):
        return None
    return i if i > 0 and not (_TEAM_IDS[0] <= i <= _TEAM_IDS[1]) else None


def name_key(name) -> str:
    """A name for matching: "D'Angelo Russell Jr." -> "dangelo russell"; "Gilgeous-Alexander" -> "gilgeous alexander"."""
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`]", "", s).replace("-", " ")
    s = re.sub(r"[^a-z ]", " ", s)
    words = [w for w in s.split() if w not in ("jr", "sr", "ii", "iii", "iv")]
    return " ".join(words)


def _first(*vals):
    for v in vals:
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip() != "":
            return v
    return None


def normalize(js: dict, roster: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One table from either source (live data feed or playbyplayv3). Who else took part (assist,
    steal, block, foul drawn, substitutions in and out) comes from the live feed's fields, or from
    the description ("(Green 2 AST)", "SUB: Iguodala FOR Green") matched to the players in the game,
    or to ``roster`` (the box score, fetch_boxscore) when given."""
    actions = (js.get("game") or {}).get("actions") or []
    tricode = {}
    for a in actions:
        if a.get("teamId") and a.get("teamTricode"):
            tricode[str(a["teamId"])] = a["teamTricode"]
    rows = []
    for i, a in enumerate(actions):
        raw = str(a.get("actionType") or "")
        key = raw.lower().replace(" ", "").replace("_", "")
        action = _ACTIONS.get(key, key or "other")
        desc = str(a.get("description") or "")
        if action not in _KNOWN:
            action = next((name for pat, name in _BY_TEXT if pat.search(desc)), action)
        result = str(a.get("shotResult") or "").lower()
        made = None
        if action in ("shot", "free_throw"):
            if result in ("made", "missed"):
                made = result == "made"
            elif key in ("madeshot", "missedshot"):
                made = key == "madeshot"
            else:
                made = not desc.upper().startswith("MISS")
        three = key == "3pt" or str(a.get("shotValue")) == "3" or "3PT" in desc.upper()
        value = (1 if action == "free_throw" else 3 if three else 2) if action in ("shot", "free_throw") else None
        points = value if made else 0
        sub = " ".join(str(a.get(k) or "") for k in ("subType", "descriptor")).strip()
        ft = _FT.search(f"{sub} {desc}") if action == "free_throw" else None
        dist = pd.to_numeric(a.get("shotDistance"), errors="coerce")
        if action == "shot" and (pd.isna(dist) or (dist == 0 and _DIST.search(desc))):
            m = _DIST.search(desc)
            dist = float(m[1]) if m else (0.0 if action == "shot" and "dunk" in desc.lower() else np.nan)
        person = _person(a.get("personId"))
        r = {"order": a.get("orderNumber") or a.get("actionNumber") or i, "period": int(a.get("period") or 0),
             "clock_s": _clock_s(a.get("clock")), "team": a.get("teamTricode") or None,
             "location": a.get("location") or None, "action": action, "sub_type": sub, "made": made,
             "points": points, "score_away": pd.to_numeric(a.get("scoreAway"), errors="coerce"),
             "score_home": pd.to_numeric(a.get("scoreHome"), errors="coerce"),
             "player": _first(a.get("playerNameI"), a.get("playerName")), "description": desc,
             "action_number": pd.to_numeric(a.get("actionNumber"), errors="coerce"), "person_id": person,
             "_last": a.get("playerName") or None,
             "assist": a.get("assistPlayerNameInitial") or None, "assist_id": _person(a.get("assistPersonId")),
             "steal": a.get("stealPlayerName") or None, "steal_id": _person(a.get("stealPersonId")),
             "block": a.get("blockPlayerName") or None, "block_id": _person(a.get("blockPersonId")),
             "foul_drawn": a.get("foulDrawnPlayerName") or None, "foul_drawn_id": _person(a.get("foulDrawnPersonId")),
             "sub_in": None, "sub_in_id": None, "sub_out": None, "sub_out_id": None,
             "shot_value": value, "shot_distance_ft": dist if action == "shot" else np.nan,
             "x_legacy": pd.to_numeric(a.get("xLegacy"), errors="coerce") if action == "shot" else np.nan,
             "y_legacy": pd.to_numeric(a.get("yLegacy"), errors="coerce") if action == "shot" else np.nan,
             "ft_n": int(ft[1]) if ft else None, "ft_of": int(ft[2]) if ft else None,
             "possession_team": tricode.get(str(a.get("possession") or ""))}
        if action == "shot" and made and not r["assist"] and (m := _AST.search(desc)):
            r["assist"] = m[1].strip()
        if action == "substitution":
            if (m := _SUB.match(desc)):
                r["sub_in"], r["sub_out"] = m[1], m[2]
            elif (m := _SUB_LIVE.match(desc)) or sub.lower() in ("in", "out"):
                kind = (m[1] if m else sub).lower()
                r[f"sub_{kind}"], r[f"sub_{kind}_id"] = (r["player"] or (m[2] if m else None)), person
        rows.append(r)
    if not rows:
        return pd.DataFrame(columns=PBP_COLUMNS)
    df = pd.DataFrame(rows)
    df["_i"] = np.arange(len(df))
    df = df.sort_values(["period", "_i"], kind="stable").reset_index(drop=True)
    df[["score_away", "score_home"]] = df[["score_away", "score_home"]].ffill().fillna(0)
    sides = home_away(df)
    df["side"] = df.team.map(lambda t: sides.get(t))
    df.attrs["teams"] = {v: k for k, v in sides.items()}
    df.attrs["game_id"] = str((js.get("game") or {}).get("gameId") or "") or None
    _link_players(df, roster)
    for c in ["action_number", "person_id", "assist_id", "steal_id", "block_id", "foul_drawn_id", "sub_in_id",
              "sub_out_id", "shot_value", "ft_n", "ft_of"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    out = df[PBP_COLUMNS]
    out.attrs = dict(df.attrs)
    return out


def players_in(df: pd.DataFrame, roster: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Every player the play-by-play names: person_id, team, name ("S. Curry"), last ("Curry"),
    plus first_name, family_name and jersey when a box score roster is given."""
    seen: dict[int, dict] = {}
    if roster is not None and len(roster):
        for r in roster.itertuples():
            seen[int(r.person_id)] = {"person_id": int(r.person_id), "team": r.team, "name": r.name_i,
                                      "last": r.family_name, "first_name": r.first_name,
                                      "family_name": r.family_name, "jersey": r.jersey}
    last = df["_last"] if "_last" in df else pd.Series([None] * len(df), index=df.index)
    for pid, team, name, ln, action in zip(df.person_id, df.team, df.player, last, df.action):
        if pid is None or pd.isna(pid) or action == "jump_ball" or not isinstance(team, str):
            continue     # a jump ball's team is the team that won it, not always the player's
        d = seen.setdefault(int(pid), {"person_id": int(pid), "team": team, "name": name, "last": ln})
        d["name"] = d.get("name") or name
        d["last"] = d.get("last") or ln
    cols = ["person_id", "team", "name", "last", "first_name", "family_name", "jersey"]
    return pd.DataFrame(list(seen.values())).reindex(columns=cols) if seen else pd.DataFrame(columns=cols)


def resolve_name(name, team: Optional[str], players: pd.DataFrame) -> Optional[int]:
    """The person id of a player named in a description ("Green", "D. Green", "Mar. Morris",
    "Draymond Green") among a team's players, or None when no one or more than one matches."""
    k = name_key(name)
    if not k or not len(players):
        return None
    cands = players[players.team == team] if team else players
    keys = {c: cands[c].map(name_key) for c in ("name", "last", "family_name") if c in cands}
    if "first_name" in cands:
        keys["full"] = (cands.first_name.fillna("") + " " + cands.family_name.fillna("")).map(name_key)
    for col in ("name", "full", "last", "family_name"):
        if col in keys:
            hit = cands.person_id[keys[col] == k].unique()
            if len(hit) == 1:
                return int(hit[0])
            if len(hit) > 1:
                return None
    m = re.match(r"^([a-z]+) (.+)$", k)     # an initial or a short first name: "mar morris", "d green"
    if m and "last" in keys:
        same = cands[(keys["last"] == m[2])]
        first = same.first_name.fillna("").map(name_key) if "first_name" in same else pd.Series("", index=same.index)
        initial = same.name.fillna("").map(name_key).str[:1]
        ok = same[(first.str.startswith(m[1]) & (first != "")) | ((first == "") & (initial == m[1][:1]))]
        if ok.person_id.nunique() == 1:
            return int(ok.person_id.iloc[0])
    return None


def _link_players(df: pd.DataFrame, roster: Optional[pd.DataFrame]) -> None:
    """Fill in who: the incoming and outgoing players of a v3 substitution, v3 assists, and each
    turnover's steal and each missed shot's block from their own rows (v3 gives them a row of their
    own with the same action number). Players named only in a description get a negative id."""
    players = players_in(df, roster)
    df.attrs["players"] = players.astype(object).where(players.notna(), None).to_dict("records")
    teams = [t for t in df.attrs.get("teams", {}).values()]
    other = lambda t: next((x for x in teams if x != t), None)
    names: dict[tuple, int] = {}

    def pid(name, team):
        p = resolve_name(name, team, players)
        if p is not None:
            return p
        k = (team, name_key(name))
        return names.setdefault(k, -(len(names) + 1))

    display = dict(zip(players.person_id, players.name))
    for i in df.index[(df.action == "substitution") & df.sub_in.notna() & df.sub_out.notna()]:
        team, own = df.at[i, "team"], df.at[i, "person_id"]
        x, y = df.at[i, "sub_in"], df.at[i, "sub_out"]
        own_keys = {name_key(df.at[i, "player"]), name_key(df.at[i, "_last"])} - {""}
        if own is not None and not pd.isna(own) and name_key(x) in own_keys:
            df.at[i, "sub_in_id"], df.at[i, "sub_out_id"] = own, pid(y, team)
        elif own is not None and not pd.isna(own):
            df.at[i, "sub_in_id"], df.at[i, "sub_out_id"] = pid(x, team), own   # v2/v3: the person is the one going out
        else:
            df.at[i, "sub_in_id"], df.at[i, "sub_out_id"] = pid(x, team), pid(y, team)
    for i in df.index[df.assist.notna() & df.assist_id.isna()]:
        df.at[i, "assist_id"] = pid(df.at[i, "assist"], df.at[i, "team"])
    for kind, base in (("steal", "turnover"), ("block", "shot")):
        rows = df.index[(df.action == kind) & df.person_id.notna()]
        for i in rows:
            same = df.index[(df.action == base) & (df.period == df.at[i, "period"]) &
                            (df.clock_s == df.at[i, "clock_s"]) & (df.team == other(df.at[i, "team"]))]
            if pd.notna(df.at[i, "action_number"]):     # v3: the same action number as its turnover or shot
                by_num = [j for j in same if df.at[j, "action_number"] == df.at[i, "action_number"]]
                same = by_num or list(same)
            for j in list(same)[-1:] if len(same) else []:
                if df.at[j, f"{kind}_id"] is None or pd.isna(df.at[j, f"{kind}_id"]):
                    df.at[j, f"{kind}_id"], df.at[j, kind] = df.at[i, "person_id"], df.at[i, "player"]
    for col in ("sub_in", "sub_out", "assist", "steal", "block", "foul_drawn"):
        ids = df[f"{col}_id"]
        df[col] = [display.get(int(p), n) if p is not None and not pd.isna(p) else n for p, n in zip(ids, df[col])]
    df.attrs["name_only"] = {v: k for k, v in names.items()}


def home_away(df: pd.DataFrame) -> dict[str, str]:
    """{tricode: "home" | "away"}: whichever score went up when the team scored (the location
    field as a fallback)."""
    votes: dict[str, list[str]] = {}
    d_home = df.score_home.diff().fillna(df.score_home)
    d_away = df.score_away.diff().fillna(df.score_away)
    for t, dh, da, p in zip(df.team, d_home, d_away, df.points):
        if isinstance(t, str) and t and p:
            if dh > 0 and da == 0:
                votes.setdefault(t, []).append("home")
            elif da > 0 and dh == 0:
                votes.setdefault(t, []).append("away")
    if "location" in df:
        for t, loc in zip(df.team, df.location):
            if isinstance(t, str) and t and loc in ("h", "v"):
                votes.setdefault(t, []).append("home" if loc == "h" else "away")
    out = {t: max(set(v), key=v.count) for t, v in votes.items()}
    if len(out) == 1:   # one team never scored: the other is the other side
        others = [t for t in df.team.dropna().unique() if t not in out]
        if others:
            out[others[0]] = "away" if list(out.values())[0] == "home" else "home"
    return out


# --------------------------------------------------------------------------- timeouts

def charged_timeouts(df: pd.DataFrame) -> pd.Series:
    """True for timeouts charged to a team. Not charged: official timeouts, and a coach's
    challenge that overturned the call (a successful challenge keeps the timeout, since the
    challenge began in 2019-20)."""
    is_to = (df.action == "timeout") & df.team.notna()
    text = (df.sub_type.fillna("") + " " + df.description.fillna("")).str.lower()
    official = text.str.contains("official") | text.str.contains("no timeout")
    challenge = text.str.contains("challenge")
    overturn = (df.action == "instant_replay") & text.str.contains("overturn")
    restored = pd.Series(False, index=df.index)
    for i in df.index[is_to & challenge]:
        same = (df.period == df.period[i]) & ((df.clock_s - df.clock_s[i]).abs() <= 1.0)
        restored[i] = bool((overturn & same).any())
    return is_to & ~official & ~restored


def timeouts_left(used_reg: int, used_q4: int, used_late: int, used_ot: int, period: int, clock_s: float) -> int:
    """Timeouts a team has left under the 2017-18 rules (Rule 5 Section VI)."""
    if period <= 3:
        left = 7 - used_reg
    elif period == 4:
        left = min(7 - used_reg, 4 - used_q4)
        if clock_s <= 180:
            left = min(left, 2 - used_late)
    else:
        left = 2 - used_ot
    return max(int(left), 0)


# --------------------------------------------------------------------------- placing actions in the video

def display_tenths(tenths: np.ndarray) -> np.ndarray:
    """The clock at the official display's resolution: whole seconds above a minute, tenths below."""
    t = np.asarray(tenths, float)
    return np.where(t >= 600, np.floor(t / 10) * 10, t)


def game_key(period, tenths) -> np.ndarray:
    """Increasing through the game: period first, then time elapsed in it (at display resolution)."""
    return np.asarray(period, float) * 10000 + (10000 - display_tenths(tenths))


def align(pbp: pd.DataFrame, state: pd.DataFrame) -> pd.DataFrame:
    """Each action with sample_start/sample_end: the first run of samples where the decoded game
    clock shows the action's period and time (a stoppage: the whole stoppage). NaN when the video
    does not show that moment."""
    out = pbp.copy()
    out["sample_start"] = np.nan
    out["sample_end"] = np.nan
    per = state.period.to_numpy(float)
    clk = np.rint(state.game_clock_s.to_numpy(float) * 10)
    for p, g in out.groupby("period"):
        ks = np.flatnonzero((per == p) & ~np.isnan(clk))
        if not len(ks):
            continue
        c = clk[ks]
        for i, cs in zip(g.index, g.clock_s):
            if np.isnan(cs):
                continue
            t = int(round(cs * 10))
            lo, hi = (t, t) if t < 600 else (10 * (t // 10), 10 * (t // 10) + 9)
            hit = np.flatnonzero((c >= lo) & (c <= hi))
            if not len(hit):
                near = int(np.argmin(np.abs(c - t)))
                if abs(c[near] - t) > 15:
                    continue
                hit = np.array([near])
            brk = np.flatnonzero(np.diff(ks[hit]) != 1)
            end = hit[brk[0]] if len(brk) else hit[-1]
            out.at[i, "sample_start"] = ks[hit[0]]
            out.at[i, "sample_end"] = ks[end]
    return out


# --------------------------------------------------------------------------- merging into the game state

def merge(state: pd.DataFrame, pbp: pd.DataFrame, game_id: str, hz: float, fps: float,
          window_s: float = 3.0, min_compared: int = 20, min_agreement: float = 0.5):
    """Use the play-by-play on the decoded bug state.

    Returns (state, aligned play-by-play, timeout events, summary):

    * the bug's score is checked against the play-by-play: a sample agrees when the bug's score is
      one the play-by-play reaches within ``window_s`` of game time (the bug updates a moment
      after a basket, and free throws share one game-clock time). Agreeing samples keep the bug's
      value (exact timing); the others, and samples with no bug read, take the play-by-play's;
    * if the bug's two sides agree better swapped, the bug lists the home team first and its
      columns are swapped; if neither way agrees, the play-by-play is not this video's game and is
      not used (a warning in the summary);
    * timeouts left per team from the 2017-18 season on (counted, with the rules above), and
      timeouts used for every season (game_state.csv);
    * every timeout becomes an event at the sample its game-clock time is first shown.
    """
    season = season_of(game_id)
    teams = dict(pbp.attrs.get("teams", {}))
    summary = {"game_id": game_id, "season": f"{season}-{(season + 1) % 100:02d}", "teams": teams}
    st = state.copy()
    aligned = align(pbp, st)
    aligned["time_s"] = (aligned.sample_start / hz).round(3)
    aligned["frame"] = np.rint(aligned.sample_start / hz * fps)
    per = st.period.to_numpy(float)
    clk = np.rint(st.game_clock_s.to_numpy(float) * 10)
    known = ~np.isnan(per) & ~np.isnan(clk)
    if not known.any() or not len(pbp):
        summary.update(mapped_share=0.0, note="no game clock read, so the play-by-play cannot be placed")
        return st, aligned, _timeout_events(aligned.iloc[:0], fps, hz), summary

    K = np.maximum.accumulate(game_key(pbp.period, np.rint(pbp.clock_s.fillna(0).to_numpy() * 10)))
    A, H = pbp.score_away.to_numpy(float), pbp.score_home.to_numpy(float)
    g = game_key(per, clk)
    gmin, gmax = np.nanmin(g[known]), np.nanmax(g[known])
    in_range = (K >= gmin) & (K <= gmax)
    summary["mapped_share"] = round(float(aligned.sample_start.notna()[in_range].mean()), 3) if in_range.any() else 0.0
    after = np.searchsorted(K, np.where(known, g, -1), "right") - 1
    pa = np.where(after >= 0, A[np.clip(after, 0, None)], 0.0)
    ph = np.where(after >= 0, H[np.clip(after, 0, None)], 0.0)
    W = window_s * 10
    lo = np.searchsorted(K, g - W, "left") - 1
    hi = np.searchsorted(K, g + W, "right") - 1

    def agrees(oa, oh):
        ok = np.zeros(len(st), bool)
        for k in np.flatnonzero(known & ~np.isnan(oa) & ~np.isnan(oh)):
            a, b = max(lo[k], 0), hi[k]
            cand_a = A[a:b + 1] if b >= a else A[:0]
            cand_h = H[a:b + 1] if b >= a else H[:0]
            hit = np.any((cand_a == oa[k]) & (cand_h == oh[k])) or (lo[k] < 0 and oa[k] == 0 and oh[k] == 0)
            ok[k] = bool(hit)
        return ok

    oa, oh = st.away_score.to_numpy(float), st.home_score.to_numpy(float)
    both = known & ~np.isnan(oa) & ~np.isnan(oh)
    n = int(both.sum())
    direct = agrees(oa, oh)
    swapped_ok = agrees(oh, oa) if n else direct
    share = lambda ok: float(ok[both].mean()) if n else float("nan")
    summary.update(scores_compared=n, score_agreement=round(share(direct), 3))
    if n >= min_compared and share(swapped_ok) > share(direct) + 0.2:
        for a_col, h_col in [("away_score", "home_score"), ("away_timeouts_left", "home_timeouts_left")]:
            st[[a_col, h_col]] = st[[h_col, a_col]].to_numpy()
        oa, oh, direct = oh, oa, swapped_ok
        summary.update(bug_home_first=True, score_agreement=round(share(direct), 3))
    if n >= min_compared and share(direct) < min_agreement:
        summary["warning"] = (f"the bug's score agrees with game {game_id}'s play-by-play in only "
                              f"{share(direct):.0%} of {n} samples: wrong game id? Play-by-play not used.")
        return state.copy(), aligned, _timeout_events(aligned.iloc[:0], fps, hz), summary

    use_pbp = known & ~direct
    st.loc[use_pbp, "away_score"] = pa[use_pbp]
    st.loc[use_pbp, "home_score"] = ph[use_pbp]
    src = st.game_state_source.to_numpy(object)
    src = np.where(known & direct, "bug+pbp", np.where(use_pbp, "pbp", src))
    st["game_state_source"] = src

    # timeouts
    charged = charged_timeouts(pbp).to_numpy()
    p_per, p_clk = pbp.period.to_numpy(), pbp.clock_s.fillna(0).to_numpy()
    i = np.clip(after, 0, None)
    has = known & (after >= 0)
    for side in ("away", "home"):
        c = (charged & (pbp.side == side).to_numpy()).astype(int)
        used = np.cumsum(c)
        st[f"{side}_timeouts_used"] = np.where(known, np.where(after >= 0, used[i], 0), np.nan)
        if season < RULES_2017_SEASON:
            continue
        reg, q4 = np.cumsum(c * (p_per <= 4)), np.cumsum(c * (p_per == 4))
        late = np.cumsum(c * ((p_per == 4) & (p_clk <= 180)))
        inper = pd.Series(c).groupby(p_per).cumsum().to_numpy()
        left = np.full(len(st), np.nan)
        for k in np.flatnonzero(known):
            j = i[k] if has[k] else None
            take = lambda arr: int(arr[j]) if j is not None else 0
            p = int(per[k])
            ot = int(inper[j]) if j is not None and p_per[j] == p else 0
            left[k] = timeouts_left(take(reg), take(q4) if p == 4 else 0, take(late) if p == 4 else 0, ot, p, clk[k] / 10)
        bug = st[f"{side}_timeouts_left"].to_numpy(float)
        both_known = ~np.isnan(bug) & ~np.isnan(left)
        if both_known.sum() >= min_compared:     # the bug's marks against the count (a check on both)
            summary[f"{side}_timeouts_bug_agreement"] = round(float((bug[both_known] == left[both_known]).mean()), 3)
        st[f"{side}_timeouts_left"] = left
    summary["timeouts"] = ("counted from the play-by-play (2017-18 rules)" if season >= RULES_2017_SEASON else
                           "used counts only (timeout rules before 2017-18 are not modelled)")
    tos = aligned[(aligned.action == "timeout") & aligned.sample_start.notna()]
    summary["timeouts_in_video"] = int(len(tos))
    return st, aligned, _timeout_events(tos, fps, hz, charged_timeouts(pbp)), summary


def _timeout_events(tos: pd.DataFrame, fps: float, hz: float, charged: Optional[pd.Series] = None) -> pd.DataFrame:
    """Timeouts as rows of the events table (event "timeout"). cause: the team's tricode for a
    charged timeout, "<tricode> challenge" for a coach's challenge (charged when it failed),
    "<tricode> challenge won" when it overturned the call (not charged), or "official"."""
    rows = []
    for i, r in tos.iterrows():
        text = f"{r.sub_type or ''} {r.description or ''}".lower()
        is_charged = bool(charged[i]) if charged is not None and i in charged.index else True
        if not isinstance(r.team, str) or not r.team or "official" in text or "no timeout" in text:
            cause = "official"
        elif "challenge" in text:
            cause = f"{r.team} challenge" + ("" if is_charged else " won")
        else:
            cause = r.team
        rows.append({"frame": int(round(r.sample_start / hz * fps)), "time_s": round(r.sample_start / hz, 3),
                     "event": "timeout", "team": -1, "player_id": -1, "cause": cause, "made": False, "points": 0,
                     "shot_distance_m": np.nan, "x_m": np.nan, "y_m": np.nan, "confirmed": True,
                     "replay_suspect": False, "pbp_order": r.order})
    return pd.DataFrame(rows)
