"""The game's official play-by-play from NBA.com, placed in the video by the game clock.

Sources, both the NBA's own data, tried in order:

1. NBA.com live data feed, ``https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_<id>.json``
   (the feed behind NBA.com game pages; a CDN, so it usually answers from Colab; recent seasons).
2. NBA Stats, ``https://stats.nba.com/stats/playbyplayv3?GameID=<id>`` (every season since
   1996-97; the endpoint the ``nba_api`` package wraps; slow or blocked from some cloud machines).

Or a JSON file saved from either (``pbp_file``), when neither answers. The game id is the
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
                  "Chrome/131.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip", "Referer": "https://www.nba.com/", "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
}
PBP_COLUMNS = ["order", "period", "clock_s", "team", "side", "action", "sub_type", "made", "points",
               "score_away", "score_home", "player", "description"]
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


_DOWN: set[str] = set()   # hosts that did not answer this session: not asked again


def _fetch(url: str, timeout: float, headers: Optional[dict] = None) -> bytes:
    host = urllib.parse.urlsplit(url).netloc
    if host in _DOWN:
        raise ConnectionError(f"{host} did not answer earlier")
    req = urllib.request.Request(url, headers=headers or HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            if r.headers.get("Content-Encoding", "") == "gzip" or data[:2] == b"\x1f\x8b":
                data = gzip.decompress(data)
    except urllib.error.HTTPError:
        raise                      # the host answers (a missing game, a refused request): ask again later
    except (urllib.error.URLError, TimeoutError, OSError):
        _DOWN.add(host)            # blocked or timing out: skip this host for the rest of the run
        raise
    return data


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


def games_on(date: dt.date, timeout: float = 20) -> list[dict]:
    """[{game_id, away, home}] of every NBA game on a date: the NBA Stats scoreboard, then NBA.com's
    games page for the date (its game addresses hold the ids), then the current season's schedule."""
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


def find_game_id(date: dt.date, teams: list[str], timeout: float = 20) -> Optional[str]:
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
                    timeout: float = 20) -> tuple[Optional[str], str]:
    """(game id, how it was found). In order: the setting (an id or NBA.com game address), an id
    in the file name, or the date in the file name plus the teams (from the bug or the name)
    looked up on the NBA's scoreboard."""
    gid = parse_game_id(setting)
    if gid:
        return gid, "setting"
    gid = parse_game_id(video_name)
    if gid:
        return gid, "file name"
    date = date_in_text(video_name)
    teams = [t for t in (bug_teams or []) if t] or teams_in_text(video_name)
    if date and len(teams) >= 2:
        gid = find_game_id(date, teams[:2], timeout)
        if gid:
            return gid, f"scoreboard {date} {'/'.join(teams[:2])}"
        return None, f"no game found for {'/'.join(teams[:2])} on {date} (or the scoreboard did not answer)"
    return None, "no game id: set game_state.game_id (the number at the end of the game's NBA.com address)"


# --------------------------------------------------------------------------- fetch and normalise

def fetch(game_id: str, cache_dir: Optional[str | Path] = None, timeout: float = 30,
          pbp_file: Optional[str | Path] = None) -> tuple[Optional[pd.DataFrame], str]:
    """(normalised play-by-play, source) or (None, reason). The raw JSON is kept in cache_dir so
    a re-run does not fetch again."""
    if pbp_file:
        return normalize(json.loads(Path(pbp_file).read_text())), f"file {Path(pbp_file).name}"
    cache = Path(cache_dir) / f"pbp_{game_id}.json" if cache_dir else None
    if cache is not None and cache.exists():
        js = json.loads(cache.read_text())
        return normalize(js), js.get("_source", "cache")
    errors = []
    for name, url in [("NBA.com live data", LIVE_URL), ("NBA Stats playbyplayv3", STATS_URL)]:
        try:
            js = _get(url.format(game_id=game_id), timeout)
            df = normalize(js)
            if not len(df):
                raise ValueError("no actions")
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({**js, "_source": name}))
            return df, name
        except Exception as e:  # noqa: BLE001 - try the next source
            errors.append(f"{name}: {type(e).__name__} {e}"[:200])
    return None, "; ".join(errors)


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


def normalize(js: dict) -> pd.DataFrame:
    """One table from either source (live data feed or playbyplayv3)."""
    actions = (js.get("game") or {}).get("actions") or []
    rows = []
    for i, a in enumerate(actions):
        raw = str(a.get("actionType") or "")
        key = raw.lower().replace(" ", "").replace("_", "")
        action = _ACTIONS.get(key, key or "other")
        desc = str(a.get("description") or "")
        result = str(a.get("shotResult") or "").lower()
        made = None
        if action in ("shot", "free_throw"):
            if result in ("made", "missed"):
                made = result == "made"
            elif key in ("madeshot", "missedshot"):
                made = key == "madeshot"
            else:
                made = not desc.upper().startswith("MISS")
        points = 0
        if made:
            points = 1 if action == "free_throw" else (
                3 if key == "3pt" or str(a.get("shotValue")) == "3" or "3PT" in desc.upper() else 2)
        sub = " ".join(str(a.get(k) or "") for k in ("subType", "descriptor")).strip()
        rows.append({
            "order": a.get("orderNumber") or a.get("actionNumber") or i, "period": int(a.get("period") or 0),
            "clock_s": _clock_s(a.get("clock")), "team": a.get("teamTricode") or None,
            "location": a.get("location") or None, "action": action, "sub_type": sub, "made": made,
            "points": points, "score_away": pd.to_numeric(a.get("scoreAway"), errors="coerce"),
            "score_home": pd.to_numeric(a.get("scoreHome"), errors="coerce"),
            "player": a.get("playerNameI") or a.get("playerName") or None, "description": desc})
    if not rows:
        return pd.DataFrame(columns=PBP_COLUMNS)
    df = pd.DataFrame(rows)
    df["_i"] = np.arange(len(df))
    df = df.sort_values(["period", "_i"], kind="stable").reset_index(drop=True)
    df[["score_away", "score_home"]] = df[["score_away", "score_home"]].ffill().fillna(0)
    sides = home_away(df)
    df["side"] = df.team.map(lambda t: sides.get(t))
    df.attrs["teams"] = {v: k for k, v in sides.items()}
    return df[PBP_COLUMNS]


def home_away(df: pd.DataFrame) -> dict[str, str]:
    """{tricode: "home" | "away"}: whichever score went up when the team scored (the location
    field as a fallback)."""
    votes: dict[str, list[str]] = {}
    d_home = df.score_home.diff().fillna(df.score_home)
    d_away = df.score_away.diff().fillna(df.score_away)
    for t, dh, da, p in zip(df.team, d_home, d_away, df.points):
        if t and p:
            if dh > 0 and da == 0:
                votes.setdefault(t, []).append("home")
            elif da > 0 and dh == 0:
                votes.setdefault(t, []).append("away")
    if "location" in df:
        for t, loc in zip(df.team, df.location):
            if t and loc in ("h", "v"):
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
                     "replay_suspect": False})
    return pd.DataFrame(rows)
