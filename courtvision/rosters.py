"""Who can wear which number in this game: the two teams' rosters with jersey numbers.

The two teams always come from the broadcast's score bug (the team codes it shows), not from the
video's title or file name, which can be wrong or name players instead of teams. Rosters, in order:

1. **The game's box score** (pbp.fetch_boxscore, already fetched for the play-by-play when the
   game is known): every player who dressed for that game, with the number worn that night
   (NBA.com's ``jerseyNum``). Used when its two teams are the bug's teams; if they are not, the
   game id is likely wrong and the box score is not used (``notes`` says so).
2. **A roster CSV** (``identity.roster_csv``), e.g. one built from Basketball-Reference team pages:
   one row per player, team and season, with columns for the team (tricode or name), number and
   player name, optionally person_id and either season ("2015-16", or 2016 for the season ending
   then, Basketball-Reference's convention) or start_date / end_date (dated stints, for players
   traded or changing number mid-season). Filtered to the bug's teams and the game's date.
3. **NBA Stats team rosters** (``commonteamroster``) for the bug's teams and the game's season
   (from the game id or the date): the numbers at the end of that season, so a player traded or
   renumbered mid-season can be missing or wrong (``source`` says which was used). When
   stats.nba.com does not answer (Colab), ESPN's season rosters from a GitHub copy (mirror.py).

The box score in 1. also falls back to a GitHub copy: ESPN's roster for that game, with the number
each player wore that night and NBA.com person ids (mirror.box_json).

Without a date the season is unknown and only the box score can help. Without the bug's teams
(SportsMOT clips, a broadcast without a score bug) the box score's teams are used when the game id
was given, otherwise there is no roster: numbers are then still read and still join tracks of one
player (same team and number), but carry no names.

Table: team (tricode) | side (away, home) | number ("0", "00", "23") | person_id | name | source
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .gamestate import NBA_TEAMS, TEAM_ALIASES, parse_team, teams_in_text
from .jerseys import normalize_number

log = logging.getLogger(__name__)

ROSTER_COLUMNS = ["team", "side", "number", "person_id", "name", "source"]
ROSTER_URL = "https://stats.nba.com/stats/commonteamroster?LeagueID=00&Season={season}&TeamID={team_id}"
# NBA.com team ids (stats.nba.com), by current tricode
TEAM_IDS = {"ATL": 1610612737, "BOS": 1610612738, "CLE": 1610612739, "NOP": 1610612740, "CHI": 1610612741,
            "DAL": 1610612742, "DEN": 1610612743, "GSW": 1610612744, "HOU": 1610612745, "LAC": 1610612746,
            "LAL": 1610612747, "MIA": 1610612748, "MIL": 1610612749, "MIN": 1610612750, "BKN": 1610612751,
            "NYK": 1610612752, "ORL": 1610612753, "IND": 1610612754, "PHI": 1610612755, "PHX": 1610612756,
            "POR": 1610612757, "SAC": 1610612758, "SAS": 1610612759, "OKC": 1610612760, "TOR": 1610612761,
            "UTA": 1610612762, "MEM": 1610612763, "WAS": 1610612764, "DET": 1610612765, "CHA": 1610612766}


@dataclass
class Rosters:
    table: pd.DataFrame                              # ROSTER_COLUMNS
    teams: dict = field(default_factory=dict)        # {"away": tricode, "home": tricode}
    source: str = ""
    notes: list = field(default_factory=list)

    def numbers(self, team: Optional[str]) -> list[str]:
        t = self.table if team is None else self.table[self.table.team == team]
        return sorted({n for n in t.number if isinstance(n, str)})

    def side_team(self, side: str) -> Optional[str]:
        return self.teams.get(side)

    def player(self, team: Optional[str], number: Optional[str]) -> Optional[dict]:
        """The roster row of the player wearing number for team, or None (nobody, or two players)."""
        if team is None or number is None:
            return None
        t = self.table[(self.table.team == team) & (self.table.number == number)]
        if len(t.drop_duplicates(["name"])) != 1:
            return None
        return t.iloc[0].to_dict()

    def number_of(self) -> dict[int, tuple[str, str]]:
        """{person id: (team, number)} for the players with an NBA.com id."""
        t = self.table[self.table.person_id.notna()]
        return {int(p): (tm, n) for p, tm, n in zip(t.person_id, t.team, t.number) if isinstance(n, str)}

    def summary(self) -> dict:
        return {"source": self.source, "teams": self.teams, "players": int(len(self.table)),
                "with_number": int(self.table.number.notna().sum()), "notes": list(self.notes)}


def _code(t) -> Optional[str]:
    if not isinstance(t, str) or not t.strip():
        return None
    c = parse_team(t)
    if c:
        return c
    found = teams_in_text(t)
    return found[0] if len(found) == 1 else None


def bug_teams(bug: Optional[dict], home_first: bool = False) -> dict:
    """{"away": tricode, "home": tricode} as the score bug shows them (the most common reading of
    each team field); {} when the bug has no readable team codes."""
    reads = (bug or {}).get("reads")
    if reads is None or not len(reads):
        return {}
    sides = ("b", "a") if home_first else ("a", "b")
    out = {}
    for side, s in zip(("away", "home"), sides):
        col = reads.get(f"team_{s}") if hasattr(reads, "get") else None
        codes = [c for c in (parse_team(t) for t in (col if col is not None else [])) if c]
        if codes:
            out[side] = max(set(codes), key=codes.count)
    if len(out) == 2 and out["away"] == out["home"]:
        return {}
    return out


def same_teams(a: dict, b: dict) -> bool:
    norm = lambda d: {TEAM_ALIASES.get(v, v) for v in d.values() if v}
    return len(norm(a)) == 2 and norm(a) == norm(b)


# --------------------------------------------------------------------------- sources

def from_box(box: Optional[pd.DataFrame], teams: Optional[dict] = None) -> pd.DataFrame:
    """Roster table from a box score (pbp.parse_boxscore): number = jerseyNum."""
    if box is None or not len(box) or "jersey" not in box:
        return pd.DataFrame(columns=ROSTER_COLUMNS)
    side_of = {v: k for k, v in (teams or {}).items()}
    name = lambda r: " ".join(x for x in (r.first_name, r.family_name) if isinstance(x, str) and x) or r.name_i
    rows = [{"team": TEAM_ALIASES.get(r.team, r.team), "side": side_of.get(TEAM_ALIASES.get(r.team, r.team)),
             "number": normalize_number(r.jersey),
             "person_id": int(r.person_id), "name": name(r), "source": "box score"} for r in box.itertuples()]
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS)


def season_of_date(d: dt.date) -> int:
    """First year of the NBA season a date falls in: games from August on belong to the season starting that year."""
    return d.year if d.month >= 8 else d.year - 1


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


_ALIASES = {"team": ["team", "tricode", "team_abbreviation", "abbreviation", "abbr", "tm", "team_code", "team_name"],
            "number": ["number", "jersey", "jersey_number", "jerseynum", "num", "no", "no.", "uniform"],
            "name": ["player", "name", "player_name", "full_name"],
            "person_id": ["person_id", "player_id", "personid", "nba_id"],
            "season": ["season", "year", "season_year"],
            "start_date": ["start_date", "from", "start", "from_date", "valid_from"],
            "end_date": ["end_date", "to", "end", "to_date", "valid_to"]}


def _season_start(v) -> Optional[int]:
    """"2015-16" -> 2015; 2016 (a season named by the year it ends, Basketball-Reference) -> 2015."""
    s = str(v).strip()
    m = re.fullmatch(r"(\d{4})\s*[-/]\s*(\d{2}|\d{4})", s)
    if m:
        return int(m[1])
    m = re.fullmatch(r"(\d{4})(\.0+)?", s)
    return int(m[1]) - 1 if m else None


def from_csv(path, teams: dict, date: Optional[dt.date] = None, season: Optional[int] = None) -> tuple[pd.DataFrame, str]:
    """(roster table, note) from a roster CSV, for the two teams on the date (or in the season)."""
    raw = pd.read_csv(path, dtype=str)
    low = {c.lower().strip(): c for c in raw.columns}
    col = {k: next((low[a] for a in al if a in low), None) for k, al in _ALIASES.items()}
    if not col["team"] or not col["number"] or not col["name"]:
        return pd.DataFrame(columns=ROSTER_COLUMNS), f"{Path(path).name}: needs team, number and player columns " \
                                                     f"(found {list(raw.columns)})"
    df = pd.DataFrame({"team": raw[col["team"]].map(_code), "number": raw[col["number"]].map(normalize_number),
                       "name": raw[col["name"]].astype(str).str.strip()})
    df["person_id"] = pd.to_numeric(raw[col["person_id"]], errors="coerce") if col["person_id"] else np.nan
    want = {TEAM_ALIASES.get(t, t) for t in teams.values() if t}
    df = df[df.team.isin(want)]
    keep = pd.Series(True, index=df.index)
    note = "all rows of the two teams (no date or season to filter by)"
    if col["start_date"] and date is not None:
        start = pd.to_datetime(raw.loc[df.index, col["start_date"]], errors="coerce")
        end = pd.to_datetime(raw.loc[df.index, col["end_date"]], errors="coerce") if col["end_date"] else pd.NaT
        ts = pd.Timestamp(date)
        keep = (start.isna() | (start <= ts)) & (pd.Series(end, index=df.index).isna() | (pd.Series(end, index=df.index) >= ts))
        note = f"stints covering {date}"
    elif col["season"] and (season is not None or date is not None):
        s0 = season if season is not None else season_of_date(date)
        keep = raw.loc[df.index, col["season"]].map(_season_start) == s0
        note = f"season {season_label(s0)}"
    df = df[keep]
    side_of = {v: k for k, v in teams.items()}
    df = df.assign(side=df.team.map(side_of), source=f"roster file {Path(path).name}")
    return df[ROSTER_COLUMNS].reset_index(drop=True), note


def parse_team_roster(js: dict, team: str) -> pd.DataFrame:
    """Roster table from an NBA Stats commonteamroster answer."""
    rs = {r["name"]: r for r in js.get("resultSets", [])}.get("CommonTeamRoster")
    if rs is None:
        return pd.DataFrame(columns=ROSTER_COLUMNS)
    rows = []
    for row in rs["rowSet"]:
        r = dict(zip(rs["headers"], row))
        rows.append({"team": team, "side": None, "number": normalize_number(r.get("NUM")),
                     "person_id": pd.to_numeric(r.get("PLAYER_ID"), errors="coerce"),
                     "name": str(r.get("PLAYER") or "").strip(), "source": "NBA Stats season roster"})
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS)


def fetch_team_roster(team: str, season: int, cache_dir=None, timeout: Optional[float] = None
                      ) -> tuple[Optional[pd.DataFrame], str]:
    """(roster, source) or (None, why) for a team (tricode) and season (its first year): NBA Stats,
    else the GitHub copy of ESPN's season rosters with NBA.com ids (mirror.py). Cached."""
    from . import mirror
    from .pbp import TIMEOUT, _get
    team = TEAM_ALIASES.get(team, team)
    tid = TEAM_IDS.get(team)
    if tid is None:
        return None, f"no NBA.com team id for {team}"
    name = f"roster_{team}_{season}.json"
    cache = Path(cache_dir) / name if cache_dir else None
    if cache is not None and cache.exists():
        return parse_team_roster(json.loads(cache.read_text()), team), "cache"
    try:
        js = _get(ROSTER_URL.format(season=season_label(season), team_id=tid), timeout or TIMEOUT)
        df = parse_team_roster(js, team)
        if not len(df):
            raise ValueError("no players")
    except Exception as e:  # noqa: BLE001 - blocked, slow or refused: try the copy
        why = f"NBA Stats commonteamroster: {type(e).__name__} {e}"[:200]
        try:
            df = mirror.season_roster(team, season, cache_dir)
        except Exception as e2:  # noqa: BLE001
            return None, f"{why}; season roster copy: {type(e2).__name__} {e2}"[:400]
        if not len(df):
            return None, f"{why}; season roster copy: no players"
        return df, "season roster copy (ESPN, GitHub)"
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(js))
    return df, "NBA Stats commonteamroster"


def game_roster_copy(game_id: str, teams: dict, cache_dir=None) -> tuple[Optional[pd.DataFrame], str]:
    """(roster table, "") from ESPN's roster for this game (mirror.box_json), or (None, why): for
    when NBA.com's box score came without numbers. Only used when its teams are the bug's."""
    from . import mirror
    from .pbp import parse_boxscore
    try:
        box = parse_boxscore(mirror.box_json(game_id, cache_dir))
    except Exception as e:  # noqa: BLE001 - no copy: season rosters next
        return None, f"{type(e).__name__} {e}"[:200]
    codes = [t for t in pd.unique(box.team) if isinstance(t, str)]
    if not same_teams(teams, dict(enumerate(codes))):
        return None, f"its teams ({'/'.join(codes)}) are not the bug's"
    t = from_box(box, teams)
    return (t, "") if t.number.notna().any() else (None, "no numbers")


# --------------------------------------------------------------------------- all of it

def game_rosters(bug_sides: dict, box: Optional[pd.DataFrame], game_id: Optional[str] = None,
                 date: Optional[dt.date] = None, roster_csv=None, season_rosters: bool = True, cache_dir=None,
                 game_id_given: bool = False, box_teams: Optional[dict] = None) -> Optional[Rosters]:
    """The rosters for this game (module docstring). bug_sides: bug_teams(); box: the box score's
    players (pbp.fetch_boxscore) or None; game_id_given: the id was set by hand (so its teams are
    trusted when the bug shows none); box_teams: that game's {"away", "home"} (the play-by-play's)."""
    from .pbp import season_of
    notes = []
    empty = pd.DataFrame(columns=ROSTER_COLUMNS)
    has_box = box is not None and len(box) > 0
    teams = dict(bug_sides)
    if has_box:
        codes = [t for t in pd.unique(box.team) if isinstance(t, str)]
        if teams and not same_teams(teams, dict(enumerate(codes))):
            notes.append(f"the box score's teams ({'/'.join(codes)}) are not the teams on the score bug "
                         f"({teams.get('away')}/{teams.get('home')}): wrong game id? Its numbers are not used")
            has_box = False
    if not teams:
        if has_box and game_id_given:
            notes.append("no team codes read on the score bug: teams from the box score of the game id that was set")
            teams = {k: TEAM_ALIASES.get(v, v) for k, v in (box_teams or {}).items() if k in ("away", "home") and v}
        else:
            notes.append("no team codes read on the score bug: no roster (numbers still join tracks, without names)")
            return Rosters(empty, {}, "none", notes)
    if has_box:
        t = from_box(box, teams)      # side is empty when the teams came from the box score alone
        if t.number.notna().any():
            return Rosters(t, teams, "box score", notes)
        notes.append("the box score has no jersey numbers (NBA Stats v2 format)")
        if not teams:
            return Rosters(empty, {}, "none", notes)
        if game_id:            # the numbers worn that night, from ESPN's roster for the game (mirror.py)
            t, why = game_roster_copy(game_id, teams, cache_dir)
            if t is not None:
                notes.append("numbers from ESPN's roster for this game (GitHub copy)")
                return Rosters(t, teams, "game roster copy (ESPN, GitHub)", notes)
            notes.append(f"game roster copy: {why}")
    season = season_of(game_id) if game_id else (season_of_date(date) if date else None)
    if roster_csv:
        t, how = from_csv(roster_csv, teams, date, season)
        if len(t):
            return Rosters(t, teams, f"roster file {Path(roster_csv).name} ({how})", notes)
        notes.append(f"roster file {Path(roster_csv).name}: no rows for {'/'.join(teams.values())} ({how})")
    if season_rosters and season is not None:
        parts, srcs = [], []
        for side, team in teams.items():
            t, src = fetch_team_roster(team, season, cache_dir)
            if t is None:
                notes.append(f"{team} {season_label(season)} roster: {src}")
                continue
            parts.append(t.assign(side=side))
            srcs.append(src)
        if parts:
            what = ("NBA Stats season rosters" if all(s in ("NBA Stats commonteamroster", "cache") for s in srcs)
                    else "season rosters (" + ", ".join(dict.fromkeys(srcs)) + ")")
            return Rosters(pd.concat(parts, ignore_index=True)[ROSTER_COLUMNS], teams,
                           f"{what} {season_label(season)} (numbers at the season's end)", notes)
    elif season is None:
        notes.append("no game date or game id: the season, and so the rosters, are unknown")
    return Rosters(pd.DataFrame(columns=ROSTER_COLUMNS), teams, "none", notes)
