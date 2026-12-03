"""Public copies on GitHub of the NBA's play-by-play and of each game's rosters, for when NBA.com
does not answer. stats.nba.com blocks or stalls requests from cloud machines such as Colab, and
cdn.nba.com's live data only holds recent seasons, so an older game run in Colab otherwise gets no
play-by-play, box score or rosters. GitHub answers from Colab.

* **Play-by-play**: https://github.com/shufinskiy/nba_data, NBA Stats ``playbyplayv3`` for every
  game since 1996-97 in one archive per season (regular season, playoffs). The same rows and
  NBA.com person ids that stats.nba.com gives (without ``shotValue``, which ``pbp.normalize`` reads
  from the description).
* **Each game's players**: https://github.com/sportsdataverse/hoopR-nba-data, ESPN's game rosters
  (the number each player wore in that game, starters, who did not play) and its crosswalks from
  ESPN to NBA.com game, team and player ids. Turned into a live-data box score, so
  ``pbp.parse_boxscore`` reads it like NBA.com's.
* **Season rosters** and **game ids by date and teams** come from the same crosswalks.

Season files are downloaded once and kept in ``<cache_dir>/nba_mirror/`` (one file serves every
game of that season); a game's own rows are then cached by pbp.py like NBA.com's answers.
"""
from __future__ import annotations

import datetime as dt
import io
import logging
import tarfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PBP_URL = "https://raw.githubusercontent.com/shufinskiy/nba_data/main/datasets/{name}.tar.xz"
HOOPR_URL = "https://raw.githubusercontent.com/sportsdataverse/hoopR-nba-data/main/nba/{path}"
PBP_SOURCE = "NBA Stats playbyplayv3, GitHub copy (shufinskiy/nba_data)"
BOX_SOURCE = "ESPN game rosters, GitHub copy (sportsdataverse/hoopR-nba-data)"
TIMEOUT = 120          # a regular season's play-by-play is about 8 MB
_MEMO: dict[str, object] = {}


def _download(url: str, cache_dir=None, timeout: float = TIMEOUT) -> bytes:
    """The file's bytes, kept in cache_dir/nba_mirror/ when given (written whole, then renamed, so
    a run cut short never leaves half a file)."""
    from .pbp import _fetch
    name = url.rsplit("/", 1)[-1]
    path = Path(cache_dir) / "nba_mirror" / name if cache_dir else None
    if path is not None and path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    data = _fetch(url, timeout, {"User-Agent": "courtvision", "Accept-Encoding": "identity"})
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            part.replace(path)
        except OSError as e:          # a full or read-only drive: use it without keeping it
            log.info("mirror file not kept: %s", e)
    return data


def _parquet(path: str, cache_dir=None) -> pd.DataFrame:
    key = f"hoopr:{path}"
    if key not in _MEMO:
        _MEMO[key] = pd.read_parquet(io.BytesIO(_download(HOOPR_URL.format(path=path), cache_dir)))
    return _MEMO[key]  # type: ignore[return-value]


def _season_end(game_id: str) -> int:
    """hoopR names a season by the year it ends (2016 = 2015-16); NBA ids hold the year it starts."""
    from .pbp import season_of
    return season_of(game_id) + 1


def _kinds(game_id: str) -> list[str]:
    """Archive name prefixes to look in: playoffs (4) and play-in (5) games, then regular season."""
    return ["po_", ""] if game_id[2] in "45" else ["", "po_"]


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


# --------------------------------------------------------------------------- play-by-play

def season_pbp(game_id: str, kind: str, cache_dir=None) -> pd.DataFrame:
    """Every playbyplayv3 row of one season archive (kind "po_" playoffs, "" regular season)."""
    from .pbp import season_of
    name = f"nbastatsv3_{kind}{season_of(game_id)}"
    key = f"pbp:{name}"
    if key not in _MEMO:
        for k in [k for k in _MEMO if k.startswith("pbp:")]:
            del _MEMO[k]                # a season's rows are large: keep one archive at a time
        with tarfile.open(fileobj=io.BytesIO(_download(PBP_URL.format(name=name), cache_dir)), mode="r:xz") as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith(".csv"))
            _MEMO[key] = pd.read_csv(tar.extractfile(member), low_memory=False)
    return _MEMO[key]  # type: ignore[return-value]


def pbp_json(game_id: str, cache_dir=None) -> dict:
    """The game's play-by-play in the playbyplayv3 answer's shape ({"game": {"gameId", "actions"}})."""
    errors = []
    for kind in _kinds(game_id):
        try:
            df = season_pbp(game_id, kind, cache_dir)
        except Exception as e:  # noqa: BLE001 - try the other archive
            errors.append(f"{kind or 'regular '}archive: {type(e).__name__} {e}"[:160])
            continue
        rows = df[pd.to_numeric(df["gameId"], errors="coerce") == int(game_id)]
        if len(rows):
            if "actionNumber" in rows:
                rows = rows.sort_values("actionNumber", kind="stable")
            actions = [{k: _clean(v) for k, v in r.items()} for r in rows.to_dict("records")]
            _team_actions(actions)
            return {"game": {"gameId": game_id, "actions": actions}}
        errors.append(f"{kind or 'regular '}archive: no rows for {game_id}")
    raise LookupError("; ".join(errors))


def _team_actions(actions: list[dict]) -> None:
    """In the copy, a team's own actions (team rebounds and turnovers, timeouts) have teamId 0, no
    tricode and the team's id as personId; NBA.com gives them the team. Put it back."""
    from .rosters import TEAM_IDS
    code = {v: k for k, v in TEAM_IDS.items()}
    for a in actions:                     # this game's own tricodes first (older names: NJN, SEA...)
        if a.get("teamId") and a.get("teamTricode"):
            code[int(a["teamId"])] = a["teamTricode"]
    for a in actions:
        pid = a.get("personId")
        if not a.get("teamTricode") and isinstance(pid, int) and 1610612700 <= pid <= 1610612799:
            a["teamId"], a["teamTricode"] = pid, code.get(pid)


# --------------------------------------------------------------------------- ids

def _schedule(season_end: int, cache_dir=None) -> pd.DataFrame:
    return _parquet(f"crosswalk/parquet/nba_schedule_crosswalk_{season_end}.parquet", cache_dir)


def _team_codes(sched: pd.DataFrame) -> dict[int, str]:
    """ESPN team id -> NBA.com tricode, from the schedule crosswalk's pairs of team ids."""
    from .rosters import TEAM_IDS
    code = {v: k for k, v in TEAM_IDS.items()}
    out = {}
    for side in ("home", "away"):
        pairs = sched[[f"{side}_espn_team_id", f"nba_{side}_team_id"]].dropna()
        for espn, nba in pairs.itertuples(index=False):
            c = code.get(int(float(nba)))
            if c:
                out[int(float(espn))] = c
    return out


def game_row(game_id: str, cache_dir=None) -> pd.Series:
    sched = _schedule(_season_end(game_id), cache_dir)
    hit = sched[sched.nba_game_id.astype(str).str.zfill(10) == game_id]
    if not len(hit):
        raise LookupError(f"game {game_id} is not in the ESPN-NBA schedule crosswalk")
    return hit.iloc[0]


def games_on(date: dt.date, cache_dir=None) -> list[dict]:
    """[{game_id, away, home}] of every game on a date, from the schedule crosswalk (the season
    ending that year or the next: the 2020 bubble ran to October)."""
    out = []
    for season_end in sorted({date.year, date.year + 1}):
        try:
            sched = _schedule(season_end, cache_dir)
        except Exception as e:  # noqa: BLE001 - a season not published yet
            log.info("schedule crosswalk %d: %s", season_end, e)
            continue
        codes = _team_codes(sched)
        day = sched[pd.to_datetime(sched.game_date, errors="coerce").dt.date == date]
        for r in day.itertuples():
            gid = str(r.nba_game_id or "").split(".")[0].zfill(10)
            away, home = codes.get(int(r.away_espn_team_id)), codes.get(int(r.home_espn_team_id))
            if gid.strip("0") and away and home:
                out.append({"game_id": gid, "away": away, "home": home})
    return out


# --------------------------------------------------------------------------- players

def _players(season_end: int, cache_dir=None) -> pd.DataFrame:
    return _parquet(f"crosswalk/parquet/nba_player_crosswalk_{season_end}.parquet", cache_dir)


def _nba_id(players: pd.DataFrame, espn_id) -> Optional[int]:
    hit = players.nba_player_id[players.espn_athlete_id.astype(str) == str(espn_id)].dropna()
    for v in hit:
        try:
            return int(float(v))
        except ValueError:
            continue
    return None


def box_json(game_id: str, cache_dir=None) -> dict:
    """The game's players as an NBA.com live-data box score ({"game": {"awayTeam", "homeTeam"}}),
    with NBA.com person ids and the number each wore that night. Minutes are not in it (0 for
    players who did not play)."""
    season_end = _season_end(game_id)
    row = game_row(game_id, cache_dir)
    codes = _team_codes(_schedule(season_end, cache_dir))
    gr = _parquet(f"game_rosters/parquet/game_rosters_{season_end}.parquet", cache_dir)
    gr = gr[gr.game_id.astype(str) == str(row.espn_game_id)]
    if not len(gr):
        raise LookupError(f"no ESPN game roster for game {game_id} (ESPN {row.espn_game_id})")
    players = _players(season_end, cache_dir)
    game, missing = {"gameId": game_id}, []
    for side in ("away", "home"):
        espn_team = int(row[f"{side}_espn_team_id"])
        team = {"teamTricode": codes.get(espn_team), "players": []}
        for p in gr[gr.team_id.astype(int) == espn_team].itertuples():
            pid = _nba_id(players, p.athlete_id)
            if pid is None:
                missing.append(str(p.athlete_display_name))
                continue
            dnp = bool(p.did_not_play) if not pd.isna(p.did_not_play) else False
            jersey = _clean(p.athlete_jersey)
            full = str(_clean(p.athlete_display_name) or "")
            first = _clean(getattr(p, "athlete_first_name", None)) or (full.split(" ", 1)[0] if " " in full else None)
            family = _clean(getattr(p, "athlete_last_name", None)) or (full.split(" ", 1)[1] if " " in full else full or None)
            team["players"].append({
                "personId": pid, "firstName": first, "familyName": family,
                "nameI": _clean(p.athlete_short_name),
                "jerseyNum": str(int(float(jersey))) if isinstance(jersey, float) else jersey,
                "starter": "1" if bool(p.starter) else "0",
                "statistics": {"minutes": "PT00M00.00S" if dnp else ""}})
        game[f"{side}Team"] = team
    if missing:
        log.info("box score copy: no NBA.com id for %s", ", ".join(missing))
    return {"game": game}


def season_roster(team: str, season_start: int, cache_dir=None) -> pd.DataFrame:
    """A team's season roster (rosters.ROSTER_COLUMNS, side empty) from the player crosswalk: the
    number ESPN lists for each player with that team that season."""
    from .jerseys import normalize_number
    from .rosters import ROSTER_COLUMNS
    season_end = season_start + 1
    codes = _team_codes(_schedule(season_end, cache_dir))
    espn = [k for k, v in codes.items() if v == team]
    players = _players(season_end, cache_dir)
    players = players[players.espn_team_id.isin(espn) & players.nba_player_id.notna()]
    rows = []
    for p in players.itertuples():
        jersey = _clean(p.espn_jersey)
        rows.append({"team": team, "side": None,
                     "number": normalize_number(str(int(float(jersey))) if isinstance(jersey, float) else jersey),
                     "person_id": int(float(p.nba_player_id)),
                     "name": _clean(p.nba_player_name) or _clean(p.espn_full_name), "source": "season roster copy"})
    return pd.DataFrame(rows, columns=ROSTER_COLUMNS)
