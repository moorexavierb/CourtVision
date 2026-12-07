"""Run the pipeline over every full game in a folder: one Excel workbook per game, a marked-up
video for a few of them, and nothing lost when Colab disconnects.

    games = batch.find_games(folder)                     # full-length videos only (clips are skipped)
    table = batch.prepare(games, out_root, n_videos=3)   # titles, dates, teams, NBA.com game ids -> games.csv
    batch.run_all(table, cfg, out_root)                  # resumable: finished games are skipped

Layout of out_root (e.g. MyDrive/courtvision/output/classic_playoffs):

    games.csv                 one row per game: title, date, teams, NBA.com game id, status, files
    <game>.xlsx               one workbook per game (excel.py), named after the game: "2016-06-19 CLE vs GSW"
    <game>.mp4                the marked-up video, for the games picked for one
    data/<game>/              everything else the pipeline writes (tracking.parquet, tracking_wide.csv, ...)

Which game a video is: from ``_games.json`` next to the videos (written by the downloader), else
the video's YouTube title (matched to the NBA Classic Games playlist through the file name), else
the file name. The NBA.com game id is then looked up from the date and the two teams (NBA Stats
scoreboard), so the official play-by-play is used. Any value can be corrected by hand in
games.csv (title, date, game_id: paste the game's nba.com address) and is kept on the next run.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import logging
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from .gamestate import NBA_TEAMS, TEAM_ALIASES

log = logging.getLogger(__name__)

VIDEO_EXT = (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi")
PLAYLIST = "https://www.youtube.com/playlist?list=PLlVlyGVtvuVniS7jx4DyESaKRUANIzyhE"   # NBA Classic Games
COLUMNS = ["file", "title", "date", "teams", "game_id", "game_id_source", "label", "marked_up_video",
           "status", "minutes", "excel", "video", "official", "error"]


# --------------------------------------------------------------------------- which videos

def video_minutes(path: Path) -> Optional[float]:
    """Length in minutes from the container (no decoding), or None if it can't be opened."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return n / fps / 60 if fps > 0 else None
    finally:
        cap.release()


def find_games(folder: str | Path, min_minutes: float = 30.0) -> list[Path]:
    """Full-game videos in a folder (not its subfolders), by file name. Anything shorter than
    min_minutes (a test clip, a highlight), a download still in progress (.part) or a marked-up
    video this pipeline wrote (_tracked) is skipped, with a note in the log."""
    folder = Path(folder)
    out = []
    for p in sorted(folder.iterdir()) if folder.is_dir() else []:
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXT or p.name.startswith("."):
            continue
        if p.stem.endswith("_tracked") or ".part" in p.name or p.name.endswith(".ytdl"):
            log.info("skipped %s (not a source video)", p.name)
            continue
        m = video_minutes(p)
        if m is None:
            log.warning("skipped %s: can't be opened (still downloading or broken?)", p.name)
            continue
        if m < min_minutes:
            log.info("skipped %s: %.1f min, shorter than a game (min_minutes=%s)", p.name, m, min_minutes)
            continue
        out.append(p)
    return out


# --------------------------------------------------------------------------- which game

def slug(s: str) -> str:
    """The downloader's file-name form of a title (fetch_classic_playoffs.py)."""
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:70]


def teams_in_order(text: str) -> list[str]:
    """NBA.com tricodes named in a title or file name, in the order they appear
    ("Cavaliers vs Warriors Game 7" -> ["CLE", "GSW"])."""
    found = []
    names = {w: code for code, ns in NBA_TEAMS.items() for w in ns.split()}
    for w in re.findall(r"[A-Za-z0-9]+", str(text)):
        # team names in any case; three-letter codes only in capitals ("was", "min" are words)
        code = names.get(w.lower())
        if code is None and w.isupper():
            code = w if w in NBA_TEAMS else TEAM_ALIASES.get(w)
        if code and code in NBA_TEAMS and code not in found:
            found.append(code)
    return found


_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def date_from_text(text: str) -> Optional[dt.date]:
    """A game date in a title or file name (pbp.date_in_text); else a month and day whose year was
    cut off (the downloader shortens names to 70 characters: "..._2016_nba_finals_june_19_")
    with the one year named elsewhere in it."""
    from .pbp import date_in_text
    d = date_in_text(text)
    if d is not None:
        return d
    t = str(text).lower()
    years = set(re.findall(r"(?<!\d)(20\d{2})(?!\d)", t))
    m = re.search(r"(?<![a-z])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[-_. ]+([0-3]?\d)(?!\d)", t)
    if m and len(years) == 1:
        try:
            return dt.date(int(years.pop()), _MONTHS.index(m[1]) + 1, int(m[2]))
        except ValueError:
            return None
    return None


def youtube_titles(folder: Path, files: list[Path], playlist: str = PLAYLIST, timeout: float = 120) -> dict:
    """{file name: {"title", "youtube_id", "date", "description"}} for videos the downloader named
    after a title in the playlist ("01_<title as a slug>.mp4"). Needs yt-dlp (pip install yt-dlp)
    and YouTube. Titles often name players, not teams ("Walk-Off Winner By LBJ"), and many have no
    date: then the date comes from the downloader's cache (_playlist_dates.json) and the video's
    description is read (it names the teams, often the date). {} when anything fails."""
    try:
        r = subprocess.run([sys.executable, "-m", "yt_dlp", "--flat-playlist", "-J", playlist],
                           capture_output=True, text=True, timeout=timeout)
        entries = json.loads(r.stdout)["entries"] if r.returncode == 0 else []
    except Exception as e:  # noqa: BLE001 - no yt-dlp or no network: fall back to the file names
        log.info("YouTube playlist not read: %s", e)
        return {}
    by_slug = {slug(e.get("title") or ""): e for e in entries if e.get("title")}
    try:
        dates = json.loads((folder / "_playlist_dates.json").read_text())
    except Exception:  # noqa: BLE001
        dates = {}
    out = {}
    for p in files:
        key = re.sub(r"^\d+_", "", p.stem)
        e = by_slug.get(key) or next((v for k, v in by_slug.items() if k and (k.startswith(key) or key.startswith(k))), None)
        if e is None:
            continue
        title = e["title"]
        cached = dates.get(e["id"]) or {}
        d = date_from_text(title)
        if d is None and cached.get("date"):
            d = dt.date.fromisoformat(cached["date"])
        desc = cached.get("description") or ""
        if (d is None or len(teams_in_order(title)) < 2) and not desc:
            try:
                m = subprocess.run([sys.executable, "-m", "yt_dlp", "-J", "--skip-download", f"https://youtu.be/{e['id']}"],
                                   capture_output=True, text=True, timeout=timeout)
                desc = json.loads(m.stdout).get("description", "") if m.returncode == 0 else ""
            except Exception:  # noqa: BLE001
                desc = ""
        if d is None and desc:
            d = date_from_text(desc)
        out[p.name] = {"title": title, "youtube_id": e["id"], "date": d.isoformat() if d else None,
                       "description": desc[:2000]}
    return out


def game_teams(*texts: str) -> list[str]:
    """The first two teams named in the first text that names two (title, then description)."""
    for t in texts:
        codes = list(dict.fromkeys(teams_in_order(t or "")))
        if len(codes) >= 2:
            return codes[:2]
    return []


def scoreboard_reachable(timeout: float = 20) -> bool:
    """Whether a game-id source answers from this machine (NBA Stats does not answer some cloud
    machines; NBA.com's games page and a GitHub copy of the schedule are the next sources), so a
    blocked lookup costs one wait, not one per game."""
    from . import pbp
    try:
        if pbp.games_on(dt.date(2016, 6, 19), timeout):
            return True
    except Exception as e:  # noqa: BLE001
        log.info("game-id sources: %s", e)
    log.warning("Neither NBA.com nor the GitHub copy of the schedule answered: game ids can't be looked up automatically")
    return False


def nba_games_page(date: str) -> str:
    """NBA.com's page of the games on a date: each game links to its address with the game id."""
    return f"https://www.nba.com/games?date={date}"


def safe_name(s: str) -> str:
    """A file name that works on Windows, Mac and Drive."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(s)).strip(" .")
    return re.sub(r"\s+", " ", s)[:120] or "game"


@dataclass
class Game:
    file: str
    title: str = ""
    date: Optional[str] = None
    teams: str = ""                 # "CLE GSW", in title order
    game_id: Optional[str] = None
    game_id_source: str = ""
    label: str = ""                 # name of the workbook, video and data folder
    marked_up_video: bool = False
    status: str = "to do"
    minutes: Optional[float] = None
    excel: str = ""
    video: str = ""
    official: str = ""              # how the tracking compares with the official play-by-play (official_check)
    error: str = ""
    path: Optional[Path] = field(default=None, repr=False)

    def info(self) -> dict:
        d = asdict(self)
        d.pop("path")
        return d


def _label(g: Game) -> str:
    codes = g.teams.split()
    if g.date and len(codes) >= 2:
        return f"{g.date} {codes[0]} vs {codes[1]}"
    return safe_name(g.title or Path(g.file).stem)


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() in ("", "nan", "None", "<NA>")


def prepare(videos: list[Path], out_root: str | Path, n_videos: int = 3, seed: Optional[int] = None,
            youtube: bool = True, lookup_ids: bool = True, timeout: float = 20) -> list[Game]:
    """One Game per video: title, date and teams; the NBA.com game id (looked up once); the games
    picked for a marked-up video (n_videos at random, kept from the first run on); progress so far.
    Values already in out_root/games.csv win, so a game id or title corrected there by hand stays."""
    from .pbp import find_game_id, parse_game_id
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    csv = out_root / "games.csv"
    old = {}
    if csv.exists():
        prev = pd.read_csv(csv, dtype=str, keep_default_na=False)
        old = {r["file"]: r for r in prev.to_dict("records")}
    folder = videos[0].parent if videos else out_root
    manifest = {}
    try:
        manifest = json.loads((folder / "_games.json").read_text())
    except Exception:  # noqa: BLE001 - written by newer downloaders only
        pass
    need_yt = youtube and any(v.name not in manifest and v.name not in old and
                              (date_from_text(v.stem) is None or len(teams_in_order(v.stem)) < 2)
                              for v in videos)
    yt = youtube_titles(folder, videos) if need_yt else {}

    games = []
    reachable = None     # is the NBA scoreboard answering from this machine? (asked once, when needed)
    for v in videos:
        o = old.get(v.name, {})
        src = manifest.get(v.name) or yt.get(v.name) or {}
        title = o.get("title") if not _blank(o.get("title")) else (src.get("title") or v.stem)
        date = o.get("date") if not _blank(o.get("date")) else src.get("date")
        desc = src.get("description") or ""
        if _blank(date):
            d = date_from_text(title) or date_from_text(v.stem) or date_from_text(desc)
            date = d.isoformat() if d else None
        teams = o.get("teams") if not _blank(o.get("teams")) else (
            src.get("teams") or " ".join(game_teams(title, desc, v.stem)))
        g = Game(file=v.name, title=title, date=date, teams=teams, path=v)
        if _blank(o.get("game_id")) and not _blank(src.get("game_id")):
            o = {**o, "game_id": src["game_id"], "game_id_source": "_games.json"}
        if not _blank(o.get("game_id")):
            g.game_id = parse_game_id(o["game_id"]) or None
            kept = str(o.get("game_id_source", "")).startswith(("NBA scoreboard", "_games.json"))
            g.game_id_source = o["game_id_source"] if kept else "games.csv"
            if not g.game_id:
                g.game_id_source = f"games.csv value {o['game_id']!r} is not an NBA.com game id or address"
        elif lookup_ids and g.date and len(g.teams.split()) >= 2:
            if reachable is None:
                reachable = scoreboard_reachable(timeout)
            if reachable:
                try:
                    g.game_id = find_game_id(dt.date.fromisoformat(g.date), g.teams.split()[:2], timeout)
                except Exception as e:  # noqa: BLE001
                    log.info("game id lookup failed: %s", e)
            g.game_id_source = (f"NBA scoreboard {g.date} {'/'.join(g.teams.split()[:2])}" if g.game_id else
                                (f"no {'/'.join(g.teams.split()[:2])} game on the NBA scoreboard for {g.date}"
                                 if reachable else "NBA.com and the GitHub schedule copy did not answer from this machine")
                                + f"; paste the game's nba.com address (from {nba_games_page(g.date)}) "
                                  "into games.csv")
        elif not g.date:
            g.game_id_source = "no date in the title or file name: add it (YYYY-MM-DD) or the game id in games.csv"
        elif len(g.teams.split()) < 2:
            g.game_id_source = "fewer than two teams in the title: add the game id in games.csv"
        else:
            g.game_id_source = "not looked up"
        # A name typed into games.csv stays; one made before the date or teams were known is redone.
        was_auto = _blank(o.get("label")) or o["label"] == _label(Game(
            file=v.name, title=o.get("title") or "", date=None if _blank(o.get("date")) else o["date"],
            teams="" if _blank(o.get("teams")) else o["teams"]))
        g.label = _label(g) if was_auto else o["label"]
        for k in ("status", "excel", "video", "official", "error"):
            if not _blank(o.get(k)):
                setattr(g, k, o[k])
        if not _blank(o.get("minutes")):
            g.minutes = float(o["minutes"])
        g.marked_up_video = str(o.get("marked_up_video", "")).strip().lower() in ("true", "1", "yes")
        games.append(g)

    # The playlist has some games twice (an "NBA Classic Game" and a "#NBATogetherLive" upload):
    # the same date and teams, or the same game id, is one game, run once.
    first = {}
    for g in games:
        if g.status == "duplicate":            # decided again each time, from the current table
            g.status, g.error = "to do", ""
        if g.game_id:
            key = g.game_id
        elif g.date and len(g.teams.split()) >= 2:
            key = (g.date, frozenset(g.teams.split()[:2]))
        else:
            continue
        if key in first:
            g.status, g.error, g.marked_up_video = "duplicate", f"same game as {first[key].file}", False
        else:
            first[key] = g
    labels = [g.label for g in games]          # two games can't share a name
    for g in games:
        if labels.count(g.label) > 1:
            g.label = safe_name(f"{g.label} {Path(g.file).stem}")
    real = [i for i, g in enumerate(games) if g.status != "duplicate"]
    if not any(g.marked_up_video for g in games) and real:
        picks = random.Random(seed).sample(real, min(n_videos, len(real)))
        for i in picks:
            games[i].marked_up_video = True
    save_table(games, out_root)
    return games


def save_table(games: list[Game], out_root: str | Path) -> Path:
    path = Path(out_root) / "games.csv"
    df = pd.DataFrame([g.info() for g in games], columns=COLUMNS)
    tmp = path.with_name("games.tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return path


def show(games: list[Game]) -> pd.DataFrame:
    """The games table for display in a notebook."""
    return pd.DataFrame([g.info() for g in games], columns=COLUMNS)[
        ["label", "title", "date", "teams", "game_id", "game_id_source", "marked_up_video", "status", "minutes",
         "official"]]


def official_check(diagnostics: dict) -> str:
    """One line for games.csv: the play-by-play's use and how the tracking compares with it."""
    gs = (diagnostics or {}).get("game_state") or {}
    p, j = gs.get("pbp") or {}, gs.get("pbp_join") or {}
    if p.get("warning"):
        return "play-by-play not used: the score bug does not match it (wrong game id?)"
    if not p.get("source"):
        return f"no play-by-play ({p.get('note') or 'no game id'})" if p else "no play-by-play"
    if not j:
        return f"play-by-play used ({p['source']})"
    parts = [f"baskets found {j.get('official_baskets_found', 0)}/{j.get('official_baskets_in_video', 0)}"]
    if j.get("tracked_makes") is not None:
        parts.append(f"tracked makes official {j.get('tracked_makes_official', 0)}/{j['tracked_makes']}")
    if j.get("possession_agreement") is not None:
        parts.append(f"possession agrees {j['possession_agreement']:.0%}")
    lu = j.get("lineups") or {}
    if lu:
        parts.append(f"lineups {lu.get('actions_with_both_fives', 0):.0%}")
    parts.append(f"{j.get('named_players', 0)} ids named")
    return "; ".join(parts)


# --------------------------------------------------------------------------- running

def free_gb(path: str | Path) -> float:
    try:
        return shutil.disk_usage(str(path)).free / 1e9
    except OSError:
        return float("inf")


def _done(g: Game, out_root: Path) -> bool:
    if not (g.status == "done" and g.excel and (out_root / g.excel).exists()):
        return False
    return not g.marked_up_video or bool(g.video and (out_root / g.video).exists())


def run_one(g: Game, cfg, out_root: Path, render: bool):
    """Pipeline -> data folder -> workbook (-> marked-up video). Returns the pipeline Result."""
    import copy as _copy
    from . import pipeline
    from .excel import write_workbook
    c = _copy.deepcopy(cfg)
    c.output.write_video = False
    c.game_state.game_id = g.game_id or c.game_state.game_id
    c.game_state.date = g.date or c.game_state.date      # with the bug's team codes, finds the game id
    data = out_root / "data" / g.label
    t0 = time.time()
    # pipeline.run(video, cfg, folder) writes to folder/<video name>/; the workbook and notebook 00
    # read data/<game>/ itself, so write there.
    result = pipeline.run(g.path, c, write_outputs=False)
    pipeline.write(result, g.path, data, c)
    g.official = official_check(result.diagnostics)
    write_workbook(data, out_root / f"{g.label}.xlsx", g.info(), c.output.hz)
    g.excel = f"{g.label}.xlsx"
    g.status = "data done"
    if render:
        pipeline.render(result, g.path, out_root / f"{g.label}.mp4", c)
        g.video = f"{g.label}.mp4"
    g.status = "done"
    g.minutes = round((time.time() - t0) / 60, 1)
    return result


def rebuild_workbooks(games: list[Game], out_root: str | Path, hz: float = 10.0,
                      only: Optional[list[Game]] = None) -> list[Path]:
    """Write the workbooks again from the tables already in data/<game>/ (after a change to
    excel.py): no models, no analysis, a minute or two per game. Games without tables are skipped."""
    from .excel import write_workbook
    out_root = Path(out_root)
    chosen = None if only is None else {g.file for g in only}
    done = []
    for g in games:
        if (chosen is not None and g.file not in chosen) or g.status == "duplicate":
            continue
        data = out_root / "data" / g.label
        if not (data / "tracking_wide.csv").exists():
            print(f"{g.label}: no tables in data/{g.label} yet, skipped (run the game first)")
            continue
        t0 = time.time()
        xlsx = write_workbook(data, out_root / f"{g.label}.xlsx", g.info(), hz)
        g.excel = xlsx.name
        print(f"{g.label}: wrote {xlsx.name} in {time.time() - t0:.0f} s", flush=True)
        done.append(xlsx)
    save_table(games, out_root)
    return done


def pick(games: list[Game], which=None) -> list[Game]:
    """The games to run: every game (which None), the game in that row of the table (an int, 0 =
    first), or the one game whose name, title, file name or date contains the text (any case)."""
    if which is None or (isinstance(which, str) and not which.strip()):
        return list(games)
    if isinstance(which, int) and not isinstance(which, bool):
        if not -len(games) <= which < len(games):
            raise ValueError(f"ONLY_GAME={which}: the table has rows 0 to {len(games) - 1}")
        return [games[which]]
    w = str(which).strip().lower()
    hits = [g for g in games if any(w in str(v or "").lower() for v in (g.label, g.title, g.file, g.date))]
    if len(hits) > 1:                          # a second upload of the same game doesn't count
        hits = [g for g in hits if g.status != "duplicate"] or hits
    if len(hits) != 1:
        names = "; ".join(g.label for g in hits) if hits else "none"
        raise ValueError(f"ONLY_GAME={which!r} matches {len(hits)} games ({names}): "
                         "use more of the name, or the game's row number in the table")
    return hits


def run_all(games: list[Game], cfg, out_root: str | Path, min_free_gb: float = 4.0, keep_last: bool = True,
            stop_after: Optional[int] = None, only: Optional[list[Game]] = None):
    """Every game not done yet, in order (or only the games in `only`, see pick); finished ones
    are skipped, so after a disconnect the same call carries on (model passes resume from their
    last saved piece). A game that fails is noted in games.csv (error) and the next one starts; a
    rerun tries it again. Stops before a game when the output drive has less than min_free_gb free.
    games.csv keeps every game. Returns (the last game run, its Result), or (None, None) when
    nothing ran."""
    out_root = Path(out_root)
    last, last_game = None, None
    ran = 0
    chosen = None if only is None else {g.file for g in only}
    for i, g in enumerate(games):
        if chosen is not None and g.file not in chosen:
            continue
        if g.status == "duplicate":
            print(f"[{i + 1}/{len(games)}] {g.file}: skipped, {g.error}")
            continue
        if _done(g, out_root):
            print(f"[{i + 1}/{len(games)}] {g.label}: done already")
            continue
        if stop_after is not None and ran >= stop_after:
            break
        free = free_gb(out_root)
        if free < min_free_gb:
            print(f"Stopping: only {free:.1f} GB free where the outputs go (min_free_gb={min_free_gb}). "
                  f"Free some space and run this cell again; finished games are kept.")
            break
        print(f"[{i + 1}/{len(games)}] {g.label}: {g.title} ({g.file})"
              + (" + marked-up video" if g.marked_up_video else ""), flush=True)
        g.status, g.error = "running", ""
        save_table(games, out_root)
        last = None
        gc.collect()
        try:
            result = run_one(g, cfg, out_root, g.marked_up_video)
            print(f"    done in {g.minutes} min -> {g.excel}" + (f", {g.video}" if g.video else ""), flush=True)
            last, last_game = (result if keep_last else None), g
            del result
        except KeyboardInterrupt:
            g.status = "interrupted"
            save_table(games, out_root)
            raise
        except Exception as e:  # noqa: BLE001 - note it and go on to the next game
            g.status, g.error = "failed", f"{type(e).__name__}: {e}"[:500]
            data = out_root / "data" / g.label
            data.mkdir(parents=True, exist_ok=True)
            (data / "error.txt").write_text(traceback.format_exc())
            print(f"    FAILED: {g.error} (details in data/{g.label}/error.txt); going on with the next game")
        save_table(games, out_root)
        ran += 1
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return last_game, last
