"""Who each tracked player is: jersey numbers (jerseys.py) matched to the game's rosters
(rosters.py), then used to join the tracks of one player and keep two players' tracks apart.

Steps (``build``, then positions.player_positions calls the ``Resolver``):

1. **Read** the planned crops of every player track and weigh the reads per track (jerseys.py).
2. **Which jersey is which team** (``teams_by_numbers``): the numbers read on each jersey team
   are scored against both rosters, both ways round; the way that explains them better by at
   least ``min_llr`` (a likelihood ratio of e^3, about 20 to 1) wins. Two teams sharing many
   numbers can leave it open; the score bug's baskets and matched made shots (pbp_join) are then
   used for the names at the end.
3. **Prior per track** (``Resolver.log_prior``): the numbers on the roster of the track's team
   (``off_roster`` of the weight left for numbers not on it: a late signing, a changed number),
   and, when the play-by-play's lineups are known, ``on_court`` of that on the five who were on
   the court when the number was read. Unknown team: both rosters; no roster: every number.
4. **ID swaps between teammates** split where the reads before and after say two players
   (jerseys.split_number_switches, at -``split_llr``).
5. **Relinking with numbers** (``Resolver.cannot_link``, ``Resolver.link``): two tracks' reads
   are compared with ``same_player_llr``, the log-likelihood ratio of "one player" (one number)
   against "two teammates" (two different numbers), so partly read numbers count for what they
   are worth: a lone "7" also fits 17 or 70, a clear "23" fits nothing else. Court relinking never
   joins two tracks whose reads say two players (below -``refuse_llr``); relinked chains are cut
   before a track that is someone else than the chain so far; then pieces of one team are joined,
   most alike first, while their pooled reads say one player by at least ``link_llr`` and they
   are on screen together for at most ``max_overlap_s``. That joins breaks of any length, across
   camera cuts and timeouts. Two pieces of one team on screen together that decide the same
   number cannot both be right: they stay apart and the less confident is ``contested``.
6. **Names** (``name_players``): (team, number) to the roster's player, once the jersey team's
   team is known (step 2, else the score bug and matched made shots).
"""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import jerseys
from .jerseys import INDEX, K, NUMBERS, Evidence
from .rosters import Rosters

log = logging.getLogger(__name__)

NUMBER_COLUMNS = ["player_id", "team", "jersey_number", "number_confidence", "number_reads", "number_views",
                  "number_candidates", "contested", "tracks", "player_name", "person_id", "name_source"]


def _logsumexp(z: np.ndarray) -> float:
    m = float(np.max(z))
    return m + float(np.log(np.exp(z - m).sum()))


def roster_prior(numbers: list[str], off_roster: float = 0.02, weights: Optional[dict[str, float]] = None) -> np.ndarray:
    """(K,) log prior: (1 - off_roster) spread over the roster's numbers (by weights, else evenly),
    off_roster over every other number."""
    idx = [INDEX[n] for n in numbers if n in INDEX]
    if not idx:
        return np.full(K, -np.log(K))
    p = np.full(K, off_roster / max(K - len(set(idx)), 1))
    w = np.array([(weights or {}).get(NUMBERS[i], 1.0) for i in idx], float)
    p[idx] = 0.0
    np.add.at(p, idx, (1 - off_roster) * w / w.sum())
    return np.log(p)


def teams_by_numbers(evidence: dict[int, Evidence], team_of: dict[int, int], rosters: Optional[Rosters],
                     off_roster: float = 0.02, min_llr: float = 3.0) -> tuple[dict[int, str], Optional[float]]:
    """({jersey team: tricode}, log-likelihood ratio) from the numbers read on each jersey team
    (step 2); ({}, ratio or None) when the rosters can't tell."""
    if rosters is None or not len(rosters.table):
        return {}, None
    codes = sorted({t for t in rosters.table.team if isinstance(t, str)})
    if len(codes) != 2:
        return {}, None
    pri = {c: roster_prior(rosters.numbers(c), off_roster) for c in codes}
    score = {t: {c: 0.0 for c in codes} for t in (0, 1)}
    used = 0
    for tid, ev in evidence.items():
        t = team_of.get(tid)
        if t not in (0, 1) or not ev.views:
            continue
        used += 1
        for c in codes:
            score[t][c] += _logsumexp(ev.ll + pri[c])
    if not used:
        return {}, None
    a, b = codes
    llr = (score[0][a] + score[1][b]) - (score[0][b] + score[1][a])
    if llr >= min_llr:
        return {0: a, 1: b}, round(float(llr), 2)
    if llr <= -min_llr:
        return {0: b, 1: a}, round(float(llr), 2)
    return {}, round(float(llr), 2)


# --------------------------------------------------------------------------- lineups

def on_court_numbers(game, pbp_info, rosters: Optional[Rosters], hz: float, bug_lag_s: float = 1.0) -> Optional[dict]:
    """{"away": [...], "home": [...]}: per 10 Hz sample, the jersey numbers of the five on the
    court (a tuple; None where the lineup or a number is unknown), from the play-by-play's lineups
    placed by the game clock (pbp_join.place without tracked anchors: this runs before the events)."""
    if game is None or rosters is None or game.pbp is None or not len(game.pbp) or game.table is None:
        return None
    ps = game.summary.get("pbp") or {}
    if "warning" in ps or not ps.get("source"):
        return None
    num = rosters.number_of()
    if not num:
        return None
    from . import lineups as lineups_mod, pbp_join
    pbp = game.pbp.reset_index(drop=True)
    extra = pbp_info[3] if pbp_info is not None and len(pbp_info) > 3 else {}
    try:
        sample, _ = pbp_join.place(pbp, game.table, hz, bug_lag_s)
        starts, sources = lineups_mod.starters(pbp, extra.get("starters_override"), extra.get("game_starters"))
        on, _ = lineups_mod.track(pbp, starts, sources)
        idx = pbp_join.last_action(pbp, sample, game.table)
    except Exception as e:  # noqa: BLE001 - lineups only narrow the prior; never stop the run for them
        log.info("lineups for the jersey numbers not available: %s", e)
        return None
    out = {}
    for side in ("away", "home"):
        col = on.get(f"{side}_on_court_ids")
        if col is None:
            continue
        fives = []
        for ids in col:
            nums = tuple(num[int(p)][1] for p in ids if int(p) in num)
            fives.append(nums if len(ids) == 5 and len(nums) == 5 else None)
        out[side] = [fives[i] if i >= 0 else None for i in idx]
    return out or None


# --------------------------------------------------------------------------- the resolver

def same_player_llr(pa: np.ndarray, pb: np.ndarray, prior: np.ndarray) -> float:
    """log P(reads | one player) - log P(reads | two teammates), from the two tracks' posteriors
    pa, pb over the numbers (each with the same prior, (K,) probabilities). One player wears one
    number: sum_n pa(n) pb(n) / prior(n). Two teammates wear two different numbers:
    (1 - sum_n pa(n) pb(n)) / (1 - sum_n prior(n)^2). Tracks without reads give 0 (no evidence
    either way); clearly read different numbers give a large negative value; one "7" read on each
    of two tracks about +2.4 without a roster (it could also be 17, 27, 70...), clearly read same
    numbers +7 or more."""
    both = float(np.dot(pa, pb))
    same = float(np.dot(pa * pb, 1.0 / np.maximum(prior, 1e-300)))
    diff = (1.0 - both) / max(1.0 - float(np.dot(prior, prior)), 1e-12)
    return float(np.log(max(same, 1e-300)) - np.log(max(diff, 1e-300)))


@dataclass
class Resolver:
    """Decisions about numbers, used by positions.player_positions while relinking."""
    evidence: dict[int, Evidence]                 # per track
    team_of: dict[int, int]
    rosters: Optional[Rosters] = None
    code_of: dict = field(default_factory=dict)   # jersey team -> tricode
    on_court: Optional[dict] = None               # on_court_numbers
    fps: float = 30.0
    hz: float = 10.0
    min_posterior: float = 0.9
    off_roster: float = 0.02
    on_court_share: float = 0.85
    max_overlap_s: float = 0.1
    link_llr: float = 4.0                         # join two chains when same_player_llr reaches this
    refuse_llr: float = 3.0                       # refuse (and cut) a court relink when it is below -refuse_llr
    stats: dict = field(default_factory=lambda: {"relinks_refused": 0, "chains_cut": 0, "links_by_number": 0,
                                                 "contested": 0})
    _decided: dict = field(default_factory=dict)
    _priors: dict = field(default_factory=dict)

    # ---- priors and decisions
    def sides_of(self, team: Optional[int]) -> list[str]:
        code = self.code_of.get(team)
        teams = (self.rosters.teams if self.rosters is not None else {}) or {}
        side = next((s for s, c in teams.items() if c == code), None)
        return [side] if side else ["away", "home"]

    def log_prior(self, team: Optional[int], frames=()) -> Optional[np.ndarray]:
        """(K,) log prior over the numbers a player of this jersey team wears (module docstring,
        step 3), narrowed to the five on the court around these frames when the lineups are known;
        None without a roster (every number alike)."""
        if self.rosters is None or not len(self.rosters.table):
            return None
        code = self.code_of.get(team)
        nums = self.rosters.numbers(code)
        if not nums:
            return None
        weights = None
        if self.on_court and len(frames):
            on: set[str] = set()
            for f in frames:
                s = int(round(f / self.fps * self.hz))
                for side in self.sides_of(team):
                    arr = self.on_court.get(side) or []
                    if 0 <= s < len(arr) and arr[s]:
                        on |= set(arr[s])
            on &= set(nums)
            if on and len(on) < len(nums):
                rest = len(nums) - len(on)
                weights = {n: self.on_court_share / len(on) if n in on else (1 - self.on_court_share) / rest for n in nums}
        return roster_prior(nums, self.off_roster, weights)

    def team_prior(self, team: Optional[int]) -> np.ndarray:
        """(K,) prior probabilities of the team's numbers (the roster's, no lineups), for comparing tracks."""
        if team not in self._priors:
            lp = self.log_prior(team)
            self._priors[team] = np.exp(lp) if lp is not None else np.full(K, 1.0 / K)
        return self._priors[team]

    def prior_of_track(self, tid: int, frames=()) -> Optional[np.ndarray]:
        return self.log_prior(self.team_of.get(int(tid)), frames)

    def decide(self, ev: Optional[Evidence], team: Optional[int]) -> tuple[Optional[str], float]:
        if ev is None or not ev.views:
            return None, 0.0
        frames = [f for f in (ev.first, (ev.first + ev.last) // 2, ev.last) if f >= 0]
        return jerseys.decide(ev, self.log_prior(team, frames), self.min_posterior)

    def number(self, tid: int) -> Optional[str]:
        tid = int(tid)
        if tid not in self._decided:
            self._decided[tid] = self.decide(self.evidence.get(tid), self.team_of.get(tid))
        return self._decided[tid][0]

    def posterior_of(self, ev: Evidence, team: Optional[int]) -> np.ndarray:
        pri = self.team_prior(team)
        return jerseys.posterior(ev.ll, np.log(pri))

    def llr(self, a: Optional[Evidence], b: Optional[Evidence], team: Optional[int]) -> float:
        """same_player_llr of two tracks' (or chains') reads; 0 when either has none."""
        if a is None or b is None or not a.views or not b.views:
            return 0.0
        return same_player_llr(self.posterior_of(a, team), self.posterior_of(b, team), self.team_prior(team))

    def cannot_link(self, a: int, b: int) -> bool:
        """True when the reads of tracks a and b say they are two players (same_player_llr below -refuse_llr)."""
        refused = self.llr(self.evidence.get(int(a)), self.evidence.get(int(b)), self.team_of.get(int(a))) <= -self.refuse_llr
        if refused:
            self.stats["relinks_refused"] += 1
        return refused

    # ---- joining chains
    def link(self, pos: pd.DataFrame, remap: dict[int, int]) -> dict[int, int]:
        """New remap (track id -> player id), module docstring step 5:

        1. each relinked chain is cut before a track whose reads say it is someone else than the
           chain so far (same_player_llr below -refuse_llr);
        2. pieces of one team are joined, most alike first (agglomerative), while the reads of the
           two say one player by at least link_llr and they are on screen together for at most
           max_overlap_s; after each join the joined piece's reads are pooled."""
        if pos.empty:
            return remap
        span = pos.groupby("track_id").frame.agg(["min", "max"])
        first, last = span["min"].to_dict(), span["max"].to_dict()
        chains: dict[int, list[int]] = {}
        for tid in span.index:
            chains.setdefault(int(remap.get(int(tid), int(tid))), []).append(int(tid))
        # 1. cut
        pieces: dict[int, list[int]] = {}
        for root, members in chains.items():
            members = sorted(members, key=lambda t: first[t])
            team = self.team_of.get(members[0])
            cur, so_far = members[0], Evidence.none()
            for t in members:
                ev = self.evidence.get(t)
                if ev is not None and ev.views and so_far.views and self.llr(so_far, ev, team) <= -self.refuse_llr:
                    cur, so_far = t, Evidence.none()
                    self.stats["chains_cut"] += 1
                pieces.setdefault(cur, []).append(t)
                if ev is not None and ev.views:
                    so_far = so_far + ev
        # 2. join, per team
        overlap_max = max(0, int(round(self.max_overlap_s * self.fps)))
        new_root = {r: r for r in pieces}
        for team in (0, 1):
            roots = [r for r in pieces if self.team_of.get(r) == team]
            evs = {r: sum((self.evidence[t] for t in pieces[r] if t in self.evidence), Evidence.none()) for r in roots}
            live = {r: (list(pieces[r]), evs[r]) for r in roots if evs[r].views}
            self._join(live, team, first, last, overlap_max, new_root)
        out = {}
        for root, members in pieces.items():
            head = new_root[root]
            for t in members:
                if head != t:
                    out[int(t)] = int(head)
        # contested: pieces of one team that decide the same number but could not be joined
        decided: dict[tuple, set] = {}
        for root, members in pieces.items():
            team = self.team_of.get(root)
            if team not in (0, 1):
                continue
            ev = sum((self.evidence[t] for t in members if t in self.evidence), Evidence.none())
            n, _ = self.decide(ev, team)
            if n is not None:
                decided.setdefault((team, n), set()).add(new_root[root])
        self.stats["contested"] = int(sum(len(v) - 1 for v in decided.values()))
        return out

    def _join(self, live: dict, team: int, first: dict, last: dict, overlap_max: int, new_root: dict) -> None:
        """Agglomerative joining of one team's pieces (link step 2). live: {root: (tracks, evidence)}."""
        import heapq

        def spans(tracks):
            return np.array([first[t] for t in tracks]), np.array([last[t] for t in tracks])

        def overlap(a, b) -> int:
            fa, la = spans(live[a][0])
            fb, lb = spans(live[b][0])
            return int(np.clip(np.minimum.outer(la, lb) - np.maximum.outer(fa, fb) + 1, 0, None).sum())

        prior = self.team_prior(team)
        post = {r: self.posterior_of(ev, team) for r, (_, ev) in live.items()}
        held = {r: [r] for r in live}          # the pieces (by root) each live cluster holds
        version = {r: 0 for r in live}
        heap: list = []

        def push(a, others):
            if not others:
                return
            P = np.array([post[o] for o in others])
            both = P @ post[a]
            same = P @ (post[a] / np.maximum(prior, 1e-300))
            diff = (1 - both) / max(1 - float(prior @ prior), 1e-12)
            llr = np.log(np.maximum(same, 1e-300)) - np.log(np.maximum(diff, 1e-300))
            for o, v in zip(others, llr):
                if v >= self.link_llr:
                    heapq.heappush(heap, (-float(v), a, o, version[a], version[o]))

        roots = sorted(live)
        for i, a in enumerate(roots):
            push(a, roots[i + 1:])
        while heap:
            _, a, b, va, vb = heapq.heappop(heap)
            if a not in live or b not in live or version[a] != va or version[b] != vb:
                continue
            if overlap(a, b) > overlap_max:
                continue
            keep, gone = (a, b) if first[live[a][0][0]] <= first[live[b][0][0]] else (b, a)
            tracks = sorted(live[keep][0] + live[gone][0], key=lambda t: first[t])
            live[keep] = (tracks, live[keep][1] + live[gone][1])
            del live[gone]
            version[keep] += 1
            post[keep] = self.posterior_of(live[keep][1], team)
            held[keep] += held.pop(gone)
            for r in held[keep]:
                new_root[r] = keep
            self.stats["links_by_number"] += 1
            push(keep, [r for r in live if r != keep])

    # ---- the table
    def table(self, remap: dict[int, int], player_ids) -> pd.DataFrame:
        """One row per player id: the number decided on all its tracks' reads."""
        members: dict[int, list[int]] = {}
        for t, p in remap.items():
            members.setdefault(int(p), []).append(int(t))
        rows = []
        decided_by_team: dict[tuple, list[tuple[float, int]]] = {}
        for pid in sorted({int(p) for p in player_ids}):
            tids = sorted(set(members.get(pid, [])) | {pid})
            ev = sum((self.evidence[t] for t in tids if t in self.evidence), Evidence.none())
            team = self.team_of.get(pid)
            n, p = self.decide(ev, team)
            rows.append({"player_id": pid, "team": team if team is not None else -1, "jersey_number": n,
                         "number_confidence": round(p, 3) if ev.views else None, "number_reads": ev.reads,
                         "number_views": ev.views, "number_candidates": ev.top_reads(), "contested": False,
                         "tracks": len(tids), "player_name": None, "person_id": None, "name_source": None})
            if n is not None:
                decided_by_team.setdefault((team, n), []).append((p, pid))
        df = pd.DataFrame(rows, columns=NUMBER_COLUMNS)
        for (team, n), lst in decided_by_team.items():
            if len(lst) > 1:      # two ids of one team with one number at once: only the most confident is sure
                df.loc[df.player_id.isin([pid for _, pid in sorted(lst)[:-1]]), "contested"] = True
        return df


# --------------------------------------------------------------------------- names

def name_players(numbers: pd.DataFrame, rosters: Optional[Rosters], code_of: dict) -> pd.DataFrame:
    """numbers with player_name and person_id from the roster, for uncontested numbered ids whose
    jersey team's team is known."""
    if numbers is None or not len(numbers) or rosters is None or not len(rosters.table) or not code_of:
        return numbers
    out = numbers.copy()
    for c in ("player_name", "person_id", "name_source"):
        out[c] = out[c].astype(object).where(out[c].notna(), None)
    for i, r in out.iterrows():
        if not isinstance(r.jersey_number, str) or bool(r.contested):
            continue
        p = rosters.player(code_of.get(int(r.team)), r.jersey_number)
        if p is not None:
            out.at[i, "player_name"] = p["name"]
            out.at[i, "person_id"] = int(p["person_id"]) if pd.notna(p["person_id"]) else None
            out.at[i, "name_source"] = f"jersey number ({p['source']})"
    return out


def code_of_from_sides(jersey_sides: Optional[dict], rosters: Optional[Rosters]) -> dict[int, str]:
    """{jersey team: tricode} from gamestate.jersey_sides / pbp_join's ({"0": {"side": "away"}, ...})."""
    if not jersey_sides or rosters is None or not rosters.teams:
        return {}
    out = {}
    for t, d in jersey_sides.items():
        code = rosters.teams.get(d.get("side"))
        if code:
            out[int(t)] = code
    return out if len(set(out.values())) == len(out) else {}


NAME_COLUMNS = ["player_id", "team", "player_name", "person_id", "name_source", "jersey_number", "number_confidence",
                "name_votes", "votes_total", "candidates", "pbp_name", "names_agree"]


def merge_names(numbers: Optional[pd.DataFrame], pbp_names: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """One names table (player_names.csv): the jersey number's name first (it names an id from
    its own reads), the play-by-play's vote (pbp_join.name_players) where the number names nobody.
    pbp_name and names_agree show where both named an id, for checking either."""
    has_pbp = pbp_names is not None and len(pbp_names)
    if (numbers is None or not len(numbers)) and not has_pbp:
        return pbp_names
    rows: dict[int, dict] = {}
    if has_pbp:
        for r in pbp_names.to_dict("records"):
            named = isinstance(r.get("player_name"), str)
            rows[int(r["player_id"])] = {**{c: None for c in NAME_COLUMNS}, **{k: r.get(k) for k in NAME_COLUMNS if k in r},
                                         "name_source": "play-by-play" if named else None,
                                         "pbp_name": r.get("player_name") if named else None}
    for r in (numbers.to_dict("records") if numbers is not None else []):
        if not isinstance(r.get("jersey_number"), str):
            continue
        pid = int(r["player_id"])
        row = rows.setdefault(pid, {**{c: None for c in NAME_COLUMNS}, "player_id": pid, "team": r.get("team")})
        row["jersey_number"], row["number_confidence"] = r["jersey_number"], r.get("number_confidence")
        if isinstance(r.get("player_name"), str):
            pbp_pid = row.get("person_id") if row.get("name_source") == "play-by-play" else None
            if row.get("pbp_name") is not None:
                same = (pbp_pid is not None and r.get("person_id") is not None and int(pbp_pid) == int(r["person_id"])) \
                    or row["pbp_name"] == r["player_name"]
                row["names_agree"] = bool(same)
            row["player_name"], row["person_id"], row["name_source"] = r["player_name"], r.get("person_id"), r.get("name_source")
    out = pd.DataFrame(list(rows.values()), columns=NAME_COLUMNS).sort_values("player_id").reset_index(drop=True)
    return out


def attach_numbers(table: pd.DataFrame, numbers: Optional[pd.DataFrame]) -> pd.DataFrame:
    """jersey_number on the long table's player rows (empty where the id has no decided number)."""
    if table is None or numbers is None or not len(numbers):
        return table
    num = {int(p): n for p, n in zip(numbers.player_id, numbers.jersey_number) if isinstance(n, str)}
    out = table.copy()
    ids = pd.to_numeric(out.id, errors="coerce")
    out["jersey_number"] = [num.get(int(i)) if o == "player" and pd.notna(i) else None for o, i in zip(out.object, ids)]
    return out


def name_events(events: Optional[pd.DataFrame], names: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """player_name (and jersey_number) of each event's player, from the merged names."""
    if events is None or not len(events) or names is None or "player_id" not in events:
        return events
    nm = {int(p): n for p, n in zip(names.player_id, names.player_name) if isinstance(n, str)}
    num = {int(p): n for p, n in zip(names.player_id, names.jersey_number) if isinstance(n, str)}
    ev = events.copy()
    pid = pd.to_numeric(ev.player_id, errors="coerce")
    ev["player_name"] = [nm.get(int(p)) if pd.notna(p) and p >= 0 else None for p in pid]
    ev["jersey_number"] = [num.get(int(p)) if pd.notna(p) and p >= 0 else None for p in pid]
    return ev


# --------------------------------------------------------------------------- all of it

@dataclass
class Identity:
    reads: pd.DataFrame                    # jerseys.read_numbers (track ids after splits)
    resolver: Resolver
    tracks: pd.DataFrame                   # tracks with number switches split
    splits: dict                           # {new track id: old}
    team_of: dict                          # with the split tracks
    llr: Optional[float] = None            # teams_by_numbers
    numbers: Optional[pd.DataFrame] = None # per player id, after positions (Resolver.table, name_players)
    names: Optional[pd.DataFrame] = None   # merge_names: numbers' names, then the play-by-play's
    summary: dict = field(default_factory=dict)


def build(tracks: pd.DataFrame, team_of: dict[int, int], fps: float, cfg, reads: Optional[pd.DataFrame] = None,
          reader: Optional[Callable] = None, rosters: Optional[Rosters] = None, on_court: Optional[dict] = None,
          hz: float = 10.0) -> Optional[Identity]:
    """Steps 1-4. reads: a reads table (jerseys.read_numbers), or reader(tracks, plan) -> (reads,
    stats) to read the planned crops. cfg: the identity settings (config.Identity)."""
    stats = {}
    if reads is None:
        if reader is None:
            return None
        p = jerseys.plan(tracks, fps, cfg.every_s, cfg.min_height_px, cfg.max_occlusion, cfg.max_crops_per_track,
                         cfg.max_crops)
        got = reader(tracks, p)
        if got is None:
            return None
        reads, stats = got
        stats["tracks_planned"] = len(p)
    reads = reads if reads is not None else pd.DataFrame(columns=jerseys.READ_COLUMNS)
    team_of = dict(team_of)
    reads = reads[reads.track_id.map(lambda t: team_of.get(int(t), -1) in (0, 1))].reset_index(drop=True)
    ev = jerseys.track_evidence(reads, fps, cfg.view_gap_s, cfg.partial)
    code_of, llr = teams_by_numbers(ev, team_of, rosters, cfg.off_roster)
    make = lambda ev, team_of: Resolver(ev, team_of, rosters, code_of, on_court, fps, hz, cfg.min_posterior,
                                        cfg.off_roster, cfg.on_court_share, cfg.max_overlap_s, cfg.link_llr,
                                        cfg.refuse_llr)
    res = make(ev, team_of)
    splits = {}
    if cfg.split_switches and len(reads):
        tracks, reads, splits = jerseys.split_number_switches(
            tracks, reads, fps, team_of, lambda a, b, tid: res.llr(a, b, team_of.get(tid)), cfg.split_llr,
            cfg.view_gap_s, cfg.partial)
        for new, old in splits.items():
            team_of[new] = team_of.get(old)
        if splits:
            ev = jerseys.track_evidence(reads, fps, cfg.view_gap_s, cfg.partial)
            res = make(ev, team_of)
    decided = {t: res.number(t) for t in ev}
    stats.update({"tracks_read": len(ev), "tracks_numbered": int(sum(n is not None for n in decided.values())),
                  "number_switch_splits": len(splits),
                  "teams_by_numbers": {str(k): v for k, v in code_of.items()} or None, "teams_llr": llr,
                  "rosters": rosters.summary() if rosters is not None else None,
                  "lineups": bool(on_court)})
    return Identity(reads, res, tracks, splits, team_of, llr, None, stats)


def finish(ident: Identity, remap: dict[int, int], player_ids, jersey_sides: Optional[dict] = None) -> pd.DataFrame:
    """Step 6, after positions: the per-player table with numbers and names. jersey_sides: the
    score bug's / matched shots' which-jersey-is-which-team (used when the numbers left it open)."""
    res = ident.resolver
    table = res.table(remap, player_ids)
    code_of = dict(res.code_of)
    how = "jersey numbers" if code_of else None
    other = code_of_from_sides(jersey_sides, res.rosters)
    if not code_of and other:
        code_of, how = other, "score bug and matched baskets"
    elif code_of and other and other != code_of:
        ident.summary["teams_disagree"] = {"by_numbers": {str(k): v for k, v in code_of.items()},
                                           "by_baskets": {str(k): v for k, v in other.items()}}
    if code_of != res.code_of:          # decide again with the team-specific rosters
        res = dataclasses.replace(res, code_of=code_of, stats=dict(res.stats), _decided={}, _priors={})
        table = res.table(remap, player_ids)
    table = name_players(table, res.rosters, code_of)
    ident.numbers = table
    ident.summary.update({**ident.resolver.stats,
                          "players": int(len(table)), "players_numbered": int(table.jersey_number.notna().sum()),
                          "players_named": int(table.player_name.notna().sum()),
                          "contested": int(table.contested.sum()), "which_team_by": how,
                          "jersey_teams": {str(k): v for k, v in code_of.items()} or None})
    return table


def summary_line(s: dict) -> str:
    """One line for diagnostics.report."""
    if not s:
        return ""
    if set(s) == {"note"}:
        return f"numbers  {s['note']}"
    r = s.get("rosters") or {}
    parts = [f"{s.get('crops', 0)} crops read, {s.get('crops_with_a_number', 0)} showed a number",
             f"{s.get('tracks_numbered', 0)} of {s.get('tracks_read', 0)} tracks with reads numbered",
             f"{s.get('players_numbered', 0)} of {s.get('players', 0)} player ids numbered, "
             f"{s.get('players_named', 0)} named",
             f"{s.get('links_by_number', 0)} tracks joined by number, {s.get('relinks_refused', 0)} court relinks "
             f"refused (different numbers), {s.get('number_switch_splits', 0)} ID swaps split"]
    if s.get("contested"):
        parts.append(f"{s['contested']} ids contested (same team and number on screen at once)")
    parts.append(f"rosters: {r.get('source') or 'none'}")
    if s.get("jersey_teams"):
        parts.append(", ".join(f"jersey team {'AB'[int(k)]} = {v}" for k, v in sorted(s["jersey_teams"].items()))
                     + f" (by {s.get('which_team_by')})")
    return "numbers  " + "; ".join(parts)
