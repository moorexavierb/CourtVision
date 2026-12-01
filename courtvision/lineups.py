"""Who is on the court: each team's five at every moment of the game, from the official play-by-play.

The play-by-play lists substitutions but not who starts each period. The usual way to find them
(the one the pbpstats package uses) is to read the period's actions in order: anyone who does
something (shoots, rebounds, assists, fouls or is fouled, steals, blocks, turns it over, jumps
for a jump ball) or is subbed *out* before being subbed *in* was on the court when the period
began. Technical fouls, ejections and technical free throws at the period's start don't count (a
player on the bench can be given a technical). That finds all five unless a player stood on the
court for the whole period without touching the stat sheet; those periods are filled, in this order:

1. NBA.com's box score over the first seconds of the period (a box score can be asked for a time
   range: it lists whoever played in it), fetched where the network is (pipeline.load_pbp);
2. period 1: the box score's starters;
3. the players on the court at the end of the previous period who were not subbed in or out in
   this one, a guess (``starters_source`` says so).

Then each substitution takes one player off and puts one on. Several substitutions at one stoppage
are applied together, so no moment shows four or six players while a sub is half done.

Outputs: the five ids (and names) per team after every action, and the stints table, one row per
lineup and team: period, game clock when it came on and went off, game seconds, the five names.
Ids are NBA.com person ids; a player the play-by-play only names (no id, no box score) has a
negative id (pbp.normalize).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

NOT_ON_COURT = ("timeout", "period", "game", "instant_replay", "ejection", "stoppage", "memo")
STINT_COLUMNS = ["period", "team", "side", "start_clock_s", "end_clock_s", "game_seconds", "players", "player_ids",
                 "n_players", "starters_source", "start_order"]


def _ok(v) -> bool:
    return v is not None and not pd.isna(v)


def period_length(period: int) -> float:
    return 720.0 if period <= 4 else 300.0


def teams_of(df: pd.DataFrame) -> list[str]:
    """The two tricodes, away first."""
    t = df.attrs.get("teams") or {}
    out = [t.get("away"), t.get("home")]
    if not all(out):
        out = [x for x in pd.unique(df.team.dropna()) if isinstance(x, str)][:2]
    return [x for x in out if x]


def names(df: pd.DataFrame) -> dict[int, str]:
    """{person id: display name} for every player in the play-by-play."""
    out = {int(p["person_id"]): p.get("name") or p.get("last") or str(p["person_id"])
           for p in df.attrs.get("players", []) if p.get("person_id") is not None}
    for pid, (team, key) in (df.attrs.get("name_only") or {}).items():
        out.setdefault(int(pid), key.title())
    for col in ("sub_in", "sub_out", "assist", "steal", "block", "foul_drawn"):
        if col in df:
            for pid, n in zip(df[f"{col}_id"], df[col]):
                if _ok(pid) and isinstance(n, str) and n:
                    out.setdefault(int(pid), n)
    for pid, n in zip(df.person_id, df.player):
        if _ok(pid) and isinstance(n, str) and n:
            out.setdefault(int(pid), n)
    return out


def team_of_players(df: pd.DataFrame) -> dict[int, str]:
    """{person id: tricode}: from the player's own actions, else from an action they took part in
    (an assist is the shooter's team; a steal, block or foul drawn the other team)."""
    teams = teams_of(df)
    other = lambda t: next((x for x in teams if x != t), None)
    m = {int(p["person_id"]): p["team"] for p in df.attrs.get("players", [])
         if p.get("person_id") is not None and isinstance(p.get("team"), str)}
    for r in df.itertuples():
        if not isinstance(r.team, str):
            continue
        for pid in (r.sub_in_id, r.sub_out_id, r.assist_id):
            if _ok(pid):
                m.setdefault(int(pid), r.team)
        for pid in (r.steal_id, r.block_id, r.foul_drawn_id):
            if _ok(pid) and other(r.team):
                m.setdefault(int(pid), other(r.team))
        if _ok(r.person_id) and r.action not in ("jump_ball", "steal", "block"):
            m.setdefault(int(r.person_id), r.team)
    for r in df[df.action.isin(["steal", "block"]) & df.person_id.notna()].itertuples():
        if isinstance(r.team, str):
            m.setdefault(int(r.person_id), r.team)
    return m


def _technical(r) -> bool:
    text = f"{r.sub_type or ''} {r.description or ''}".lower()
    return "technical" in text or "t.foul" in text or "t. foul" in text


def infer_starters(rows: pd.DataFrame, team_of: dict[int, str]) -> dict[str, list[int]]:
    """{tricode: [person ids]} of the players who started the period (rows: one period's actions,
    in order), in the order they first appear. A team can come out short (a silent player) or,
    with bad data, long."""
    starters: list[int] = []
    subbed_in: set[int] = set()
    start_clock = period_length(int(rows.period.iloc[0])) if len(rows) else 720.0
    for r in rows.itertuples():
        if r.action in NOT_ON_COURT:
            continue
        if r.action == "substitution":
            if _ok(r.sub_in_id) and int(r.sub_in_id) not in starters:
                subbed_in.add(int(r.sub_in_id))
            if _ok(r.sub_out_id) and int(r.sub_out_id) not in starters and int(r.sub_out_id) not in subbed_in:
                starters.append(int(r.sub_out_id))
            continue
        if r.action == "foul" and _technical(r):
            continue
        if r.action == "free_throw" and "technical" in f"{r.sub_type} {r.description}".lower() \
                and r.clock_s == start_clock:
            continue
        for pid in (r.person_id, r.assist_id, r.steal_id, r.block_id, r.foul_drawn_id):
            if _ok(pid) and int(pid) not in starters and int(pid) not in subbed_in:
                starters.append(int(pid))
    out: dict[str, list[int]] = {}
    for pid in starters:
        t = team_of.get(pid)
        if t is not None:
            out.setdefault(t, []).append(pid)
    return out


def starters(df: pd.DataFrame, overrides: Optional[dict] = None, game_starters: Optional[dict] = None
             ) -> tuple[dict, dict]:
    """({period: {tricode: [5 ids]}}, {period: {tricode: source}}). overrides: {period: {tricode:
    [ids]}} from the box score over the period's first seconds; game_starters: {tricode: [ids]}
    (the box score's starters). source: "play-by-play", "box score", "box score starters",
    "previous period (guess)", or "incomplete (n found)" / "too many (n found)"."""
    team_of = team_of_players(df)
    teams = teams_of(df)
    overrides = overrides or {}
    out, src = {}, {}
    prev_end: dict[str, list[int]] = {}
    for period in sorted(int(p) for p in df.period.unique() if p > 0):
        rows = df[df.period == period]
        found = infer_starters(rows, team_of)
        out[period], src[period] = {}, {}
        for t in teams:
            got = list(found.get(t, []))
            ov = (overrides.get(period) or overrides.get(str(period)) or {}).get(t)
            if len(got) == 5:
                out[period][t], src[period][t] = got, "play-by-play"
            elif ov is not None and len(ov) == 5:
                out[period][t], src[period][t] = [int(x) for x in ov], "box score"
            elif period == 1 and game_starters and len(game_starters.get(t) or []) == 5:
                out[period][t], src[period][t] = [int(x) for x in game_starters[t]], "box score starters"
            elif len(got) < 5 and prev_end.get(t):
                subbed = set()
                for r in rows[rows.action == "substitution"].itertuples():
                    subbed |= {int(x) for x in (r.sub_in_id, r.sub_out_id) if _ok(x)}
                fill = [p for p in prev_end[t] if p not in got and p not in subbed]
                if len(got) + len(fill) >= 5:
                    out[period][t] = got + fill[:5 - len(got)]
                    src[period][t] = "previous period (guess)"
                else:
                    out[period][t], src[period][t] = got, f"incomplete ({len(got)} found)"
            else:
                out[period][t] = got
                src[period][t] = (f"too many ({len(got)} found)" if len(got) > 5 else f"incomplete ({len(got)} found)")
        on, _ = _walk(rows, out[period], teams)
        prev_end = {t: list(on[-1][k]) for k, t in enumerate(teams)} if on else dict(out[period])
    return out, src


def _walk(rows: pd.DataFrame, start: dict[str, list[int]], teams: list[str]) -> tuple[list, list]:
    """The lineups after each row: [(away ids, home ids)], and whether the row changed one."""
    cur = {t: list(start.get(t, [])) for t in teams}
    out, changed = [], []
    for r in rows.itertuples():
        ch = False
        if r.action == "substitution" and r.team in cur:
            five = cur[r.team]
            if _ok(r.sub_out_id) and int(r.sub_out_id) in five:
                five.remove(int(r.sub_out_id))
                ch = True
            if _ok(r.sub_in_id) and int(r.sub_in_id) not in five:
                five.append(int(r.sub_in_id))
                ch = True
        out.append(tuple(tuple(cur[t]) for t in teams))
        changed.append(ch)
    # several substitutions at one stoppage count as one change: every row of a run of
    # substitutions at one game-clock time gets the lineup after the run
    sub = (rows.action == "substitution").to_numpy()
    clk = rows.clock_s.to_numpy(float)
    i = 0
    while i < len(out):
        if sub[i]:
            j = i
            while j + 1 < len(out) and sub[j + 1] and (clk[j + 1] == clk[i] or (np.isnan(clk[j + 1]) and np.isnan(clk[i]))):
                j += 1
            for k in range(i, j):
                out[k] = out[j]
            i = j + 1
        else:
            i += 1
    return out, changed


def track(df: pd.DataFrame, starts: dict, sources: Optional[dict] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per action: away_on_court_ids, home_on_court_ids (tuples), away_on_court, home_on_court
    (names, "; "), lineup_ok (both teams have five); stints table)."""
    teams = teams_of(df)
    side = {t: s for s, t in (df.attrs.get("teams") or {}).items()}
    sides = [side.get(t, "away" if k == 0 else "home") for k, t in enumerate(teams)]
    nm = names(df)
    periods = sorted(int(p) for p in df.period.unique() if p > 0)
    blank = tuple(() for _ in teams)
    on_row = {}
    for period in periods:
        rows = df[df.period == period]
        on, _ = _walk(rows, starts.get(period, {}), teams)
        on_row.update(zip(rows.index, on))
    out = pd.DataFrame(index=df.index)
    for k, s in enumerate(sides):
        ids = [on_row.get(i, blank)[k] for i in df.index]
        out[f"{s}_on_court_ids"] = pd.Series(ids, index=df.index, dtype=object)
        out[f"{s}_on_court"] = ["; ".join(nm.get(p, str(p)) for p in five) for five in ids]
    sizes = [out[f"{s}_on_court_ids"].map(len) for s in sides]
    out["lineup_ok"] = np.logical_and.reduce([z == 5 for z in sizes]) if sizes else False

    stints = []
    for k, t in enumerate(teams):
        col = out[f"{sides[k]}_on_court_ids"]
        for period in periods:
            src = (sources or {}).get(period, {}).get(t)
            cur, start_i, start_clock = None, None, period_length(period)
            for i in df.index[df.period == period]:
                five = col[i]
                if cur is None:
                    cur, start_i = five, i
                elif set(five) != set(cur):
                    clk = df.at[i, "clock_s"]
                    stints.append(_stint(period, t, sides[k], start_clock, clk, cur, nm, start_i, src))
                    src = None      # the starters' source goes with the period's first stint only
                    cur, start_i, start_clock = five, i, clk
            if cur is not None:
                stints.append(_stint(period, t, sides[k], start_clock, 0.0, cur, nm, start_i, src))
    st = pd.DataFrame(stints, columns=STINT_COLUMNS)
    if len(st):
        st = st[(st.game_seconds.fillna(1) > 0) & (st.n_players > 0)].sort_values(["period", "start_clock_s", "team"],
                                                           ascending=[True, False, True], kind="stable")
    return out, st.reset_index(drop=True)


def _stint(period, team, side, start, end, five, nm, start_i, source) -> dict:
    start = float(start) if _ok(start) else np.nan
    end = float(end) if _ok(end) else np.nan
    return {"period": period, "team": team, "side": side, "start_clock_s": start, "end_clock_s": end,
            "game_seconds": round(start - end, 1) if not (np.isnan(start) or np.isnan(end)) else np.nan,
            "players": "; ".join(nm.get(p, str(p)) for p in (five or ())),
            "player_ids": ";".join(str(p) for p in (five or ())), "n_players": len(five or ()),
            "starters_source": source, "start_order": start_i}
