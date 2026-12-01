"""Game state on the 10 Hz clock: period, game clock, shot clock, score, timeouts left.

The raw material is the broadcast score bug, read once per sample by ``scorebug.py``. OCR is
noisy (a digit misread, a field half covered by a graphic, the bug off screen during a replay),
but the quantities on a score bug follow strict rules, so each one is decoded as the most likely
sequence that obeys them (Viterbi, minimum total cost), not read sample by sample:

* **game clock**: in every sample it is either stopped (same value) or running (0.1 s less per
  0.1 s of video), and it only jumps at a new period (to 12:00 or 5:00) or a video edit. The
  official clock shows whole seconds (truncated) above a minute and tenths in the last minute
  (NBA Rule 5, II.8), so a run of reads pins a running clock to 0.1 s: the sample where "7:45"
  turns into "7:44" is the moment it passed 7:45.0. Each sample also gets ``clock_running`` (live
  ball). Above a minute, when inside a second a stoppage began or ended can't be seen, so there the
  clock is exact to within that second.
* **shot clock**: runs with the game clock, resets to 24 or 14, or is switched off (blank).
* **score**: per team, never goes down except a scorer's correction, and goes up 1 to 3 at a time.
* **period**: never goes down, goes up one at a time.
* **timeouts left** (when the bug shows them as indicator marks): never go up except a new
  overtime or a restored timeout.

A single bad read costs ``E``; explaining it with a jump costs far more, so isolated misreads are
outvoted by their neighbours, while a sustained change (a real jump: a new period, a video edit) is
followed. Where the bug is unreadable, the last reading is carried forward for ``max_carry_s``;
a whole gap is filled only when the reads on both sides of it agree (the same score; a clock that
was stopped, or running, the whole time), so nothing is invented across a long gap.

With the game's official play-by-play (``pbp.py``, from NBA.com) the decoded clock places every
official action in the video. That gives timeouts left (counted from the play-by-play with the
NBA's timeout rules), timeout events, a check of the score read from the bug (and the score
wherever the bug was unreadable), and which side of the bug is home.

Columns (one row per 10 Hz sample, also added to tracking.parquet and tracking_wide.csv):

    period (1-4, 5 = first overtime) | game_clock ("7:45", "45.3") | game_clock_s | clock_running
    | shot_clock_s | away_score | home_score | away_timeouts_left | home_timeouts_left
    | bug_visible | game_state_source (bug, bug+pbp, pbp, carried)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

INF = np.float32(1e9)
CLOCK_MAX = 7200          # 12:00 in tenths of a second
OT_START = 3000           # 5:00
SHOT_MAX = 240            # 24.0 s
SHOT_OFF = SHOT_MAX + 1   # state index for "shot clock switched off"
MAX_SCORE = 250
MAX_PERIOD = 10           # 6 overtimes
MAX_TIMEOUTS = 7

STATE_COLUMNS = ["period", "game_clock", "game_clock_s", "clock_running", "shot_clock_s", "away_score",
                 "home_score", "away_timeouts_left", "home_timeouts_left", "bug_visible", "game_state_source"]
# The columns added to every row of tracking.parquet and tracking_wide.csv.
DATASET_COLUMNS = ["period", "game_clock_s", "clock_running", "shot_clock_s", "away_score", "home_score",
                   "away_timeouts_left", "home_timeouts_left"]


# --------------------------------------------------------------------------- parsing OCR text

# Characters OCR confuses with digits on a score bug (fonts are bold, small and blurred).
_DIGITS = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "l": "1", "|": "1",
                         "i": "1", "!": "1", "J": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2",
                         "G": "6", "b": "6", "g": "9", "q": "9", ";": ":", ",": ".", "'": "", "\"": "",
                         " ": "", "_": ""})

Interval = tuple[int, int, float]   # (lowest, highest state, cost) a read is consistent with


def _num(text) -> str:
    return str(text if text is not None else "").strip().translate(_DIGITS)


def parse_clock(text) -> list[Interval]:
    """Game clock states (tenths of a second) a read is consistent with, with a cost for readings
    that needed repair. "7:45" -> 7:45.0 to 7:45.9 (whole seconds are truncated); "45.3" -> 45.3."""
    t = _num(text).lstrip(":.")
    if not t:
        return []
    out: list[Interval] = []

    def mmss(m, s, cost):
        v = 60 * int(m) + int(s)
        if int(s) < 60 and v <= CLOCK_MAX // 10:
            out.append((10 * v, min(10 * v + 9, CLOCK_MAX), cost))

    def tenths(s, d, cost):
        v = 10 * int(s) + int(d)
        if v < 600:
            out.append((v, v, cost))

    if m := re.fullmatch(r"(\d{1,2}):(\d{2})(?:\.\d)?", t):
        mmss(m[1], m[2], 0.0)
    elif m := re.fullmatch(r"(\d{1,2})\.(\d)", t):
        tenths(m[1], m[2], 0.0)
    elif m := re.fullmatch(r"(\d{1,2})[.:](\d{2})", t):      # the colon read as a dot
        mmss(m[1], m[2], 0.5)
    elif m := re.fullmatch(r"(\d{1,2})(\d{2})", t):          # separator lost: "745" or "1147"
        mmss(m[1], m[2], 1.0)
        if len(t) == 3:
            tenths(t[:2], t[2], 1.0)                            # or "45.3"
    elif m := re.fullmatch(r"(\d{1,2})", t):                  # ":45" on bugs without tenths
        if int(m[1]) < 60:
            out.append((10 * int(m[1]), 10 * int(m[1]) + 9, 1.0))
    return out


def parse_shot(text) -> Optional[list[Interval]]:
    """Shot clock states (tenths) a read is consistent with; [] for a blank read (clock off) and
    None for an unreadable one. Whole seconds may be truncated or rounded up depending on the
    broadcaster, so both are accepted (truncated preferred)."""
    t = _num(text).lstrip(":.")
    if not t:
        return []
    if m := re.fullmatch(r"(\d{1,2})", t):
        v = int(m[1])
        if v > 24:
            return None
        out = [(10 * v, min(10 * v + 9, SHOT_MAX), 0.0)]
        if v > 0:
            out.append((10 * v - 9, 10 * v - 1, 0.3))
        return out
    if m := re.fullmatch(r"(\d{1,2})\.(\d)", t):
        v = 10 * int(m[1]) + int(m[2])
        return [(v, v, 0.0)] if v <= SHOT_MAX else None
    return None


def parse_int(text, max_value: int = MAX_SCORE) -> Optional[int]:
    t = _num(text)
    if re.fullmatch(r"\d{1,3}", t) and int(t) <= max_value:
        return int(t)
    return None


def parse_period(text) -> Optional[int]:
    """1-4 for quarters, 5 for the first overtime, 6 for the second... None if not a period."""
    t = re.sub(r"[^A-Z0-9]", "", str(text or "").upper())
    if not t:
        return None
    t = t.replace("QUARTER", "").replace("QTR", "").replace("PERIOD", "").replace("PER", "")
    t = t.removeprefix("END").removeprefix("OF")
    if m := re.fullmatch(r"(\d)?(?:OT|0T|OVERTIME)(\d)?", t):
        n = int(m[1] or m[2] or 1)
        return 4 + n if 1 <= n <= MAX_PERIOD - 4 else None
    if m := re.fullmatch(r"Q?([1-4])(?:ST|ND|RD|TH|5T|N0|R0)?Q?", t):
        return int(m[1])
    if t in ("HALF", "HALFTIME", "HT"):
        return 2
    return None


# NBA team codes (NBA.com tricodes) and the other spellings broadcasts use.
NBA_TEAMS = {
    "ATL": "hawks", "BOS": "celtics", "BKN": "nets", "CHA": "hornets bobcats", "CHI": "bulls",
    "CLE": "cavaliers cavs", "DAL": "mavericks mavs", "DEN": "nuggets", "DET": "pistons",
    "GSW": "warriors", "HOU": "rockets", "IND": "pacers", "LAC": "clippers", "LAL": "lakers",
    "MEM": "grizzlies", "MIA": "heat", "MIL": "bucks", "MIN": "timberwolves wolves", "NOP": "pelicans",
    "NYK": "knicks", "OKC": "thunder", "ORL": "magic", "PHI": "76ers sixers", "PHX": "suns",
    "POR": "blazers", "SAC": "kings", "SAS": "spurs", "TOR": "raptors", "UTA": "jazz", "WAS": "wizards",
}
TEAM_ALIASES = {"GS": "GSW", "GSW": "GSW", "NY": "NYK", "NYK": "NYK", "SA": "SAS", "SAS": "SAS", "NO": "NOP",
                "NOP": "NOP", "NOH": "NOP", "NOK": "NOP", "UTAH": "UTA", "UTA": "UTA", "WSH": "WAS", "WAS": "WAS",
                "BRK": "BKN", "BKN": "BKN", "NJN": "BKN", "PHO": "PHX", "PHX": "PHX", "CHO": "CHA", "CHH": "CHA",
                "LA": "LAL", "SEA": "OKC", "VAN": "MEM", "NJ": "BKN"}


def parse_team(text) -> Optional[str]:
    """NBA.com tricode for a team label on the bug ("GS" -> "GSW"), or None."""
    t = re.sub(r"[^A-Z]", "", str(text or "").upper())
    if t in NBA_TEAMS:
        return t
    return TEAM_ALIASES.get(t)


def teams_in_text(text: str) -> list[str]:
    """Team codes named in free text such as a file name ("cavaliers_vs_warriors_game_7")."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    found = []
    for code, names in NBA_TEAMS.items():
        if any(n in words for n in names.split()) or code.lower() in words:
            found.append(code)
    return found


def clock_text(tenths) -> Optional[str]:
    """How the official clock shows a time: "7:45" above a minute, "45.3" in the last minute."""
    if tenths is None or (isinstance(tenths, float) and np.isnan(tenths)):
        return None
    t = int(round(tenths))
    return f"{t // 600}:{(t // 10) % 60:02d}" if t >= 600 else f"{t // 10}.{t % 10}"


# --------------------------------------------------------------------------- Viterbi

def viterbi(n: int, n_states: int, step: Callable, emission: Callable, chunk: int = 1000) -> np.ndarray:
    """Minimum-cost state sequence. step(cost, k) -> (cost after the transition into step k,
    predecessor index of every state); emission(k) -> cost vector or None (no evidence).

    Memory is O(chunk x n_states) however long the video: the forward pass keeps only the cost
    vector at the start of each chunk, and the backward pass recomputes one chunk at a time."""
    if n == 0:
        return np.zeros(0, int)

    def emit(c, k):
        e = emission(k)
        return c if e is None else c + e

    first = emit(np.zeros(n_states, np.float32), 0)
    starts, cost = {}, first
    for k in range(1, n):
        if k % chunk == 0:
            starts[k // chunk] = cost
        cost, _ = step(cost, k)
        cost = emit(cost, k)
        cost = cost - cost.min()
    path = np.empty(n, int)
    path[-1] = int(np.argmin(cost))
    for j in range((n - 1) // chunk, -1, -1):
        k0, k1 = j * chunk, min(n, (j + 1) * chunk)
        c, ks = (first, range(1, k1)) if j == 0 else (starts[j], range(k0, k1))
        preds = np.empty((len(ks), n_states), np.int32)
        for i, k in enumerate(ks):
            c, preds[i] = step(c, k)
            c = emit(c, k)
            c = c - c.min()
        for i in range(len(ks) - 1, -1, -1):
            k = ks[i]
            path[k - 1] = preds[i][path[k]]
    return path


def _shift(a: np.ndarray, d: int) -> np.ndarray:
    """out[s] = a[s + d] (INF where s + d is out of range)."""
    out = np.full_like(a, INF)
    if d > 0:
        out[:-d] = a[d:]
    elif d < 0:
        out[-d:] = a[:d]
    else:
        out[:] = a
    return out


class _Best:
    """Running minimum over transition candidates, remembering each state's predecessor."""

    def __init__(self, cost: np.ndarray, pred: np.ndarray):
        self.cost, self.pred = cost.astype(np.float32, copy=True), pred.astype(np.int32, copy=True)

    def offer(self, cost: np.ndarray, pred) -> None:
        m = cost < self.cost
        self.cost[m] = cost[m]
        self.pred[m] = pred[m] if isinstance(pred, np.ndarray) else pred


def _intervals_cost(n: int, cands: list[Interval], miss: float, offset: int = 0) -> np.ndarray:
    e = np.full(n, miss, np.float32)
    for lo, hi, c in cands:
        lo, hi = max(lo + offset, 0), min(hi + offset, n - 1)
        if lo <= hi:
            e[lo:hi + 1] = np.minimum(e[lo:hi + 1], c)
    return e


@dataclass
class Costs:
    """Viterbi costs (negative log-likelihood-like units)."""
    misread: float = 4.0        # a read that disagrees with the state
    jump: float = 30.0          # the game clock jumps (a video edit, a replay with another time)
    period_reset: float = 6.0   # the game clock jumps to the start of a period
    start_stop: float = 3.0     # the game clock starts or stops
    drift: float = 2.0          # video time and game time drift by 0.1 s
    shot_reset: float = 2.5     # the shot clock resets to 24 or 14
    shot_off: float = 2.0       # the shot clock is switched off
    shot_jump: float = 12.0
    score_step: float = 2.0     # a team scores (1 to 3 points)
    score_fix: float = 6.0      # the score goes down (a scorer's correction)
    score_jump: float = 20.0
    period_step: float = 3.0
    period_jump: float = 15.0
    timeout_step: float = 2.0
    timeout_restore: float = 4.0
    timeout_jump: float = 10.0


# --------------------------------------------------------------------------- decoders

def decode_clock(reads: list[list[Interval]], costs: Costs = Costs()) -> tuple[np.ndarray, np.ndarray]:
    """(clock in tenths, running) per sample from per-sample read intervals ([] = no read)."""
    S = CLOCK_MAX + 1
    idx = np.arange(S, dtype=np.int32)
    resets = np.array([CLOCK_MAX, OT_START])
    c = costs

    def step(cost, k):
        st, ru = cost[:S], cost[S:]
        b = int(np.argmin(cost))
        jump = np.full(S, cost[b] + c.jump, np.float32)
        jump[resets] = cost[b] + c.period_reset
        # stopped at s: stay; stop now (running at s, or one more tick from s+1); jump
        bs = _Best(st, idx)
        bs.offer(ru + c.start_stop, S + idx)
        ru_up = _shift(ru, 1)
        stop_tick = ru_up + c.start_stop
        stop_tick[0] = ru_up[0]                       # the clock reaches 0.0 and stops: the buzzer
        bs.offer(stop_tick, np.minimum(S + idx + 1, 2 * S - 1))
        bs.offer(jump, np.full(S, b, np.int32))
        # running at s: one tick from s+1; drift (stay, or two ticks); start from stopped; jump
        br = _Best(ru_up, np.minimum(S + idx + 1, 2 * S - 1))
        br.offer(ru + c.drift, S + idx)
        br.offer(_shift(ru, 2) + c.drift, np.minimum(S + idx + 2, 2 * S - 1))
        br.offer(_shift(st, 1) + c.start_stop, np.minimum(idx + 1, S - 1))
        br.offer(st + c.start_stop, idx)
        br.offer(jump, np.full(S, b, np.int32))
        br.cost[0] = INF                              # a clock at 0.0 is stopped
        return np.concatenate([bs.cost, br.cost]), np.concatenate([bs.pred, br.pred])

    def emission(k):
        if not reads[k]:
            return None
        e = _intervals_cost(S, reads[k], c.misread)
        return np.concatenate([e, e])

    path = viterbi(len(reads), 2 * S, step, emission)
    return (path % S).astype(float), path >= S


def decode_shot_clock(reads: list[Optional[list[Interval]]], running: np.ndarray,
                      costs: Costs = Costs()) -> np.ndarray:
    """Shot clock in tenths per sample (NaN = switched off). reads[k]: intervals, [] for a blank
    read (off), None for no read. running: the decoded game clock's running flag."""
    S = SHOT_OFF + 1
    idx = np.arange(S, dtype=np.int32)
    c = costs
    resets = np.array([SHOT_MAX, 140])

    def step(cost, k):
        b = int(np.argmin(cost))
        run = bool(running[k]) if k < len(running) else False
        tick, stay = (0.0, 1.5) if run else (1.5, 0.0)
        best = _Best(cost + stay, idx)                  # stay
        best.cost[0] = cost[0]                          # 0.0 stays 0.0 (violation horn)
        best.cost[SHOT_OFF] = cost[SHOT_OFF]            # off stays off
        dec = _shift(cost, 1) + tick
        dec[SHOT_MAX:] = INF                            # nothing ticks down into 24.0 or "off"
        best.offer(dec, np.minimum(idx + 1, S - 1))
        reset = np.full(S, INF, np.float32)
        reset[resets] = cost[b] + c.shot_reset
        best.offer(reset, np.full(S, b, np.int32))
        off = np.full(S, INF, np.float32)
        off[SHOT_OFF] = cost[b] + c.shot_off
        best.offer(off, np.full(S, b, np.int32))
        best.offer(np.full(S, cost[b] + c.shot_jump, np.float32), np.full(S, b, np.int32))
        return best.cost, best.pred

    def emission(k):
        r = reads[k]
        if r is None:
            return None
        if not r:                                        # blank: off (or a failed read)
            e = np.full(S, 1.5, np.float32)
            e[SHOT_OFF] = 0.0
            return e
        e = _intervals_cost(S, r, c.misread)
        e[SHOT_OFF] = c.misread
        return e

    path = viterbi(len(reads), S, step, emission)
    return np.where(path == SHOT_OFF, np.nan, path.astype(float))


def decode_counter(reads: list[Optional[int]], n_states: int, up: tuple, down: tuple, jump: float,
                   misread: float, stay: float = 0.0) -> np.ndarray:
    """A small integer that changes in known steps: up = ((step, cost), ...) for increases, down
    for decreases. Used for the score, the period and timeouts left."""
    idx = np.arange(n_states, dtype=np.int32)

    def step(cost, k):
        b = int(np.argmin(cost))
        best = _Best(cost + stay, idx)
        for d, w in up:
            best.offer(_shift(cost, -d) + w, np.clip(idx - d, 0, n_states - 1))
        for d, w in down:
            best.offer(_shift(cost, d) + w, np.clip(idx + d, 0, n_states - 1))
        best.offer(np.full(n_states, cost[b] + jump, np.float32), np.full(n_states, b, np.int32))
        return best.cost, best.pred

    def emission(k):
        v = reads[k]
        if v is None or not (0 <= v < n_states):
            return None
        e = np.full(n_states, misread, np.float32)
        e[v] = 0.0
        return e

    return viterbi(len(reads), n_states, step, emission)


def decode_score(reads: list[Optional[int]], costs: Costs = Costs()) -> np.ndarray:
    c = costs
    up = ((1, c.score_step), (2, c.score_step), (3, c.score_step), (4, 2 * c.score_step),
          (5, 2 * c.score_step), (6, 2 * c.score_step))
    down = ((1, c.score_fix), (2, c.score_fix), (3, c.score_fix))
    return decode_counter(reads, MAX_SCORE + 1, up, down, c.score_jump, c.misread)


def decode_period(reads: list[Optional[int]], costs: Costs = Costs()) -> np.ndarray:
    """Period per sample (1-based)."""
    r = [None if v is None else v - 1 for v in reads]
    p = decode_counter(r, MAX_PERIOD, ((1, costs.period_step),), (), costs.period_jump, costs.misread)
    return p + 1


def decode_timeouts(reads: list[Optional[int]], costs: Costs = Costs()) -> np.ndarray:
    c = costs
    return decode_counter(reads, MAX_TIMEOUTS + 1, ((1, c.timeout_restore), (2, c.timeout_restore)),
                          ((1, c.timeout_step),), c.timeout_jump, c.misread)


def carry_source(read_ok: np.ndarray, values: np.ndarray, max_carry: int, bridge: bool = True) -> np.ndarray:
    """For each sample, the consistent read whose value it reports (-1: none). A read is carried
    forward up to max_carry samples (and back from the first read, before the bug was first
    seen); with bridge, a whole gap whose reads on both sides have the same value takes it."""
    n = len(read_ok)
    src = np.full(n, -1)
    pos = np.flatnonzero(read_ok)
    if not n or not len(pos):
        return src
    k = np.arange(n)
    i = np.searchsorted(pos, k, "right")          # reads at or before k: pos[:i]
    has_prev = i > 0
    prev = pos[np.clip(i - 1, 0, len(pos) - 1)]
    nxt = pos[np.clip(i, 0, len(pos) - 1)]
    has_next = i < len(pos)
    src[has_prev & (k - prev <= max_carry)] = prev[has_prev & (k - prev <= max_carry)]
    first = ~has_prev & (pos[0] - k <= max_carry)
    src[first] = pos[0]
    if bridge:
        vals = np.asarray(values, float)
        same = has_prev & has_next & np.isclose(vals[prev], vals[nxt])
        src[same] = prev[same]
    return src


def carry_mask(read_ok: np.ndarray, values: np.ndarray, max_carry: int, bridge: bool = True) -> np.ndarray:
    """Samples that report a value (carry_source)."""
    return carry_source(read_ok, values, max_carry, bridge) >= 0


def carry_values(read_ok: np.ndarray, values: np.ndarray, max_carry: int, bridge: bool = True) -> np.ndarray:
    """The reported value per sample (NaN: none): a carried sample repeats its read's value."""
    src = carry_source(read_ok, values, max_carry, bridge)
    return np.where(src >= 0, np.asarray(values, float)[np.clip(src, 0, None)], np.nan)


def _bridged(clock: np.ndarray, a: int, b: int, max_gap: int = 300) -> bool:
    """The clock crossed the gap between reads a and b stopped, or running, the whole time."""
    drop, tol = clock[a] - clock[b], 1 + 0.01 * (b - a)      # 1% for video time vs game time
    return b - a <= max_gap and (abs(drop) <= tol or abs(drop - (b - a)) <= tol)


def _clock_consistent(reads: list[list[Interval]], clock: np.ndarray) -> np.ndarray:
    return np.array([any(lo <= cv <= hi for lo, hi, _ in cs) for cs, cv in zip(reads, clock)], bool)


def decode_game_clock(reads: list[list[Interval]], carry: int, costs: Costs = Costs()):
    """The game clock to report: (tenths, running, consistent read, reported).

    A gap the clock crossed stopped or running throughout is filled. In any other gap the clock
    stopped or started at an unknown moment, so the video is decoded in pieces split there (each
    piece's end then follows its own reads, not the gap) and the state at the last read carries
    on for ``carry`` samples: a stopped clock stays, a running one keeps running, never past the
    next read's value."""
    n = len(reads)
    clock, running = decode_clock(reads, costs)
    ok = _clock_consistent(reads, clock)
    pos = np.flatnonzero(ok)
    if not len(pos):
        return clock, running, ok, np.zeros(n, bool)
    partial = [(a, b) for a, b in zip(pos[:-1], pos[1:]) if b - a > 1 and not _bridged(clock, a, b)]
    if partial:
        clock, running = clock.copy(), running.copy()
        starts, ends = [0] + [b for _, b in partial], [a + 1 for a, _ in partial] + [n]
        for s0, s1 in zip(starts, ends):
            clock[s0:s1], running[s0:s1] = decode_clock(reads[s0:s1], costs)
        ok = _clock_consistent(reads, clock)
        pos = np.flatnonzero(ok)
    keep = carry_mask(ok, clock, carry, bridge=False)
    for a, b in zip(pos[:-1], pos[1:]):
        if b - a <= 1:
            continue
        if _bridged(clock, a, b):
            keep[a:b] = True
            continue
        floor = clock[b] if clock[b] <= clock[a] else 0.0     # a new period in the gap: down to 0.0
        for k in range(a + 1, min(a + carry, b - 1) + 1):
            v = clock[a] - (k - a) if running[a] else clock[a]
            clock[k], running[k] = max(v, floor), bool(running[a]) and v > floor
    return clock, running, ok, keep


# --------------------------------------------------------------------------- from bug reads to state

@dataclass
class GameState:
    """Everything game-state related for one video."""
    table: pd.DataFrame                       # one row per 10 Hz sample (STATE_COLUMNS)
    teams: dict = field(default_factory=dict)  # {"away": "LAL", "home": "BOS"} when known
    pbp: Optional[pd.DataFrame] = None        # official play-by-play with video samples (pbp.merge)
    summary: dict = field(default_factory=dict)
    layout: object = None                     # scorebug.Layout, when the bug was found
    timeouts: Optional[pd.DataFrame] = None   # timeouts as events-table rows (from the play-by-play)
    lineups: Optional[pd.DataFrame] = None    # stints: each team's five on the court (lineups.py, pbp_join.py)
    names: Optional[pd.DataFrame] = None      # tracked player id -> official player (pbp_join.name_players)
    per_sample: Optional[pd.DataFrame] = None  # official possession, lineups and actions per sample (pbp_join)


def empty_state(n_samples: int, hz: float, fps: float) -> pd.DataFrame:
    t = np.arange(n_samples) / hz
    df = pd.DataFrame({"sample": np.arange(n_samples), "time_s": t.round(3), "frame": np.rint(t * fps).astype(int)})
    for c in STATE_COLUMNS:
        df[c] = None if c in ("game_clock", "game_state_source") else np.nan
    df["bug_visible"] = False
    df["clock_running"] = pd.array([pd.NA] * n_samples, dtype="boolean")
    return df


def decode_reads(reads: pd.DataFrame, n_samples: int, hz: float, fps: float, home_first: bool = False,
                 max_carry_s: float = 5.0, costs: Costs = Costs()) -> tuple[pd.DataFrame, dict]:
    """The game state per sample from the score bug reads (scorebug.read_bug): one row per sample
    with ``present`` and the text of each field (game_clock, shot_clock, period, score_a, score_b,
    team_a, team_b, timeouts_a, timeouts_b; a = left or top on the bug, b = right or bottom)."""
    out = empty_state(n_samples, hz, fps)
    summary = {"samples": int(n_samples)}
    if reads is None or not len(reads) or not n_samples:
        summary["bug_found"] = False
        return out, summary
    r = reads.set_index("sample").reindex(range(n_samples))
    present = r["present"].fillna(False).astype(bool).to_numpy()
    out["bug_visible"] = present
    summary.update(bug_found=True, bug_visible_share=round(float(present.mean()), 3))
    col = lambda name: r[name].where(present, None).tolist() if name in r else [None] * n_samples
    carry = max(1, int(round(max_carry_s * hz)))
    src_read = np.zeros(n_samples, bool)

    # period
    praw = [parse_period(t) for t in col("period")]
    period = None
    if any(v is not None for v in praw):
        p = decode_period(praw, costs)
        ok = np.array([v is not None and v == pv for v, pv in zip(praw, p)])
        period = carry_values(ok, p, carry * 12)
        out["period"] = period
        summary["period"] = _agreement(praw, ok)

    # game clock
    craw = [parse_clock(t) for t in col("game_clock")]
    running = np.zeros(n_samples, bool)
    if any(craw):
        clock, running, ok, keep = decode_game_clock(craw, carry, costs)
        out["game_clock_s"] = np.where(keep, clock / 10.0, np.nan)
        out["game_clock"] = [clock_text(cv) if kp else None for cv, kp in zip(clock, keep)]
        out["clock_running"] = pd.array(np.where(keep, running, False), dtype="boolean")
        out.loc[~keep, "clock_running"] = pd.NA
        src_read |= ok
        summary["game_clock"] = _agreement(craw, ok)
        summary["clock_running_share"] = round(float(running[keep].mean()), 3) if keep.any() else 0.0

    # shot clock
    sraw = [parse_shot(t) if t is not None else None for t in col("shot_clock")]
    if any(s is not None for s in sraw):
        shot = decode_shot_clock(sraw, running, costs)
        ok = np.array([s is not None and ((not s and np.isnan(v)) or
                                          (bool(s) and not np.isnan(v) and any(lo <= v <= hi for lo, hi, _ in s)))
                       for s, v in zip(sraw, shot)])
        keep = carry_mask(ok, np.nan_to_num(shot, nan=-1), carry, bridge=False)
        out["shot_clock_s"] = np.where(keep, shot / 10.0, np.nan)
        summary["shot_clock"] = _agreement(sraw, ok)

    # scores and timeouts, by side of the bug
    sides = ("b", "a") if home_first else ("a", "b")
    for team, s in zip(("away", "home"), sides):
        raw = [parse_int(t) for t in col(f"score_{s}")]
        if any(v is not None for v in raw):
            sc = decode_score(raw, costs)
            ok = np.array([v is not None and v == sv for v, sv in zip(raw, sc)])
            out[f"{team}_score"] = carry_values(ok, sc, carry)
            src_read |= ok
            summary[f"{team}_score"] = _agreement(raw, ok)
        traw = [_to_int(t) for t in col(f"timeouts_{s}")]
        if any(v is not None for v in traw):
            to = decode_timeouts(traw, costs)
            ok = np.array([v is not None and v == tv for v, tv in zip(traw, to)])
            out[f"{team}_timeouts_left"] = carry_values(ok, to, carry)
            summary[f"{team}_timeouts"] = _agreement(traw, ok)

    teams = {}
    for team, s in zip(("away", "home"), sides):
        codes = [parse_team(t) for t in col(f"team_{s}")]
        codes = [c for c in codes if c]
        if codes:
            teams[team] = max(set(codes), key=codes.count)
    summary["teams_on_bug"] = teams
    has = out[["period", "game_clock_s", "away_score", "home_score"]].notna().any(axis=1).to_numpy()
    out["game_state_source"] = np.where(src_read & present, "bug", np.where(has, "carried", None))
    return out, summary


def _to_int(v) -> Optional[int]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return parse_int(v, MAX_TIMEOUTS)


def _agreement(raw: list, ok: np.ndarray) -> dict:
    """Share of samples with a read, and the share of reads the decoded state agrees with (a
    measure of OCR quality on this video)."""
    n_read = sum(1 for v in raw if v not in (None, []))
    has = np.array([v not in (None, []) for v in raw])
    return {"read_share": round(n_read / max(len(raw), 1), 3),
            "consistent_share": round(float(ok[has].mean()), 3) if has.any() else 0.0}


# --------------------------------------------------------------------------- dataset integration

def attach(table: pd.DataFrame, state: pd.DataFrame, columns=DATASET_COLUMNS) -> pd.DataFrame:
    """Add the game state columns to a table with a ``sample`` column (tracking.parquet, wide)."""
    if state is None or table is None:
        return table
    s = state.set_index("sample")[list(columns)]
    t = table.drop(columns=[c for c in columns if c in table.columns])
    return t.join(s, on="sample")


INT_COLUMNS = ["period", "away_score", "home_score", "away_timeouts_left", "home_timeouts_left",
               "away_timeouts_used", "home_timeouts_used"]
EVENT_STATE_COLUMNS = ["period", "game_clock", "game_clock_s", "away_score", "home_score"]


def attach_wide(wide: pd.DataFrame, state: pd.DataFrame, columns=DATASET_COLUMNS) -> pd.DataFrame:
    """The game state columns in tracking_wide.csv, right after possession_team and event."""
    if state is None or wide is None:
        return wide
    t = attach(wide, state, columns)
    front = [c for c in ["sample", "time_s", "frame", "possession_team", "event"] if c in t.columns]
    rest = [c for c in t.columns if c not in front and c not in columns]
    return t[front + list(columns) + rest]


def jersey_sides(state: pd.DataFrame, possession: np.ndarray, hz: float, lead_s: float = 1.5,
                 min_votes: int = 2, min_share: float = 0.75) -> dict:
    """Which jersey team (0, 1: the tracking table's ``team``) is away and which is home: at each
    basket the score bug shows, the team that had the ball lead_s before the score changed scored
    (the bug updates a moment after the ball goes in). {"0": {"side", "votes", "of"}, ...} for
    teams with a clear majority; empty when there are too few baskets or they disagree."""
    votes: dict[int, dict[str, int]] = {}
    lead = int(round(lead_s * hz))
    pos = np.asarray(possession)
    for side in ("away", "home"):
        sc = pd.to_numeric(state[f"{side}_score"], errors="coerce").to_numpy(float)
        up = np.flatnonzero((np.diff(sc) > 0) & (np.diff(sc) <= 3)) + 1
        for k in up:
            j = k - lead
            if 0 <= j < len(pos) and pos[j] in (0, 1):
                votes.setdefault(int(pos[j]), {}).setdefault(side, 0)
                votes[int(pos[j])][side] += 1
    out = {}
    for team, v in votes.items():
        side, n = max(v.items(), key=lambda kv: kv[1])
        total = sum(v.values())
        if n >= min_votes and n / total >= min_share:
            out[str(team)] = {"side": side, "votes": n, "of": total}
    if len({d["side"] for d in out.values()}) < len(out):     # both teams voted onto one side: unclear
        return {}
    return out


def finalize(state: pd.DataFrame) -> pd.DataFrame:
    """Whole-number columns as nullable integers (4, not 4.0; empty when unknown)."""
    out = state.copy()
    for c in INT_COLUMNS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").round().astype("Int64")
    return out


def annotate_events(events: pd.DataFrame, state: pd.DataFrame, fps: float, hz: float) -> pd.DataFrame:
    """Each event gets the period, game clock and score at its time."""
    if events is None or state is None:
        return events
    out = events.copy()
    if not len(events) or not len(state):
        for c in EVENT_STATE_COLUMNS:
            out[c] = pd.Series(dtype=state[c].dtype if state is not None and c in state else object)
        return out
    s = np.clip(np.rint(events.frame.to_numpy(float) / fps * hz).astype(int), 0, len(state) - 1)
    st = state.iloc[s]
    for c in EVENT_STATE_COLUMNS:
        out[c] = st[c].array
    return out


def add_events(events: pd.DataFrame, extra: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Events with more rows (timeouts) merged in, in time order."""
    if extra is None or not len(extra):
        return events
    if events is None or not len(events):
        return extra.reset_index(drop=True)
    out = pd.concat([events, extra], ignore_index=True)
    return out.sort_values(["frame", "event"], kind="stable").reset_index(drop=True)


def summary_line(s: dict) -> str:
    """One line for diagnostics.report."""
    if not s:
        return "game     score bug not read (game_state.enabled false, or rapidocr not installed)"
    parts = []
    if not s.get("bug_found"):
        parts.append("no score bug found" + (f" ({s['note']})" if s.get("note") else ""))
    else:
        pct = lambda d: f"{d.get('read_share', 0):.0%} read, {d.get('consistent_share', 0):.0%} consistent"
        parts.append(f"bug on screen {s.get('bug_visible_share', 0):.0%}")
        for k, name in [("game_clock", "clock"), ("shot_clock", "shot clock"), ("period", "period"),
                        ("away_score", "away score"), ("home_score", "home score"),
                        ("away_timeouts", "away timeouts"), ("home_timeouts", "home timeouts")]:
            if k in s:
                parts.append(f"{name} {pct(s[k])}")
    if s.get("teams"):
        parts.append(f"{s['teams'].get('away', '?')} at {s['teams'].get('home', '?')}")
    for team, d in (s.get("jersey_teams") or {}).items():
        name = (s.get("teams") or {}).get(d["side"], d["side"])
        parts.append(f"jersey team {'AB'[int(team)]} is {d['side']} {name} ({d['votes']}/{d['of']} baskets)")
    p = s.get("pbp")
    if p:
        if p.get("warning"):
            parts.append(f"play-by-play NOT used: {p['warning']}")
        elif not p.get("source"):
            parts.append(f"play-by-play: {p.get('note', 'none')}")
        else:
            parts.append(f"play-by-play of game {p.get('game_id')} ({p['source']}): "
                         f"{p.get('mapped_share', 0):.0%} of its actions in the video's time span placed, "
                         f"score agrees {p.get('score_agreement', float('nan')):.0%}, "
                         f"{p.get('timeouts_in_video', 0)} timeouts")
    return "game     " + "; ".join(parts)
