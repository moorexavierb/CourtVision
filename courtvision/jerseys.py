"""Jersey numbers: read from the player crops and weighed over each track.

Why: the tracker loses a player behind a screen, in a crowd or at a camera cut, and court
relinking (positions.relink) only joins breaks of about a second. A player's team and jersey number
stay the same all game, so two tracks of one team showing the same number are one player however
far apart in time, and two showing different numbers are two players whatever their positions
suggest (identity.py does the joining).

1. **Crops** (``plan``). Each player track is sampled every ``every_s`` seconds, skipping boxes
   smaller than ``min_height_px`` or more than ``max_occlusion`` covered by someone in front
   (teams.box_occlusion), up to ``max_crops_per_track`` per track (spread over its life) and
   ``max_crops`` in all, so a full game stays affordable.
2. **Reading** (``NumberReader``). The upper half of the box (shoulders to waist, where the back
   and chest numbers are) is scaled to a few heights (``scales``) and searched with RapidOCR's
   PP-OCR text detector and recogniser (ONNX models bundled with the package, CPU, offline; the
   score bug uses the same engine). A read is kept when the text is a jersey number (0-99 or 00),
   its score is at least ``min_score``, and the text box is number-sized: at most 60% of the
   crop's height and 70% of its width. On an NBA broadcast clip (lebron_block, 1080p) these
   general-purpose models return a digit for many crops of arms, shorts and blur, but always as a
   box covering the whole crop; every read that passed the size check was the right number.
3. **Evidence per track** (``track_evidence``). Reads are sparse and noisy: most crops show no
   number (a side view, blur, an arm in the way) and a two-digit number is sometimes read as one
   of its digits. Each read r with score s is weighed against every number n a player can wear:

       P(r | n) = q * M(r, n) + (1 - q) / K        q = 0.9 * s, K = 101 numbers (0-99 and 00)

   with M(r, n) = 1 when r is n (1 - ``partial`` for a two-digit n), ``partial`` / 2 when r is
   one digit of a two-digit n, else 0. Reads close together in time (``view_gap_s``) are one view
   of the player and mostly repeat each other, so each run of them counts once (the mean of their
   log-likelihoods). A track's evidence is the sum over its views.
4. **Decision** (identity.py): the evidence times a prior over the numbers the player can wear
   (the team's roster for the game, narrowed to the five on the court when the play-by-play's
   lineups are known; every number when there is no roster). A number is decided when its
   posterior reaches ``min_posterior``.

ID swaps between teammates (``split_number_switches``): when two teammates cross, the tracker can
hand one's id to the other. Jersey colour cannot see that, the number can: a track whose reads
show one number up to some frame and another after it is split there, at the frame where its box
overlaps a teammate's most (where the swap happened).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Union

import cv2
import numpy as np
import pandas as pd

from .teams import box_occlusion

log = logging.getLogger(__name__)

NUMBERS = [str(n) for n in range(100)] + ["00"]       # every number an NBA player can wear
INDEX = {s: i for i, s in enumerate(NUMBERS)}
K = len(NUMBERS)
CROP = (0.05, 0.55)            # searched region: top and bottom, as shares of the box height
MAX_TEXT_H, MAX_TEXT_W = 0.6, 0.7   # a number's text box is at most this share of the crop
MIN_REGION_PX = 16             # regions smaller than this (in height) are not read
Q_MAX = 0.9                    # a read with score 1 is right 90% of the time (q in the module docstring)
READ_COLUMNS = ["frame", "track_id", "number", "score", "x1", "y1", "x2", "y2"]
READER_VERSION = "v1"          # part of the reads cache key: bump when NumberReader reads differently


def normalize_number(v) -> Optional[str]:
    """A jersey number as the tables store it: "0", "00", "23"; None for anything else
    ("#23", 23.0 and " 23 " are "23"; "05" is "5")."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip().lstrip("#").strip()
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".")[0]
    if s == "00":
        return s
    if not re.fullmatch(r"\d{1,2}", s):
        return None
    return str(int(s))


# --------------------------------------------------------------------------- 1. crops

def plan(tracks: pd.DataFrame, fps: float, every_s: float = 0.2, min_height_px: float = 80,
         max_occlusion: float = 0.5, per_track: int = 150, total: int = 15000) -> dict[int, list[int]]:
    """{player track: frames to read}. One frame every every_s seconds of each track whose box is
    tall enough and not too covered, at most per_track per track (evenly spread) and total in all
    (each track's share cut in proportion, at least one)."""
    if tracks.empty:
        return {}
    is_player = (tracks.role == "player").to_numpy()
    if not is_player.any():
        return {}
    occ = box_occlusion(tracks)[is_player]
    p = tracks[is_player]
    h = (p.y2 - p.y1).to_numpy(float)
    ok = (h >= min_height_px) & (occ <= max_occlusion)
    p = p[ok]
    if p.empty:
        return {}
    step = max(1, int(round(every_s * fps)))
    out: dict[int, list[int]] = {}
    for tid, g in p.groupby("track_id"):
        fs = np.sort(g.frame.to_numpy(int))
        keep, last = [], None
        for f in fs:
            if last is None or f - last >= step:
                keep.append(int(f))
                last = f
        if len(keep) > per_track:
            keep = [keep[i] for i in np.linspace(0, len(keep) - 1, per_track).round().astype(int)]
        out[int(tid)] = keep
    n = sum(len(v) for v in out.values())
    if total and n > total:
        share = total / n
        for tid, fs in out.items():
            k = max(1, int(len(fs) * share))
            if k < len(fs):
                out[tid] = [fs[i] for i in np.linspace(0, len(fs) - 1, k).round().astype(int)]
    return out


def region(image: np.ndarray, box) -> Optional[np.ndarray]:
    """The part of a player box searched for the number: its full width, from CROP[0] to CROP[1] of
    its height (the back number sits between the shoulder blades, the chest one under the name)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    h = y2 - y1
    H, W = image.shape[:2]
    top, bottom = int(round(y1 + CROP[0] * h)), int(round(y1 + CROP[1] * h))
    c = image[max(top, 0):min(bottom, H), max(int(round(x1)), 0):min(int(round(x2)), W)]
    if c.shape[0] < MIN_REGION_PX or c.shape[1] < 8:
        return None
    return c


# --------------------------------------------------------------------------- 2. reading

class NumberReader:
    """Jersey numbers in a player box with RapidOCR (``pip install rapidocr onnxruntime``).

    One engine per scale: the region is resized to that height and the text detector runs at it
    (``limit_side_len`` = the height, so it is not upscaled again to the default 736 px, which is
    slow and no better on these crops). Lower detection thresholds than the defaults: jersey
    numbers are low-contrast, folded and blurred next to printed text."""

    def __init__(self, scales=(160, 256), min_score: float = 0.6, use_cuda: Optional[bool] = None):
        try:
            from rapidocr import RapidOCR
        except ImportError as e:
            raise ImportError("Reading jersey numbers needs RapidOCR: pip install rapidocr onnxruntime") from e
        if use_cuda is None:
            try:
                import onnxruntime
                use_cuda = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
            except Exception:  # noqa: BLE001
                use_cuda = False
        self.scales = [int(s) for s in scales]
        self.min_score = float(min_score)
        self.engines = {}
        for s in self.scales:
            params = {"Global.log_level": "error", "Global.text_score": 0.0, "Global.min_height": 10,
                      "Det.limit_side_len": s, "Det.limit_type": "min", "Det.thresh": 0.2, "Det.box_thresh": 0.4,
                      "Det.unclip_ratio": 1.8}
            if use_cuda:
                params["EngineConfig.onnxruntime.use_cuda"] = True
            try:
                self.engines[s] = RapidOCR(params=params)
            except Exception as e:  # noqa: BLE001 - a CUDA set-up problem: the CPU always works
                if not use_cuda:
                    raise
                log.info("jersey OCR on the GPU failed (%s); using the CPU", e)
                params.pop("EngineConfig.onnxruntime.use_cuda")
                self.engines[s] = RapidOCR(params=params)

    def read_region(self, c: np.ndarray) -> list[tuple[str, float]]:
        """[(number, score)] found in a searched region, best first (one entry per number)."""
        best: dict[str, float] = {}
        for s, eng in self.engines.items():
            f = s / c.shape[0]
            img = cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
            # every flag explicitly: RapidOCR keeps the flags of the previous call
            r = eng(img, use_det=True, use_cls=False, use_rec=True)
            boxes = getattr(r, "boxes", None)
            if boxes is None or not r.txts:
                continue
            for b, text, score in zip(boxes, r.txts, r.scores):
                t = str(text).replace(" ", "")
                if t not in INDEX or float(score) < self.min_score:
                    continue
                b = np.asarray(b, float)
                if (b[:, 1].max() - b[:, 1].min()) > MAX_TEXT_H * img.shape[0] \
                        or (b[:, 0].max() - b[:, 0].min()) > MAX_TEXT_W * img.shape[1]:
                    continue      # a "digit" box covering the whole crop: an arm, shorts or blur
                best[t] = max(best.get(t, 0.0), round(float(score), 4))
        return sorted(best.items(), key=lambda kv: -kv[1])

    def read(self, image: np.ndarray, box) -> list[tuple[str, float]]:
        c = region(image, box)
        return self.read_region(c) if c is not None else []


def make_reader(scales=(160, 256), min_score: float = 0.6) -> Optional[NumberReader]:
    try:
        return NumberReader(scales, min_score)
    except ImportError as e:
        log.warning("%s", e)
        return None


def memo_key(frame: int, box) -> tuple:
    return (int(frame),) + tuple(int(round(float(v))) for v in box)


def read_numbers(frames_at: Callable[[list[int]], Union[dict, Iterable]], tracks: pd.DataFrame,
                 plan_: dict[int, list[int]], reader, memo: Optional[dict] = None,
                 checkpoint: Optional[Callable[[dict], None]] = None, every: int = 2000) -> tuple[pd.DataFrame, dict]:
    """The planned crops read: (reads table, stats). frames_at(frame list) gives the frames, as
    {frame: image} or (frame, image) pairs (video.iter_frames_at); memo {(frame, box): reads} is
    filled as crops are read, and crops already in it are not read (or decoded) again.
    checkpoint(memo) is called every ``every`` crops read (to save it: a full game takes a while).

    Reads table, one row per number read in a crop (a crop can show two, e.g. "1" and "11"):
    frame | track_id | number | score | x1 y1 x2 y2 (the player's box)"""
    memo = memo if memo is not None else {}
    want: dict[int, list[int]] = {}
    for tid, fs in plan_.items():
        for f in fs:
            want.setdefault(int(f), []).append(int(tid))
    p = tracks[tracks.frame.isin(list(want)) & (tracks.role == "player")]
    box_of = {(int(f), int(t)): b for f, t, b in zip(p.frame, p.track_id, p[["x1", "y1", "x2", "y2"]].to_numpy(float))}
    jobs = [(f, t, box_of[(f, t)]) for f, ts in want.items() for t in ts if (f, t) in box_of]
    todo = sorted({f for f, t, b in jobs if memo_key(f, b) not in memo})
    stats = {"crops": len(jobs), "crops_read_now": 0, "frames_decoded": 0}
    if todo and reader is not None:
        by_frame: dict[int, list] = {}
        for f, t, b in jobs:
            by_frame.setdefault(f, []).append(b)
        from tqdm.auto import tqdm
        frames = frames_at(todo)
        for f, img in tqdm(frames.items() if isinstance(frames, dict) else frames, total=len(todo),
                           desc="jersey numbers (frames)", disable=len(todo) < 200, mininterval=2):
            f = int(f)
            if f not in by_frame:
                continue
            stats["frames_decoded"] += 1
            for b in by_frame[f]:
                k = memo_key(f, b)
                if k not in memo:
                    memo[k] = reader.read(img, b)
                    stats["crops_read_now"] += 1
                    if checkpoint is not None and stats["crops_read_now"] % every == 0:
                        checkpoint(memo)
    rows = []
    for f, t, b in jobs:
        for number, score in memo.get(memo_key(f, b), []):
            rows.append((f, t, number, score, *b))
    reads = pd.DataFrame(rows, columns=READ_COLUMNS)
    stats["crops_with_a_number"] = int(reads[["frame", "track_id"]].drop_duplicates().shape[0]) if len(reads) else 0
    stats["reads"] = int(len(reads))
    return reads.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True), stats


# --------------------------------------------------------------------------- 3. evidence

def _partial_table(partial: float) -> np.ndarray:
    """(K, K): M(r, n) for every read r (row) and number n (column)."""
    M = np.zeros((K, K))
    for r, i in INDEX.items():
        for n, j in INDEX.items():
            if r == n:
                M[i, j] = 1.0 - (partial if len(n) == 2 else 0.0)
            elif len(r) == 1 and len(n) == 2:
                M[i, j] = partial / 2 * n.count(r)
    return M


_M_CACHE: dict[float, np.ndarray] = {}


def read_loglik(number: str, score: float, partial: float = 0.3) -> np.ndarray:
    """(K,) log P(read | n) for every number n (module docstring, step 3)."""
    M = _M_CACHE.get(partial)
    if M is None:
        M = _M_CACHE[partial] = _partial_table(partial)
    q = Q_MAX * float(np.clip(score, 0.0, 1.0))
    return np.log(q * M[INDEX[number]] + (1 - q) / K)


@dataclass
class Evidence:
    """What a track's (or a chain of tracks') reads say about its number."""
    ll: np.ndarray            # (K,) log-likelihood of each number in NUMBERS
    reads: int = 0
    views: int = 0
    first: int = -1           # frames of the first and last read
    last: int = -1

    def __add__(self, other: "Evidence") -> "Evidence":
        firsts = [f for f in (self.first, other.first) if f >= 0]
        lasts = [f for f in (self.last, other.last) if f >= 0]
        return Evidence(self.ll + other.ll, self.reads + other.reads, self.views + other.views,
                        min(firsts) if firsts else -1, max(lasts) if lasts else -1)

    @classmethod
    def none(cls) -> "Evidence":
        return cls(np.zeros(K))

    def top_reads(self) -> str:
        """The two best-supported numbers by likelihood alone (for the tables), e.g. "23 (0.97); 3 (0.02)"."""
        if not self.views:
            return ""
        p = np.exp(self.ll - self.ll.max())
        p /= p.sum()
        idx = np.argsort(-p)[:2]
        return "; ".join(f"{NUMBERS[i]} ({p[i]:.2f})" for i in idx if p[i] >= 0.01)


def views_of(frames: np.ndarray, fps: float, view_gap_s: float = 0.6) -> np.ndarray:
    """View id per read (frames sorted): a new view after a gap longer than view_gap_s."""
    if not len(frames):
        return np.zeros(0, int)
    gap = max(1, int(round(view_gap_s * fps)))
    return np.r_[0, np.cumsum(np.diff(frames) > gap)]


def evidence_of(reads: pd.DataFrame, fps: float, view_gap_s: float = 0.6, partial: float = 0.3) -> Evidence:
    """Evidence of one track's reads (frame, number, score)."""
    if reads is None or not len(reads):
        return Evidence.none()
    r = reads.sort_values("frame", kind="stable")
    fr = r.frame.to_numpy(int)
    v = views_of(np.unique(fr), fps, view_gap_s)
    view_of = dict(zip(np.unique(fr), v))
    ll = np.zeros(K)
    per_view: dict[int, list[np.ndarray]] = {}
    for f, n, s in zip(fr, r.number.astype(str), r.score.to_numpy(float)):
        if n in INDEX:
            per_view.setdefault(view_of[f], []).append(read_loglik(n, s, partial))
    for lls in per_view.values():
        ll += np.mean(lls, axis=0)
    return Evidence(ll, int(len(r)), len(per_view), int(fr.min()), int(fr.max()))


def track_evidence(reads: pd.DataFrame, fps: float, view_gap_s: float = 0.6, partial: float = 0.3) -> dict[int, Evidence]:
    """{track_id: Evidence} for every track with at least one read."""
    if reads is None or not len(reads):
        return {}
    return {int(t): evidence_of(g, fps, view_gap_s, partial) for t, g in reads.groupby("track_id")}


def posterior(ll: np.ndarray, log_prior: Optional[np.ndarray] = None) -> np.ndarray:
    z = ll + (log_prior if log_prior is not None else 0.0)
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def decide(ev: Evidence, log_prior: Optional[np.ndarray] = None, min_posterior: float = 0.9
           ) -> tuple[Optional[str], float]:
    """(number, posterior) when the posterior reaches min_posterior, else (None, best posterior)."""
    if ev is None or not ev.views:
        return None, 0.0
    p = posterior(ev.ll, log_prior)
    i = int(np.argmax(p))
    return (NUMBERS[i] if p[i] >= min_posterior else None), float(p[i])


# --------------------------------------------------------------------------- ID swaps between teammates

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def split_number_switches(tracks: pd.DataFrame, reads: pd.DataFrame, fps: float, team_of: dict[int, int],
                          compare: Optional[Callable[[Evidence, Evidence, int], float]] = None,
                          split_llr: float = 5.0, view_gap_s: float = 0.6, partial: float = 0.3
                          ) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, int]]:
    """(tracks with switched tracks split into a new id, reads with the new ids, {new id: old id}).

    A track is split between two of its views when the reads before and the reads after say two
    players: compare(before, after, track) (identity.Resolver.llr: log-likelihood ratio of one
    player against two teammates) at most -split_llr. A partly read number ("3" then "23") does
    not: one digit hidden by a fold fits both. The split frame is where the track's box overlaps a
    teammate's most between the two views; the clearest change point wins; at most one split per
    track per call."""
    if reads is None or not len(reads) or tracks.empty:
        return tracks, reads, {}
    if compare is None:
        from .identity import same_player_llr
        flat = np.full(K, 1.0 / K)
        compare = lambda a, b, tid: same_player_llr(posterior(a.ll), posterior(b.ll), flat)
    tracks, reads = tracks.copy(), reads.copy()
    next_id = int(tracks.track_id.max()) + 1
    players = tracks[tracks.role == "player"].sort_values("frame", kind="stable")
    p_frame = players.frame.to_numpy(int)
    p_tid = players.track_id.to_numpy(int)
    p_box = players[["x1", "y1", "x2", "y2"]].to_numpy(float)
    born: dict[int, int] = {}
    for tid, g in reads.groupby("track_id"):
        g = g.sort_values("frame", kind="stable")
        fr = np.unique(g.frame.to_numpy(int))
        view = views_of(fr, fps, view_gap_s)
        if view.max(initial=0) < 1:
            continue
        starts = [int(fr[view == v].min()) for v in range(int(view.max()) + 1)]
        best = None
        for k in range(1, len(starts)):
            a, b = g[g.frame < starts[k]], g[g.frame >= starts[k]]
            llr = compare(evidence_of(a, fps, view_gap_s, partial), evidence_of(b, fps, view_gap_s, partial), int(tid))
            if llr <= -split_llr and (best is None or llr < best[0]):
                best = (llr, int(a.frame.max()), starts[k])
        if best is None:
            continue
        _, fa, fb = best
        split, top = (fa + fb) // 2 + 1, 0.0
        team = team_of.get(int(tid))
        a0, b0 = np.searchsorted(p_frame, [fa, fb], side="right")
        for i in a0 + np.flatnonzero(p_tid[a0:b0] == tid):
            lo = np.searchsorted(p_frame, p_frame[i], side="left")
            hi = np.searchsorted(p_frame, p_frame[i], side="right")
            mates = [j for j in range(lo, hi) if p_tid[j] != tid and team_of.get(int(p_tid[j])) == team]
            if mates:
                o = float(_iou(p_box[i], p_box[mates]).max())
                if o > top:
                    split, top = int(p_frame[i]), o
        tracks.loc[(tracks.track_id == tid) & (tracks.frame >= split), "track_id"] = next_id
        reads.loc[(reads.track_id == tid) & (reads.frame >= split), "track_id"] = next_id
        born[next_id] = int(tid)
        next_id += 1
    return tracks, reads, born


# --------------------------------------------------------------------------- display

def sheet_frames(reads: pd.DataFrame, max_tiles: int = 96) -> list[int]:
    """The frames number_sheet shows (the best read of each track)."""
    if reads is None or not len(reads):
        return []
    best = reads.sort_values("score", ascending=False).drop_duplicates("track_id").head(max_tiles)
    return sorted({int(f) for f in best.frame})


def number_sheet(frames: dict[int, np.ndarray], reads: pd.DataFrame, labels: Optional[dict[int, str]] = None,
                 per_row: int = 12, max_tiles: int = 96, size=(72, 96)) -> Optional[np.ndarray]:
    """Crops of the best reads (one per track, most confident first), each labelled with the number
    read and, under it, the player id and the number decided for it: for checking by eye."""
    if reads is None or not len(reads):
        return None
    best = reads.sort_values("score", ascending=False).drop_duplicates("track_id").head(max_tiles)
    tiles = []
    w, h = size
    for r in best.itertuples():
        img = frames.get(int(r.frame))
        if img is None:
            continue
        c = region(img, (r.x1, r.y1, r.x2, r.y2))
        if c is None:
            continue
        tile = np.full((h + 30, w, 3), 20, np.uint8)
        tile[:h] = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{r.number} {r.score:.2f}", (2, h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1,
                    cv2.LINE_AA)
        if labels:
            cv2.putText(tile, labels.get(int(r.track_id), ""), (2, h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    rows = []
    for i in range(0, len(tiles), per_row):
        row = np.full((h + 30, per_row * w, 3), 20, np.uint8)
        for j, t in enumerate(tiles[i:i + per_row]):
            row[:, j * w:(j + 1) * w] = t
        rows.append(row)
    return np.concatenate(rows, axis=0)
