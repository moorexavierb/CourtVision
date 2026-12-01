"""Find the broadcast score bug and read it, once per 10 Hz sample.

Every NBA broadcast keeps a score bug on screen: the two teams and their scores, the period,
the game clock and the shot clock, often timeouts left as small marks. Its layout differs by
network and season, so nothing here assumes one; the bug is found from what it is:

1. **Text that stays put while the picture moves.** Text detection (OCR) runs on frames spread
   over the video; text found at the same place in many of them is on-screen graphics, not the
   arena (which moves with the camera).
2. **Fields by what they say.** Each recurring text box is classified by its contents across the
   frames: a clock ("7:45", "45.3"), a period ("4TH", "Q2", "OT"), a team code ("LAL", "GS"),
   or a number. The two scores are the pair of numbers in the same font size side by side (or
   stacked) next to the team codes; the shot clock is a number up to 24 near the game clock.
   Side "a" is left (or top), "b" right (or bottom); US broadcasts list the away team first.
3. **Timeout marks**: rows of 2 to 7 small solid marks of equal size next to a team, lit or dim.
4. **Is the bug on screen?** Pixels of the bug that never change (its background, its frame)
   are compared with their usual values in every sample; replays and close-ups often hide it.

Reading a full game: each field crop is binarised and compared with the last crop that was read;
OCR runs only when it changed (about once a second for the clocks while they run), and
identical-looking crops are looked up in a cache. ``gamestate.py`` turns the reads into a
consistent game state.

The OCR engine is RapidOCR (PaddleOCR's PP-OCR models on ONNX Runtime): CPU only, installed with
pip, models inside the package, so it works the same in Colab and on Windows. On synthetic bug
crops (3 fonts, 11 to 24 px text, JPEG quality 55) it read 864 of 864 fields correctly.

If the bug is not found (or found wrongly), give the fields by hand: ``game_state.fields`` maps
field names (game_clock, shot_clock, period, score_a, score_b, team_a, team_b) to boxes as
fractions of the frame [x1, y1, x2, y2]; ``scorebug_layout.png`` shows what was used.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .gamestate import parse_clock, parse_int, parse_period, parse_team

log = logging.getLogger(__name__)

FIELDS = ["game_clock", "shot_clock", "period", "score_a", "score_b", "team_a", "team_b"]
NUMERIC_FIELDS = {"game_clock", "shot_clock", "score_a", "score_b"}


# --------------------------------------------------------------------------- OCR engine

Box = tuple[float, float, float, float]


class OCR:
    """Text detection and recognition with RapidOCR (``pip install rapidocr onnxruntime``)."""

    def __init__(self):
        try:
            from rapidocr import RapidOCR
        except ImportError as e:
            raise ImportError("Reading the score bug needs RapidOCR: pip install rapidocr onnxruntime") from e
        self.engine = RapidOCR(params={"Global.log_level": "error"})

    def detect(self, image: np.ndarray) -> list[tuple[Box, str, float]]:
        """Every word in the image: (x1, y1, x2, y2), text, confidence."""
        # every flag explicitly: RapidOCR keeps the flags of the previous call
        r = self.engine(image, use_det=True, use_cls=False, use_rec=True, return_word_box=True)
        if getattr(r, "boxes", None) is None or not r.txts:
            return []
        out = []
        words = r.word_results if r.word_results and len(r.word_results) == len(r.txts) else None
        for i, (box, text, conf) in enumerate(zip(r.boxes, r.txts, r.scores)):
            ws = words[i] if words is not None else None
            if ws and all(w[2] is not None for w in ws) and "".join(w[0] for w in ws).replace(" ", "") == text.replace(" ", ""):
                for wt, wc, wb in ws:
                    b = np.asarray(wb, float)
                    out.append(((b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()), wt, float(wc)))
            else:
                out.extend(split_words(np.asarray(box, float), text, float(conf)))
        return out

    def read(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Text of each crop (recognition only)."""
        out = []
        for c in crops:
            r = self.engine(c, use_det=False, use_cls=False, use_rec=True, return_word_box=False)
            out.append((str(r.txts[0]) if r.txts else "", float(r.scores[0]) if r.scores else 0.0))
        return out


def split_words(box: np.ndarray, text: str, conf: float) -> list[tuple[Box, str, float]]:
    """A detected line "LAL 88 BOS 91" as one box per word, split by character position."""
    x1, y1, x2, y2 = box[:, 0].min(), box[:, 1].min(), box[:, 0].max(), box[:, 1].max()
    words, out, pos = text.split(), [], 0
    n = max(len(text), 1)
    for w in words:
        start = text.index(w, pos)
        pos = start + len(w)
        out.append(((x1 + (x2 - x1) * start / n, y1, x1 + (x2 - x1) * pos / n, y2), w, conf))
    return out


def make_ocr() -> Optional[OCR]:
    try:
        return OCR()
    except ImportError as e:
        log.warning("%s", e)
        return None


# --------------------------------------------------------------------------- layout

@dataclass
class Layout:
    """Where the score bug's fields are, in pixels of the video frame."""
    size: tuple[int, int]                                   # frame (width, height)
    fields: dict[str, list[float]]                          # name -> [x1, y1, x2, y2]
    region: list[int]                                       # the bug's bounding box
    orientation: str = "horizontal"                         # scores side by side, or "vertical" (stacked)
    timeout_marks: dict[str, list[list[float]]] = field(default_factory=dict)   # "a"/"b" -> mark boxes
    found_in: float = 0.0                                   # share of searched frames the bug was seen in
    reference: Optional[np.ndarray] = None                  # grey bug region, usual look
    stable: Optional[np.ndarray] = None                     # its pixels that never change (bool)
    mark_levels: dict[str, list[float]] = field(default_factory=dict)  # side -> [background, threshold] grey

    def to_dict(self) -> dict:
        return {"size": list(self.size), "fields": {k: [round(float(v), 1) for v in b] for k, b in self.fields.items()},
                "region": [int(v) for v in self.region], "orientation": self.orientation,
                "timeout_marks": {k: [[round(float(v), 1) for v in b] for b in bs] for k, bs in self.timeout_marks.items()},
                "found_in": round(float(self.found_in), 3)}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def kind_of(text: str) -> str:
    """clock, tenths (45.3: game or shot clock), int, period, team, word or other."""
    t = text.strip()
    if not t:
        return "other"
    if re.fullmatch(r"\d{1,2}:\d{2}", t):
        return "clock"
    if re.fullmatch(r":?\d{1,2}\.\d", t):
        return "tenths"
    if re.fullmatch(r"\d{1,3}", t):
        return "int"
    if re.search(r"[A-Za-z]", t) and parse_period(t) is not None:
        return "period"
    if parse_team(t):
        return "team"
    if re.fullmatch(r"[A-Za-z.'&-]{2,}", t) and re.search(r"[A-Za-z]", t):
        return "word"
    return "other"


@dataclass
class _Cluster:
    boxes: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    frames: set = field(default_factory=set)
    glyph_h: Optional[float] = None   # height of the text itself (a word box spans the whole line)

    @property
    def box(self):
        b = np.array(self.boxes)
        return np.median(b, axis=0)

    def kinds(self) -> dict[str, float]:
        ks = [kind_of(t) for t in self.texts]
        return {k: ks.count(k) / len(ks) for k in set(ks)}

    def values(self) -> list[int]:
        return [v for v in (parse_int(t) for t in self.texts) if v is not None]


def cluster_words(dets: list[list[tuple[Box, str, float]]], iou: float = 0.4) -> list[_Cluster]:
    """Group words found at the same place in different frames."""
    clusters: list[_Cluster] = []
    for f, words in enumerate(dets):
        for box, text, conf in words:
            if conf < 0.5:
                continue
            best, best_iou = None, iou
            for c in clusters:
                o = _iou(box, c.boxes[-1])
                if o >= best_iou:
                    best, best_iou = c, o
            if best is None:
                best = _Cluster()
                clusters.append(best)
            best.boxes.append(box)
            best.texts.append(text)
            best.frames.add(f)
    return clusters


def assign_fields(clusters: list[_Cluster], n_frames: int, min_share: float = 0.25) -> tuple[dict, str, list]:
    """({field name: cluster}, orientation, the recurring clusters) from text found in n_frames."""
    keep = [c for c in clusters if len(c.frames) >= max(2, min_share * n_frames)]
    if not keep:
        return {}, "horizontal", []
    k = {id(c): c.kinds() for c in keep}
    h = lambda c: c.glyph_h or (c.box[3] - c.box[1])
    ctr = lambda c: ((c.box[0] + c.box[2]) / 2, (c.box[1] + c.box[3]) / 2)
    fields: dict[str, _Cluster] = {}

    clocks = [c for c in keep if k[id(c)].get("clock", 0) + 0.5 * k[id(c)].get("tenths", 0) >= 0.5]
    if clocks:
        fields["game_clock"] = max(clocks, key=lambda c: (len(c.frames), len(set(c.texts))))
    periods = [c for c in keep if k[id(c)].get("period", 0) >= 0.5]
    if periods:
        fields["period"] = max(periods, key=lambda c: len(c.frames))
    used = {id(c) for c in fields.values()}
    ints = [c for c in keep if id(c) not in used and k[id(c)].get("int", 0) + k[id(c)].get("tenths", 0) >= 0.6]

    # the two scores: equal-height numbers aligned side by side or stacked, the biggest such pair
    best, best_s, orient = None, -1e9, "horizontal"
    for i, a in enumerate(ints):
        for b in ints[i + 1:]:
            ha, hb = h(a), h(b)
            if min(ha, hb) / max(ha, hb) < 0.8:
                continue
            (xa, ya), (xb, yb) = ctr(a), ctr(b)
            hm = (ha + hb) / 2
            if abs(ya - yb) < 0.5 * hm and abs(xa - xb) < 25 * hm:
                o, dist = "horizontal", abs(xa - xb) / hm
            elif abs(xa - xb) < 1.5 * hm and abs(ya - yb) < 3 * hm:
                o, dist = "vertical", abs(ya - yb) / hm
            else:
                continue
            va, vb = a.values(), b.values()
            small = np.mean([v <= 24 for v in va + vb]) if va + vb else 1.0
            s = min(len(a.frames), len(b.frames)) / n_frames + hm / 40 - 0.02 * dist - 0.5 * small
            if s > best_s:
                best, best_s, orient = (a, b), s, o
    if best:
        a, b = best
        if (orient == "horizontal" and ctr(a)[0] > ctr(b)[0]) or (orient == "vertical" and ctr(a)[1] > ctr(b)[1]):
            a, b = b, a
        fields["score_a"], fields["score_b"] = a, b
    used = {id(c) for c in fields.values()}

    # the shot clock: a number up to 24 near the game clock
    if "game_clock" in fields:
        g = fields["game_clock"]
        cands = []
        for c in keep:
            if id(c) in used:
                continue
            kk = k[id(c)]
            if kk.get("int", 0) + kk.get("tenths", 0) < 0.6:
                continue
            vals = c.values()
            if vals and np.mean([v <= 24 for v in vals]) < 0.8:
                continue
            d = np.hypot(ctr(c)[0] - ctr(g)[0], ctr(c)[1] - ctr(g)[1]) / max(h(g), 1)
            if d < 12:
                cands.append((d, c))
        if cands:
            fields["shot_clock"] = min(cands, key=lambda t: t[0])[1]
    used = {id(c) for c in fields.values()}

    # team labels: the nearest team code (or name) to each score
    for side in ("a", "b"):
        s = fields.get(f"score_{side}")
        if s is None:
            continue
        cands = [c for c in keep if id(c) not in used and (k[id(c)].get("team", 0) >= 0.5 or k[id(c)].get("word", 0) >= 0.5)]
        cands = [(np.hypot(ctr(c)[0] - ctr(s)[0], ctr(c)[1] - ctr(s)[1]) / max(h(s), 1), c) for c in cands]
        cands = [t for t in cands if t[0] < 8]
        if cands:
            c = min(cands, key=lambda t: (-(k[id(t[1])].get("team", 0) >= 0.5), t[0]))[1]
            fields[f"team_{side}"] = c
            used.add(id(c))
    return fields, orient, keep


def glyph_height(frames: list[np.ndarray], c: "_Cluster", k: int = 3) -> Optional[float]:
    """Median height of the text inside a cluster's box over a few frames that show it."""
    hs = []
    x1, y1, x2, y2 = (int(round(v)) for v in c.box)
    for f in sorted(c.frames)[:k]:
        g = cv2.cvtColor(frames[f][max(y1, 0):y2, max(x1, 0):x2], cv2.COLOR_BGR2GRAY)
        lo, hi = glyph_band(_ink(g), pad=0)
        if hi > lo:
            hs.append(hi - lo)
    return float(np.median(hs)) if hs else None


def find_layout(frames: list[np.ndarray], ocr: OCR, min_share: float = 0.25,
                progress: bool = True) -> Optional[Layout]:
    """The score bug's layout from frames spread over the video, or None if none was found."""
    if not frames:
        return None
    h, w = frames[0].shape[:2]
    dets = [ocr.detect(f) for f in tqdm(frames, desc="find score bug", disable=not progress)]
    clusters = cluster_words(dets)
    for c in clusters:
        if len(c.frames) >= max(2, min_share * len(frames)):
            c.glyph_h = glyph_height(frames, c)
    fields, orient, keep = assign_fields(clusters, len(frames), min_share)
    if "game_clock" not in fields and not ("score_a" in fields and "score_b" in fields):
        return None
    boxes = {}
    for name, c in fields.items():
        b = np.array(c.boxes)
        x1, x2 = np.percentile(b[:, 0], 10), np.percentile(b[:, 2], 90)   # wide enough for "9:59" and "10:00"
        y1, y2 = np.median(b[:, 1]), np.median(b[:, 3])
        boxes[name] = [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)]
    seen = [i for i in range(len(frames)) if sum(i in c.frames for c in fields.values()) >= min(2, len(fields))]
    used = {id(f) for f in fields.values()}
    # other text on the bug (records, "BONUS"): kept out of the timeout-mark search. Not "..."
    # and the like: that is OCR reading a row of timeout marks.
    words = [c.box for c in keep if id(c) not in used and any(re.search(r"[A-Za-z0-9]", t) for t in c.texts)]
    layout = make_layout((w, h), boxes, orient, [frames[i] for i in seen], other_text=words, tighten=True)
    layout.found_in = len(seen) / len(frames)
    return layout


def make_layout(size: tuple[int, int], boxes: dict[str, list[float]], orientation: str,
                frames_with_bug: list[np.ndarray], other_text=(), tighten: bool = False) -> Layout:
    """Layout from field boxes (found or given by hand), with the bug's usual look and its
    timeout marks learnt from frames that show it. tighten: shrink each box to the rows of its
    text (plus a margin), since a detected word box spans its whole line."""
    w, h = size
    boxes = {k: list(v) for k, v in boxes.items()}
    if tighten and frames_with_bug:
        med = np.median(np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_with_bug[:15]]), axis=0)
        med = med.astype(np.uint8)
        for k, b in boxes.items():
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            lo, hi = glyph_band(_ink(med[y1:y2, x1:x2]), pad=0, center=(y2 - y1) / 2)
            if hi - lo >= 4:
                m = 0.3 * (hi - lo)
                boxes[k] = [max(0.0, b[0] - m), max(0.0, y1 + lo - m), min(float(w), b[2] + m), min(float(h), y1 + hi + m)]
    hs = [b[3] - b[1] for b in boxes.values()]
    pad = int(round(max(hs) * 0.6)) if hs else 10
    arr = np.array(list(boxes.values()))
    region = [max(0, int(arr[:, 0].min()) - 3 * pad), max(0, int(arr[:, 1].min()) - pad),
              min(w, int(arr[:, 2].max()) + 3 * pad), min(h, int(arr[:, 3].max()) + pad)]
    layout = Layout(size, boxes, region, orientation)
    if frames_with_bug:
        x1, y1, x2, y2 = region
        crops = np.stack([cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) for f in frames_with_bug]).astype(np.int16)
        ref = np.median(crops, axis=0)
        near = (np.abs(crops - ref) < 20).mean(axis=0)
        text = np.zeros(ref.shape, bool)
        ref8 = ref.astype(np.uint8)
        for b in list(boxes.values()) + [list(t) for t in other_text]:
            bx1, by1 = max(int(b[0]) - x1 - 2, 0), max(int(b[1]) - y1 - 2, 0)
            bx2, by2 = max(int(np.ceil(b[2])) - x1 + 2, 0), max(int(np.ceil(b[3])) - y1 + 2, 0)
            lo, hi = glyph_band(_ink(ref8[by1:by2, bx1:bx2]))
            text[by1 + lo:by1 + hi, bx1:bx2] = True
        layout.reference = ref.astype(np.uint8)
        layout.stable = (near >= 0.85) & ~text
        lo_v, hi_v = np.percentile(crops, 10, axis=0), np.percentile(crops, 90, axis=0)
        two_level = ((np.abs(crops - lo_v) < 20) | (np.abs(crops - hi_v) < 20)).mean(axis=0) >= 0.8
        layout.timeout_marks, layout.mark_levels = find_timeout_marks(crops, text, region, boxes, orientation,
                                                                      steady=two_level)
    return layout


def _ink(gray: np.ndarray) -> np.ndarray:
    """Text pixels of a crop: the minority side of an Otsu threshold (light or dark text)."""
    if gray.size < 4:
        return np.zeros(gray.shape, bool)
    _, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (bw == 0) if bw.mean() > 0.5 else (bw == 1)


def glyph_band(ink: np.ndarray, pad: int = 2, center: Optional[float] = None) -> tuple[int, int]:
    """Rows (start, end) of the text inside a word box: the run of ink rows holding most ink, or
    the one nearest ``center`` (a row). A word box spans the whole line of the bug, which can
    include timeout marks under the text or the edge of the next line."""
    if not ink.size:
        return 0, 0
    rows = ink.sum(axis=1)
    has = rows > max(1, 0.02 * ink.shape[1])
    runs, i = [], 0
    while i < len(rows):
        if not has[i]:
            i += 1
            continue
        j = i
        while j < len(rows) and has[j]:
            j += 1
        runs.append((i, j))
        i = j
    if not runs:
        return 0, len(rows)
    if center is None:
        best = max(runs, key=lambda r: rows[r[0]:r[1]].sum())
    else:
        best = min(runs, key=lambda r: (0 if r[0] <= center < r[1] else min(abs(r[0] - center), abs(r[1] - center)),
                                        -rows[r[0]:r[1]].sum()))
    return max(best[0] - pad, 0), min(best[1] + pad, len(rows))


def layout_from_fractions(fields: dict[str, list[float]], size: tuple[int, int], frames: list[np.ndarray]) -> Layout:
    """Layout from boxes given by hand as fractions of the frame (game_state.fields)."""
    w, h = size
    boxes = {k: [b[0] * w, b[1] * h, b[2] * w, b[3] * h] for k, b in fields.items()}
    orient = "horizontal"
    if "score_a" in boxes and "score_b" in boxes:
        a, b = boxes["score_a"], boxes["score_b"]
        if abs((a[0] + a[2]) - (b[0] + b[2])) < abs((a[1] + a[3]) - (b[1] + b[3])):
            orient = "vertical"
    layout = make_layout(size, boxes, orient, frames)
    if layout.stable is not None:   # keep only frames that look like the median (the bug on screen)
        on = [f for f in frames if presence(f, layout) >= 0.7]
        if len(on) >= 3:
            layout = make_layout(size, boxes, orient, on)
    layout.found_in = 1.0
    return layout


# --------------------------------------------------------------------------- timeout marks

def find_timeout_marks(crops: np.ndarray, text_mask: np.ndarray, region, boxes: dict, orientation: str,
                       steady: Optional[np.ndarray] = None):
    """Rows of 2-7 equal, solid, evenly spaced marks next to each team: ({"a": mark boxes, ...},
    {"a": [background grey, threshold grey], ...}). A mark counts as a timeout left when it
    stands out from the bug's background more than the threshold. Marks lit at any time show in
    the brightest (bright marks) or darkest (dark marks) value of each pixel over the frames.
    Accepted only on both sides with marks of the same size (bug designs are symmetric)."""
    x1, y1 = region[0], region[1]
    score_h = float(np.mean([b[3] - b[1] for k, b in boxes.items() if k.startswith("score")] or [20]))
    found = {}
    for bright in (True, False):
        best = {}
        img = (crops.max(axis=0) if bright else crops.min(axis=0)).astype(np.uint8)
        local = cv2.medianBlur(img, 31).astype(np.float32)     # the bug's background around each pixel
        img = img.astype(np.float32)
        bw = ((img - local) > 25) if bright else ((local - img) > 25)
        bw &= ~text_mask
        n, _, stats, _ = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8)
        comps = [tuple(int(v) for v in stats[i][:4]) for i in range(1, n)
                 if stats[i][4] >= 4 and stats[i][3] <= 0.8 * score_h and stats[i][2] <= 2.5 * score_h
                 and stats[i][4] / (stats[i][2] * stats[i][3]) >= 0.6
                 and (steady is None or steady[stats[i][1]:stats[i][1] + stats[i][3],
                                              stats[i][0]:stats[i][0] + stats[i][2]].mean() >= 0.8)]
        for row in _rows(comps):
            cx = np.mean([c[0] + c[2] / 2 for c in row]) + x1
            cy = np.mean([c[1] + c[3] / 2 for c in row]) + y1
            dist = {}
            for side in ("a", "b"):
                s = boxes.get(f"team_{side}") or boxes.get(f"score_{side}")
                if s is not None:
                    dist[side] = np.hypot(cx - (s[0] + s[2]) / 2, cy - (s[1] + s[3]) / 2) / score_h
            if not dist:
                continue
            side = min(dist, key=dist.get)
            if dist[side] < 6 and (side not in best or dist[side] < best[side][0]):
                bg = float(np.median([local[c[1]:c[1] + c[3], c[0]:c[0] + c[2]].mean() for c in row]))
                best[side] = (dist[side], [[c[0] + x1, c[1] + y1, c[0] + c[2] + x1, c[1] + c[3] + y1] for c in row], bg)
        if "a" in best and "b" in best:     # a bug's design is symmetric: marks on both sides, same size
            sa = np.median([[m[2] - m[0], m[3] - m[1]] for m in best["a"][1]], axis=0)
            sb = np.median([[m[2] - m[0], m[3] - m[1]] for m in best["b"][1]], axis=0)
            if np.all(np.abs(sa - sb) <= np.maximum(1.5, 0.3 * np.maximum(sa, sb))):
                found = best
                break
    marks, levels = {}, {}
    for side, (_, row, bg) in found.items():
        contrast = np.abs(np.array([_mark_values(crops, m, region) for m in row]) - bg)   # (marks, frames)
        on, off = np.percentile(contrast, 90), np.percentile(contrast, 10)
        if on < 25:
            continue
        thr = (on + off) / 2 if on - off >= 25 else on / 2   # never changed: all lit
        marks[side], levels[side] = row, [bg, float(thr)]
    return marks, levels


def _rows(comps: list[tuple]) -> list[list[tuple]]:
    """Groups of 2-7 components (x, y, w, h) on one line, of equal size and evenly spaced."""
    comps = sorted(comps, key=lambda c: (c[1] + c[3] / 2, c[0]))
    rows, used = [], set()
    for i, c in enumerate(comps):
        if i in used:
            continue
        cy, cw, ch = c[1] + c[3] / 2, c[2], c[3]
        line = sorted((j for j, d in enumerate(comps) if j not in used
                       and abs(d[1] + d[3] / 2 - cy) <= max(1.5, 0.3 * ch)
                       and 0.7 <= d[3] / ch <= 1.4 and 0.6 <= d[2] / cw <= 1.6), key=lambda j: comps[j][0])
        runs = [[line[0]]]
        for j in line[1:]:
            run = runs[-1]
            gap = comps[j][0] - comps[run[-1]][0]
            prev = comps[run[-1]][0] - comps[run[-2]][0] if len(run) >= 2 else None
            if gap > 4 * max(cw, ch) or (prev and not 0.7 <= gap / prev <= 1.4):
                runs.append([j])
            else:
                run.append(j)
        for run in runs:
            if 2 <= len(run) <= 7:
                rows.append([comps[j] for j in run])
                used.update(run)
    return rows


def _mark_values(crops: np.ndarray, box, region) -> np.ndarray:
    """Mean grey of one mark in every crop."""
    x1, y1 = int(round(box[0])) - region[0], int(round(box[1])) - region[1]
    x2, y2 = int(round(box[2])) - region[0], int(round(box[3])) - region[1]
    return crops[:, y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)].reshape(len(crops), -1).mean(axis=1)


def count_lit(gray_region: np.ndarray, layout: Layout, side: str) -> Optional[int]:
    """Timeout marks lit on one side of the bug in one frame."""
    marks, level = layout.timeout_marks.get(side), layout.mark_levels.get(side)
    if not marks or not level:
        return None
    bg, thr = level
    g = gray_region[None].astype(np.int16)
    vals = np.array([_mark_values(g, m, layout.region)[0] for m in marks])
    return int((np.abs(vals - bg) > thr).sum())


# --------------------------------------------------------------------------- reading

def presence(frame: np.ndarray, layout: Layout) -> float:
    """Share of the bug's never-changing pixels that look as usual (about 1 when the bug is on
    screen, low when it is hidden)."""
    if layout.reference is None or layout.stable is None or layout.stable.sum() < 30:
        return 1.0
    x1, y1, x2, y2 = layout.region
    g = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.int16)
    if g.shape != layout.reference.shape:
        return 0.0
    return float((np.abs(g - layout.reference.astype(np.int16))[layout.stable] < 30).mean())


def _crop(frame: np.ndarray, box, pad: float = 0.15) -> np.ndarray:
    x1, y1, x2, y2 = box
    p = pad * (y2 - y1)
    h, w = frame.shape[:2]
    a, b = max(0, int(x1 - p)), max(0, int(y1 - p))
    c, d = min(w, int(np.ceil(x2 + p))), min(h, int(np.ceil(y2 + p)))
    crop = frame[b:d, a:c]
    if crop.shape[0] and crop.shape[0] < 32:
        s = 32 / crop.shape[0]
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    return crop


def _signature(crop: np.ndarray) -> np.ndarray:
    """Binarised, size-normalised crop: the key of the OCR cache (equal bits, equal text)."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (max(8, int(32 * g.shape[1] / max(g.shape[0], 1))), 32), interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(g, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 0.5:   # text is the minority: make it 1 whatever its polarity
        bw = 1 - bw
    return bw.astype(bool)


def _norm_gray(crop: np.ndarray) -> np.ndarray:
    """Grey crop scaled so the text's contrast is 1, for comparing crops across frames."""
    g = (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop).astype(np.float32)
    lo, hi = np.percentile(g, 5), np.percentile(g, 95)
    return (g - lo) / max(hi - lo, 20.0)


def changed(a: Optional[np.ndarray], b: np.ndarray, threshold: float = 0.3) -> bool:
    """Whether a field crop shows something else than before: the largest 3x3-averaged difference
    of the contrast-normalised crops. On synthetic bugs (JPEG quality 50 to 80) unchanged text
    stays under 0.02 and a changed digit is over 0.5."""
    if a is None or a.shape != b.shape:
        return True
    return float(cv2.blur(np.abs(a - b), (3, 3)).max()) > threshold


def read_bug(frames: Iterable[tuple[int, int, np.ndarray]], layout: Layout, ocr: OCR, min_conf: float = 0.5,
             min_presence: float = 0.6, total: Optional[int] = None, progress: bool = True) -> pd.DataFrame:
    """One row per (sample, frame, image): present, presence and the text of every field (None
    when not read). OCR runs only for crops that changed since the field was last read."""
    last: dict[str, tuple[np.ndarray, str, float]] = {}
    cache: dict[tuple, tuple[str, float]] = {}
    rows, n_ocr = [], 0
    for sample, f, img in tqdm(frames, total=total, desc="read score bug", disable=not progress):
        p = presence(img, layout)
        row = {"sample": sample, "frame": f, "present": p >= min_presence, "presence": round(p, 3)}
        if row["present"]:
            todo, crops = [], []
            for name, box in layout.fields.items():
                crop = _crop(img, box, pad=0.0)
                if not crop.size:
                    continue
                g = _norm_gray(crop)
                prev = last.get(name)
                if prev is not None and not changed(prev[0], g):
                    row[name], row[f"{name}_conf"] = prev[1], prev[2]
                    continue
                sig = _signature(crop)
                key = (name, sig.shape, np.packbits(sig).tobytes())
                if key in cache:
                    text, conf = cache[key]
                    row[name], row[f"{name}_conf"] = text, conf
                    last[name] = (g, text, conf)
                    continue
                todo.append((name, g, key))
                crops.append(crop)
            if crops:
                n_ocr += len(crops)
                for (name, g, key), (text, conf) in zip(todo, ocr.read(crops)):
                    text = text.strip()
                    cache[key] = (text, conf)
                    last[name] = (g, text, conf)
                    row[name], row[f"{name}_conf"] = text, conf
            if layout.timeout_marks:
                x1, y1, x2, y2 = layout.region
                g = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                for side in layout.timeout_marks:
                    row[f"timeouts_{side}"] = count_lit(g, layout, side)
        rows.append(row)
    df = pd.DataFrame(rows)
    for name in list(layout.fields) + [f"timeouts_{s}" for s in layout.timeout_marks]:
        if name not in df:
            df[name] = None
        if f"{name}_conf" in df:
            df.loc[df[f"{name}_conf"] < min_conf, name] = None
    df.attrs["ocr_calls"] = n_ocr
    return df


# --------------------------------------------------------------------------- video level

def sample_frames(video: str | Path, k: int, skip: float = 0.02) -> list[np.ndarray]:
    """k frames spread evenly over the video (seeking, so a long game is not decoded in full)."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    if n <= 0:
        cap.release()
        return out
    for i in np.linspace(skip * n, (1 - skip) * n - 1, min(k, n)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            out.append(frame)
    cap.release()
    return out


def read_video(video: str | Path, cfg, fps: float, n_frames: int, hz: float, ocr: Optional[OCR] = None,
               stride: int = 1) -> dict:
    """Find the bug and read it at every output sample. {"layout": Layout, "reads": DataFrame,
    "note": why nothing was read}. cfg: config.GameState."""
    from .video import iter_frames_at
    ocr = ocr or make_ocr()
    if ocr is None:
        return {"layout": None, "reads": None, "note": "rapidocr is not installed (pip install rapidocr onnxruntime)"}
    frames = sample_frames(video, cfg.layout_frames)
    if not frames:
        return {"layout": None, "reads": None, "note": "could not read frames"}
    h, w = frames[0].shape[:2]
    if cfg.fields:
        layout = layout_from_fractions(cfg.fields, (w, h), frames)
    else:
        layout = find_layout(frames, ocr)
    if layout is None:
        return {"layout": None, "reads": None, "note": "no score bug found"}
    log.info("score bug: %s", layout.to_dict())
    n_samples = len(np.arange(0, (n_frames - 1) / fps + 1e-9, 1.0 / hz)) if n_frames else 0
    want = {}
    for s in range(n_samples):
        want.setdefault(int(min(round(s / hz * fps), n_frames - 1)), []).append(s)

    def gen():
        for f, img in iter_frames_at(video, want, stride):
            for s in want[f]:
                yield s, f, img

    reads = read_bug(gen(), layout, ocr, total=n_samples)
    return {"layout": layout, "reads": reads, "note": ""}


def draw_layout(frame: np.ndarray, layout: Layout) -> np.ndarray:
    """The frame with the bug's fields boxed and named (scorebug_layout.png)."""
    img = frame.copy()
    for name, b in layout.fields.items():
        c = (0, 255, 0) if name in NUMERIC_FIELDS else (255, 200, 0)
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2)
        cv2.putText(img, name, (int(b[0]), max(12, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    for side, marks in layout.timeout_marks.items():
        for m in marks:
            cv2.rectangle(img, (int(m[0]) - 1, int(m[1]) - 1), (int(m[2]) + 1, int(m[3]) + 1), (255, 0, 255), 1)
    x1, y1, x2, y2 = layout.region
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
    return img
