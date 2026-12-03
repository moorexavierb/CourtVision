"""Split player tracks into two teams by jersey colour, and spot referees the detector missed.

Why the first version mixed the teams up: it split each torso crop into two colours with KMeans
and called the one owning the crop's corners "background". A torso crop is mostly shirt, so the
corners were often shirt too, and the colour it returned was the skin or the floor between the
arms. Both teams then looked alike and the split followed skin tone or lighting instead.

How it works now:

1. Crops (``sample_frames``, ``describe``). Each player and referee track is cut into
   ``crops_per_track`` stretches (one every ``crops_every`` frames on long tracks) and each gives
   a frame where nobody standing in front (feet lower in the picture) covers more than
   ``max_occlusion`` of the torso, or the least covered one. The crop is the middle half of the box
   between the shoulders and the waist, where the shirt is.
2. Colour words (``Palette``). Pixels are converted to CIELAB, a perceptual space (equal distances
   look equally different), with lightness at half weight so shading across one shirt counts less
   than a change of colour. A palette of ``palette_size`` colours is learnt from all torso pixels
   plus floor pixels sampled around the players' feet. A palette colour at least twice as common on
   the floor as in torsos is floor (wood, paint, lines showing between arm and body) and is ignored.
   Each crop becomes a histogram over the remaining colours.
3. Two teams (``assign_teams``). Each track's mean histogram (square-rooted, so distances are
   Hellinger distances between colour distributions) is clustered into two groups, weighted by how
   many clear crops back it. Then each colour is weighted by how well it separates the two groups (Fisher
   ratio: the gap between the groups over the spread within them) and the split is redone until it
   is stable. Skin, numbers and trim show up on both teams, so they get almost no weight; the
   jersey colours get nearly all of it. Only tracks that are on the court most of the time
   (``min_on_court``) shape the split, so a coach in a suit or a fan can't pull it, and a lone
   outlier track can't become a "team" of its own.
4. Per-track vote. Every crop is classified on its own and votes for its track, weighted by how
   much of the torso is visible; the margin times the mean visibility is the track's confidence.
   ``split_team_switches`` uses the same per-crop labels to find tracks that change team mid-way
   (an ID swap at a crossing).
5. Referees. When the detector found referees, the split gets a third group pinned to their
   colours, and a track called a player that is much closer to it (``referee_ratio``) than to
   either team becomes a referee. Without the pin, two referees tagged as players can stand out
   more than the teams do and pass for a team.

Team 0 is the team with the lighter jersey, so a matchup gets the same team numbers on every clip.

ID switches across teams: when two players of different teams cross, the tracker can hand one's id
to the other. That track's crops then show one team's jersey before the crossing and the other's
after. ``split_team_switches`` finds such tracks (a clean change point in the per-crop labels, at
least ``min_side`` crops on each side) and splits them at the frame where the track's box overlaps
another player most (where the swap happened), so relinking can join each half to the right
player. Swaps between teammates look the same in colour and are not caught here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Union

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from tqdm.auto import tqdm

L_WEIGHT = 0.5                      # lightness weight in the colour space (shading matters less than hue)
TORSO = (0.16, 0.50, 0.25, 0.75)    # torso crop inside a player box: top, bottom, left, right (fractions)
THUMB = (48, 96)                    # (w, h) of the crop thumbnails kept for team_sheet
MIN_BOX = (10, 24)                  # (w, h) in pixels: smaller boxes give no usable crop
MIN_PIXELS, MIN_KEPT = 15, 0.2      # a crop needs this many shirt pixels, and this share of its pixels
MAX_PIXELS = 800                    # pixels kept per crop (a random sample of bigger crops)


# ------------------------------------------------------------------ crops


def _frame_groups(frames: np.ndarray):
    """(frame, row positions) for each frame present, without a pandas groupby per call."""
    if len(frames) == 0:
        return
    order = np.argsort(frames, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(frames[order])) + 1):
        yield int(frames[idx[0]]), idx


def torso_region(boxes) -> np.ndarray:
    """(N, 4) torso rectangles for (N, 4) boxes x1 y1 x2 y2."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    top, bottom, left, right = TORSO
    return np.column_stack([b[:, 0] + left * w, b[:, 1] + top * h, b[:, 0] + right * w, b[:, 1] + bottom * h])


def box_occlusion(tracks: pd.DataFrame) -> np.ndarray:
    """Per row of a tracks table: the share of the box's torso covered by boxes in front of it (on
    the same frame, with their feet lower in the picture, so nearer the camera)."""
    out = np.zeros(len(tracks))
    if tracks.empty:
        return out
    b = tracks[["x1", "y1", "x2", "y2"]].to_numpy(float)
    t = torso_region(b)
    area = np.maximum((t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]), 1e-9)
    for _, idx in _frame_groups(tracks.frame.to_numpy()):
        if len(idx) < 2:
            continue
        bb, tt = b[idx], t[idx]
        iw = np.clip(np.minimum(tt[:, None, 2], bb[None, :, 2]) - np.maximum(tt[:, None, 0], bb[None, :, 0]), 0, None)
        ih = np.clip(np.minimum(tt[:, None, 3], bb[None, :, 3]) - np.maximum(tt[:, None, 1], bb[None, :, 1]), 0, None)
        front = bb[None, :, 3] > bb[:, None, 3]
        out[idx] = np.clip((iw * ih * front).sum(1) / area[idx], 0, 1)
    return out


def sample_frames(tracks: pd.DataFrame, per_track: int = 12, every: int = 60, max_per_track: int = 40,
                  max_occlusion: float = 0.3, roles=("player",)) -> dict[int, list[int]]:
    """{track_id: frames to sample}: per_track frames, or one every `every` frames on long tracks
    (up to max_per_track). The track is cut into that many consecutive stretches and each gives one
    frame: the middle one of those whose torso is covered less than max_occlusion by someone in
    front, else the least covered. So the samples span the whole track (a team switch is not
    missed) and avoid blocked views where they can; blocked ones still taken count for less later."""
    sel = tracks.role.isin(roles).to_numpy()
    if not sel.any():
        return {}
    t = tracks[sel]
    occ = box_occlusion(tracks)[sel]
    out = {}
    tids, frames = t.track_id.to_numpy(), t.frame.to_numpy()
    order = np.argsort(tids, kind="stable")
    for idx in np.split(order, np.flatnonzero(np.diff(tids[order])) + 1):
        idx = idx[np.argsort(frames[idx], kind="stable")]
        fs, o = frames[idx], occ[idx]
        k = min(len(fs), max(per_track, min(max_per_track, len(fs) // max(every, 1))))
        edges = np.linspace(0, len(fs), k + 1).astype(int)
        picks = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                pos = np.arange(a, b)
                score = np.where(o[pos] <= max_occlusion, 0.0, o[pos]) + 1e-3 * np.abs(pos - (a + b - 1) / 2) / len(fs)
                picks.append(int(fs[pos[np.argmin(score)]]))
        out[int(tids[idx[0]])] = sorted(set(picks))
    return out


def to_lab(bgr: np.ndarray) -> np.ndarray:
    """(N, 3) colour features: CIELAB (L 0-100, a, b) with L scaled by L_WEIGHT."""
    px = np.asarray(bgr, np.uint8).reshape(-1, 1, 3).astype(np.float32) / 255.0
    if not len(px):   # e.g. no floor showing around the players in a frame
        return np.zeros((0, 3), np.float32)
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    lab[:, 0] *= L_WEIGHT
    return lab


def torso_pixels(frame: np.ndarray, box) -> Optional[np.ndarray]:
    """BGR pixels (N, 3) of the torso crop of one box, or None if the box is too small."""
    x1, y1, x2, y2 = map(float, box)
    if x2 - x1 < MIN_BOX[0] or y2 - y1 < MIN_BOX[1]:
        return None
    tx1, ty1, tx2, ty2 = torso_region([x1, y1, x2, y2])[0]
    H, W = frame.shape[:2]
    c = frame[max(int(ty1), 0):min(int(round(ty2)), H), max(int(tx1), 0):min(int(round(tx2)), W)]
    return c.reshape(-1, 3) if c.size >= 3 * 16 else None


def thumbnail(frame: np.ndarray, box) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    c = frame[max(y1, 0):min(y2, H), max(x1, 0):min(x2, W)]
    return cv2.resize(c, THUMB, interpolation=cv2.INTER_AREA) if c.size else None


def floor_pixels(frame: np.ndarray, boxes: np.ndarray, rng: np.random.Generator, per_box: int = 60) -> np.ndarray:
    """BGR pixels (N, 3) of the floor around the players: points beside and below each box's lower
    part (what shows between an arm and the body), outside every person box."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if not len(boxes):
        return np.zeros((0, 3), np.uint8)
    H, W = frame.shape[:2]
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    lo = np.column_stack([boxes[:, 0] - 0.75 * w, boxes[:, 1] + 0.35 * h])
    hi = np.column_stack([boxes[:, 2] + 0.75 * w, boxes[:, 3] + 0.10 * h])
    pts = (lo[:, None] + rng.random((len(boxes), per_box, 2)) * (hi - lo)[:, None]).reshape(-1, 2)
    inside = ((pts[:, None, 0] >= boxes[None, :, 0] - 2) & (pts[:, None, 0] <= boxes[None, :, 2] + 2)
              & (pts[:, None, 1] >= boxes[None, :, 1] - 2) & (pts[:, None, 1] <= boxes[None, :, 3] + 2)).any(1)
    pts = pts[~inside & (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)].astype(int)
    return frame[pts[:, 1], pts[:, 0]]


# ------------------------------------------------------------------ colour words


@dataclass
class Palette:
    """Colour words: centres (k, 3) in to_lab space; floor marks the words that are floor."""
    centres: np.ndarray
    floor: np.ndarray

    @classmethod
    def fit(cls, torso: np.ndarray, floor: np.ndarray, k: int = 24, floor_ratio: float = 2.0,
            seed: int = 0) -> "Palette":
        rng = np.random.default_rng(seed)
        pick = lambda X, m: X[rng.choice(len(X), m, replace=False)] if len(X) > m else X
        t, f = pick(torso, 40000), pick(floor.reshape(-1, 3), 20000)
        X = np.concatenate([t, f]).astype(np.float32)
        k = max(1, min(k, len(np.unique(np.round(X, 1), axis=0))))
        words = KMeans(k, n_init=2, random_state=seed).fit(X)
        lab = words.labels_
        pt = np.bincount(lab[:len(t)], minlength=k) / max(len(t), 1)
        pf = np.bincount(lab[len(t):], minlength=k) / max(len(f), 1)
        is_floor = (pf > floor_ratio * pt) if len(f) else np.zeros(k, bool)
        if pt[~is_floor].sum() < 0.3:    # nearly everything in the torsos looks like floor: trust nothing
            is_floor[:] = False
        return cls(words.cluster_centers_.astype(np.float32), is_floor)

    def words(self, X: np.ndarray) -> np.ndarray:
        d = (X ** 2).sum(1)[:, None] - 2 * X @ self.centres.T + (self.centres ** 2).sum(1)[None]
        return np.argmin(d, axis=1)

    def histogram(self, X: np.ndarray) -> tuple[np.ndarray, int, float]:
        """(square-rooted histogram over the non-floor words, shirt pixels, their share of the crop)."""
        counts = np.bincount(self.words(X), minlength=len(self.centres)).astype(float)
        counts[self.floor] = 0
        n = int(counts.sum())
        h = counts / n if n else counts
        return np.sqrt(h), n, n / max(len(X), 1)

    def lab8(self, word: int) -> np.ndarray:
        """A word's colour as OpenCV 8-bit LAB (what team_bgr takes)."""
        L, a, b = self.centres[word]
        return np.array([L / L_WEIGHT * 255 / 100, a + 128, b + 128])


@dataclass
class TeamSamples:
    palette: Optional[Palette]
    crops: dict = field(default_factory=dict)    # {track_id: [(frame, sqrt histogram, thumbnail, visibility)]}
    roles: dict = field(default_factory=dict)    # {track_id: player | referee}
    skipped: int = 0                             # crops with too little shirt showing


def describe(frames: Union[dict, Iterable], tracks: pd.DataFrame, plan: dict[int, list[int]],
             palette_size: int = 24, seed: int = 0) -> TeamSamples:
    """Colour histograms of the planned crops. frames: {frame: image} or an iterable of (frame,
    image) pairs (streamed, so a long video never sits in memory); plan from sample_frames."""
    want: dict[int, list[int]] = {}
    thumbs = set()   # three thumbnails per track (start, middle, end) are enough for team_sheet
    for tid, fs in plan.items():
        for f in fs:
            want.setdefault(int(f), []).append(int(tid))
        if fs:
            thumbs |= {(int(fs[i]), int(tid)) for i in np.linspace(0, len(fs) - 1, 3).astype(int)}
    roles = tracks.drop_duplicates("track_id").set_index("track_id").role.to_dict()
    people = tracks[tracks.frame.isin(list(want))]
    by_frame = {f: people.iloc[idx] for f, idx in _frame_groups(people.frame.to_numpy())}
    vis = dict(zip(zip(people.frame.astype(int), people.track_id.astype(int)), 1 - box_occlusion(people)))
    rng = np.random.default_rng(seed)
    raw, floor, torso = {}, [], []
    for f, img in tqdm(frames.items() if isinstance(frames, dict) else frames, total=len(want),
                       desc="team colours (frames)", disable=len(want) < 500, mininterval=2):
        f = int(f)
        if f not in want or f not in by_frame:
            continue
        g = by_frame[f]
        boxes = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        floor.append(to_lab(floor_pixels(img, boxes, rng)))
        box_of = dict(zip(g.track_id.astype(int), boxes))
        for tid in want[f]:
            if tid not in box_of or (px := torso_pixels(img, box_of[tid])) is None:
                continue
            if len(px) > MAX_PIXELS:   # plenty for a histogram, and a full game's crops stay small
                px = px[rng.choice(len(px), MAX_PIXELS, replace=False)]
            X = to_lab(px)
            thumb = thumbnail(img, box_of[tid]) if (f, tid) in thumbs else None
            raw.setdefault(tid, []).append((f, X, thumb, vis.get((f, tid), 1.0)))
            torso.append(X[rng.choice(len(X), min(len(X), 300), replace=False)])
    if not torso:
        return TeamSamples(None, {}, roles)
    palette = Palette.fit(np.concatenate(torso), np.concatenate(floor) if floor else np.zeros((0, 3)),
                          palette_size, seed=seed)
    crops, skipped = {}, 0
    for tid, items in raw.items():
        scored = [(f, *palette.histogram(X), thumb, v) for f, X, thumb, v in items]
        good = [(f, h, th, v) for f, h, n, share, th, v in scored if n >= MIN_PIXELS and share >= MIN_KEPT]
        skipped += len(scored) - len(good)
        if not good:   # every crop was mostly floor or tiny: keep the best one rather than no team at all
            f, h, n, share, th, v = max(scored, key=lambda s: s[2])
            good = [(f, h, th, v)] if n >= 5 else []
        if good:
            crops[tid] = good
    return TeamSamples(palette, crops, roles, skipped)


# ------------------------------------------------------------------ two teams


def _wmean(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (X * w[:, None]).sum(0) / max(w.sum(), 1e-12)


def _fisher(X: np.ndarray, labels: np.ndarray, w: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    """Per colour word: (gap between the two groups' means)^2 / (sum of their variances), mean 1."""
    m = [_wmean(X[labels == c], w[labels == c]) for c in (0, 1)]
    v = [_wmean((X[labels == c] - m[c]) ** 2, w[labels == c]) for c in (0, 1)]
    F = (m[0] - m[1]) ** 2 / (v[0] + v[1] + eps)
    return F * len(F) / F.sum() if F.sum() > 0 else np.ones(len(F))


@dataclass
class TeamModel:
    """Classifies square-rooted colour histograms into team 0 or 1."""
    weights: np.ndarray     # (k,) per colour word
    centres: np.ndarray     # (2, k) team centres, in the weighted space

    def distances(self, X: np.ndarray) -> np.ndarray:
        Z = np.atleast_2d(X) * np.sqrt(self.weights)
        return np.linalg.norm(Z[:, None] - self.centres[None], axis=2)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.argmin(self.distances(X), axis=1)


def fit_two_teams(X: np.ndarray, w: np.ndarray, min_share: float = 0.15, max_iter: int = 8
                  ) -> tuple[np.ndarray, TeamModel, np.ndarray]:
    """Split track histograms X (n, k) into two groups. Returns (labels, model, inlier mask).

    A cluster holding under min_share of the weight is an outlier (a coach, a fan, a bad track),
    not a team: it is set aside and the split redone, at most twice."""
    keep = np.ones(len(X), bool)
    km = None
    for _ in range(3):
        km = KMeans(2, n_init=20, random_state=0).fit(X[keep], sample_weight=w[keep])
        share = np.bincount(km.labels_, weights=w[keep], minlength=2) / w[keep].sum()
        if share.min() >= min_share or keep.sum() < 6:
            break
        small = np.flatnonzero(keep)[km.labels_ == int(np.argmin(share))]
        keep[small] = False
    labels = km.labels_.copy()
    Xi, wi = X[keep], w[keep]
    weights = np.ones(X.shape[1])
    for _ in range(max_iter):
        if min(np.bincount(labels, minlength=2)) == 0:
            break
        weights = _fisher(Xi, labels, wi)
        Z = Xi * np.sqrt(weights)
        init = np.stack([_wmean(Z[labels == c], wi[labels == c]) for c in (0, 1)])
        new = KMeans(2, init=init, n_init=1).fit(Z, sample_weight=wi).labels_
        if min(np.bincount(new, minlength=2)) == 0 or (new == labels).all():
            break
        labels = new
    Z = Xi * np.sqrt(weights)
    centres = np.stack([_wmean(Z[labels == c], wi[labels == c]) for c in (0, 1)])
    model = TeamModel(weights, centres)
    return model(X), model, keep


def _anchored_kmeans(X: np.ndarray, w: np.ndarray, anchor: np.ndarray, n_init: int = 20, iters: int = 50,
                     seed: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    """Weighted k-means with three groups, the third pinned at anchor. Returns (labels with 2 for
    the anchor's group, the two free centres). The run with the least within-group spread wins."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        # k-means++ seeding, with the anchor already placed
        C = [anchor]
        for _ in range(2):
            d2 = np.min([((X - c) ** 2).sum(1) for c in C], axis=0) * w
            C.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        C = np.stack([C[1], C[2], anchor])
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(2), axis=1)
            new = C.copy()
            for c in (0, 1):
                if (lab == c).any():
                    new[c] = _wmean(X[lab == c], w[lab == c])
            if np.allclose(new, C):
                break
            C = new
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(2), axis=1)
        cost = float((((X - C[lab]) ** 2).sum(1) * w).sum())
        if best is None or cost < best[0]:
            best = (cost, lab, [C[0], C[1]])
    return best[1], best[2]


def _silhouette(Z: np.ndarray, labels: np.ndarray, max_points: int = 2000, seed: int = 0) -> Optional[float]:
    """Mean silhouette: 1 = the two groups are far apart, 0 = they overlap. On more than max_points
    tracks (a full game has thousands) it is the mean over a fixed random sample of them."""
    if len(Z) < 3 or min(np.bincount(labels, minlength=2)) < 2:
        return None
    if len(Z) > max_points:
        pick = np.sort(np.random.default_rng(seed).choice(len(Z), max_points, replace=False))
        Z, labels = Z[pick], labels[pick]
        if min(np.bincount(labels, minlength=2)) < 2:
            return None
    sq = (Z ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0))
    np.fill_diagonal(D, 0.0)
    s = []
    for i in range(len(Z)):
        own = labels == labels[i]
        a = D[i, own & (np.arange(len(Z)) != i)].mean()
        b = D[i, ~own].mean()
        s.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(s))


def _hex(lab8: np.ndarray) -> str:
    b, g, r = cv2.cvtColor(np.clip(lab8, 0, 255).astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_LAB2BGR)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class Teams:
    team_of: dict[int, int]                 # player track -> 0 or 1
    confidence: dict[int, float]            # vote margin of the track's crops, 0 (split) to 1 (unanimous)
    colors: Optional[np.ndarray]            # (2, 3) jersey colours as OpenCV 8-bit LAB (team_bgr)
    referees: list[int]                     # tracks the detector calls players that dress like the referees
    crops: dict                             # {track_id: [(frame, sqrt histogram, thumbnail)]}
    model: Optional[TeamModel]
    summary: dict = field(default_factory=dict)

    def classify(self, X: np.ndarray) -> np.ndarray:
        return self.model(X)


def assign_teams(crops: dict, roles: dict, on_court: Optional[dict] = None, palette: Optional[Palette] = None,
                 min_on_court: float = 0.5, referee_ratio: float = 0.7, skipped: int = 0) -> Teams:
    """Team per player track from its crops' colour histograms (see the module docstring).

    crops: {track_id: [(frame, sqrt histogram, thumbnail, visibility)]} (describe; visibility, the
    unoccluded share of the torso, weights each crop and defaults to 1); roles: {track_id: player |
    referee}; on_court: {track_id: share of its frames on the court} (on_court_share)."""
    on_court = on_court or {}
    players = sorted(t for t, cs in crops.items() if cs and roles.get(t, "player") == "player")
    refs = sorted(t for t, cs in crops.items() if cs and roles.get(t) == "referee")
    vis = {t: np.array([max(float(c[3]) if len(c) > 3 else 1.0, 0.05) for c in crops[t]]) for t in players + refs}
    mean = {t: np.average(np.stack([c[1] for c in crops[t]]), axis=0, weights=vis[t]) for t in players + refs}
    weight = lambda ids: np.sqrt(np.array([vis[t].sum() for t in ids]))
    summary = {"tracks": len(players), "crops": int(sum(len(crops[t]) for t in players)),
               "crops_skipped": int(skipped), "separation": None, "unsure_tracks": len(players),
               "referees_by_colour": 0, "outlier_tracks": 0, "colours": None,
               "floor_colours": int(palette.floor.sum()) if palette is not None else 0}
    if len(players) < 2:
        return Teams({t: 0 for t in players}, {t: 0.0 for t in players}, None, [], crops, None, summary)

    def fit(ids):
        _, model, keep = fit_two_teams(np.stack([mean[t] for t in ids]), weight(ids))
        return model, [t for t, k in zip(ids, keep) if k]

    core = [t for t in players if on_court.get(t, 1.0) >= min_on_court]
    core = core if len(core) >= 4 else players
    referees = []
    if refs and referee_ratio > 0:
        # Three groups, one pinned to the referees' colours: two teams form around it, so referees
        # the detector called players can't pose as a "team" of their own. Plain histogram space
        # (not team-weighted): referee shirts differ from the teams in colours that weighting ignores.
        ref = np.mean(np.stack([mean[t] for t in refs]), axis=0)
        lab, team_c = _anchored_kmeans(np.stack([mean[t] for t in core]), weight(core), ref)
        is_ref = lambda t, cs: np.linalg.norm(mean[t] - ref) < referee_ratio * min(np.linalg.norm(mean[t] - c) for c in cs)
        referees = [t for t, l in zip(core, lab) if l == 2 and is_ref(t, team_c)]
        rest = [t for t in core if t not in referees]
        core = rest if len(rest) >= 2 else core
    model, inliers = fit(core)
    if refs and referee_ratio > 0:
        lab = model(np.stack([mean[t] for t in inliers]))
        team_c = [np.mean(np.stack([mean[t] for t, l in zip(inliers, lab) if l == c]), axis=0)
                  for c in (0, 1) if (lab == c).any()]
        referees += [t for t in players if t not in referees and t not in inliers and is_ref(t, team_c)]

    team_of, confidence = {}, {}
    for t in players:
        if t in referees:
            continue
        # Each crop votes with its visibility, so a view blocked by an opponent counts for little;
        # a track never seen in the clear gets a low confidence even when its crops agree.
        votes = np.bincount(model(np.stack([c[1] for c in crops[t]])), weights=vis[t], minlength=2)
        team_of[t] = int(np.argmax(votes)) if votes[0] != votes[1] else int(model(mean[t])[0])
        confidence[t] = float(abs(votes[0] - votes[1]) / votes.sum() * vis[t].mean())

    # Jersey colour of each team: the palette word most over-represented in it compared with the
    # other team (its shirt, not the skin or numbers both teams show).
    colors = None
    if palette is not None and len(set(team_of.values())) == 2:
        share = np.stack([np.mean(np.stack([mean[t] ** 2 for t in team_of if team_of[t] == c]), axis=0)
                          for c in (0, 1)])
        colors = np.stack([palette.lab8(int(np.argmax(share[c] - share[1 - c]))) for c in (0, 1)])
        if colors[0, 0] < colors[1, 0]:      # team 0 = lighter jersey
            colors = colors[::-1].copy()
            model = TeamModel(model.weights, model.centres[::-1].copy())
            team_of = {t: 1 - k for t, k in team_of.items()}

    Z = np.stack([mean[t] for t in inliers]) * np.sqrt(model.weights)
    sep = _silhouette(Z, model(np.stack([mean[t] for t in inliers])))
    summary.update({
        "separation": None if sep is None else round(sep, 3),
        "unsure_tracks": int(sum(c < 0.5 for c in confidence.values())),
        "referees_by_colour": len(referees),
        "outlier_tracks": len(core) - len(inliers),
        "colours": [_hex(c) for c in colors] if colors is not None else None,
    })
    return Teams(team_of, confidence, colors, referees, crops, model, summary)


def on_court_share(tracks: pd.DataFrame, homographies: list, court, margin: float = 1.5) -> dict[int, float]:
    """{player track: share of its mapped frames with the feet on the court}."""
    from .court import apply_h
    p = tracks[tracks.role == "player"]
    if p.empty:
        return {}
    feet = np.column_stack([(p.x1 + p.x2).to_numpy(float) / 2, p.y2.to_numpy(float)])
    inside = np.full(len(p), np.nan)
    for f, idx in _frame_groups(p.frame.to_numpy()):
        H = homographies[f] if f < len(homographies) else None
        if H is None:
            continue
        xy = apply_h(H, feet[idx])
        inside[idx] = ((xy[:, 0] >= -margin) & (xy[:, 0] <= court.length + margin)
                       & (xy[:, 1] >= -margin) & (xy[:, 1] <= court.width + margin))
    s = pd.Series(inside).groupby(p.track_id.to_numpy()).mean()
    return {int(t): float(v) for t, v in s.items() if not np.isnan(v)}


def mark_referees(tracks: pd.DataFrame, referees: list[int]) -> pd.DataFrame:
    if not referees:
        return tracks
    tracks = tracks.copy()
    tracks.loc[tracks.track_id.isin(referees), "role"] = "referee"
    return tracks


# ------------------------------------------------------------------ ID swaps across teams


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    x2, y2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-9)


def split_team_switches(tracks: pd.DataFrame, crops: dict, centres: Union[np.ndarray, Callable, None],
                        min_side: int = 3, min_agree: float = 0.85) -> tuple[pd.DataFrame, dict[int, int], dict]:
    """(tracks with switched tracks split into a new id, {new id: old id}, crops for the new ids).

    crops: {track_id: [(frame, feature, ...)]}; centres: the team classifier (features -> 0/1), or
    (2, D) team centres for nearest-centre labels."""
    if centres is None or not crops:
        return tracks, {}, crops
    classify = centres if callable(centres) else (
        lambda X: np.argmin(np.linalg.norm(X[:, None] - np.asarray(centres)[None], axis=2), axis=1))
    tracks, crops = tracks.copy(), dict(crops)
    next_id = int(tracks.track_id.max()) + 1
    players = tracks[tracks.role == "player"].sort_values("frame", kind="stable")
    # boxes of one frame by slicing (a pandas group per frame is too heavy on a full game)
    p_frame = players.frame.to_numpy(int)
    p_tid = players.track_id.to_numpy(int)
    p_box = players[["x1", "y1", "x2", "y2"]].to_numpy(float)
    born = {}
    for tid, cs in list(crops.items()):
        if len(cs) < 2 * min_side:
            continue
        cs = sorted(cs, key=lambda c: c[0])
        lab = np.asarray(classify(np.stack([np.asarray(c[1], float) for c in cs])), int)
        vis = np.array([max(float(c[3]), 0.05) if len(c) > 3 else 1.0 for c in cs])   # blocked views count less
        best = None
        for k in range(min_side, len(lab) - min_side + 1):
            a, b, va, vb = lab[:k], lab[k:], vis[:k], vis[k:]
            ta, tb = np.bincount(a, va, minlength=2).argmax(), np.bincount(b, vb, minlength=2).argmax()
            agree = min(va[a == ta].sum() / va.sum(), vb[b == tb].sum() / vb.sum())
            if ta != tb and agree >= min_agree and (best is None or agree > best[0]):
                best = (agree, k)
        if best is None:
            continue
        k = best[1]
        fa, fb = cs[k - 1][0], cs[k][0]
        a0, b0 = np.searchsorted(p_frame, [fa, fb], side="right")
        mine = a0 + np.flatnonzero(p_tid[a0:b0] == tid)
        split, top = (fa + fb) // 2 + 1, 0.0
        for i in mine:   # the swap happens where this box overlaps someone else's most
            lo = np.searchsorted(p_frame, p_frame[i], side="left")
            hi = np.searchsorted(p_frame, p_frame[i], side="right")
            others = p_box[lo:hi][p_tid[lo:hi] != tid]
            if len(others):
                o = float(_iou(p_box[i], others).max())
                if o > top:
                    split, top = int(p_frame[i]), o
        sel = (tracks.track_id == tid) & (tracks.frame >= split)
        tracks.loc[sel, "track_id"] = next_id
        crops[tid] = [c for c in cs if c[0] < split]
        crops[next_id] = [c for c in cs if c[0] >= split]
        born[next_id] = int(tid)
        next_id += 1
    return tracks, born, crops


# ------------------------------------------------------------------ display


def team_bgr(team_colors: Optional[np.ndarray]) -> list[tuple[int, int, int]]:
    """Display colours (BGR) for the two teams: their jersey colours, else white and blue. If the
    two jerseys would look alike on screen (dark navy and black), team 1 is drawn in orange."""
    if team_colors is None:
        return [(235, 235, 235), (200, 60, 30)]
    lab = np.clip(team_colors, 0, 255).astype(np.uint8).reshape(2, 1, 3)
    bgr = [tuple(int(c) for c in px[0]) for px in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)]
    if np.linalg.norm(team_colors[0].astype(float) - team_colors[1].astype(float)) < 40:
        bgr[1] = (0, 140, 255)
    return bgr


def team_sheet(teams: Teams, tracks: pd.DataFrame, remap: Optional[dict] = None,
               names=("Team A", "Team B"), per_row: int = 16, max_rows: int = 6) -> np.ndarray:
    """One crop per track, in rows by team (then referees), labelled with the player id the video
    shows; a red frame marks a track whose crops disagree (confidence under 0.5). For checking the
    teams by eye: every row should be one jersey. At most max_rows rows per group, longest tracks
    first (a full game has thousands of tracks; a JPEG can't be taller than 65,500 pixels)."""
    remap = remap or {}
    tw, th = THUMB
    life = tracks.groupby("track_id").size()
    ref_ids = set(tracks[tracks.role == "referee"].track_id.unique()) | set(teams.referees)
    colors = team_bgr(teams.colors)
    groups = [(f"{names[c]}", colors[c], [t for t in teams.team_of if teams.team_of[t] == c]) for c in (0, 1)]
    groups.append(("Referees", (0, 220, 255), [t for t in ref_ids if t in teams.crops]))
    blocks = []
    for title, col, ids in groups:
        ids = sorted(ids, key=lambda t: -life.get(t, 0))
        head = np.full((26, per_row * tw, 3), 30, np.uint8)
        cv2.rectangle(head, (4, 5), (20, 21), col, -1)
        shown = max_rows * per_row if max_rows else len(ids)
        more = f" (the {shown} longest shown)" if len(ids) > shown else ""
        cv2.putText(head, f"{title}: {len(ids)} tracks{more}", (28, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        ids = ids[:shown]
        blocks.append(head)
        tiles = []
        for t in ids:
            cs = [c for c in teams.crops.get(t, []) if len(c) > 2 and c[2] is not None]
            tile = np.full((th + 16, tw, 3), 20, np.uint8)
            if cs:
                tile[:th] = cs[len(cs) // 2][2]
            if teams.confidence.get(t, 1.0) < 0.5 and t not in ref_ids:
                cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (0, 0, 255), 2)
            cv2.putText(tile, str(remap.get(t, t)), (3, th + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        for i in range(0, max(len(tiles), 1), per_row):
            row = np.full((th + 16, per_row * tw, 3), 20, np.uint8)
            for j, tile in enumerate(tiles[i:i + per_row]):
                row[:, j * tw:(j + 1) * tw] = tile
            blocks.append(row)
    return np.concatenate(blocks, axis=0)
