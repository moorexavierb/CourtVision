"""Broadcast-like player sprites for the team tests: sleeveless jersey with a number and trim,
skin on the head, arms and legs (light to dark), shorts, a maple floor with grain, painted lane
and lines, uneven lighting, blur, noise and JPEG compression, and detection boxes that are not
tight. Flat-colour boxes hide what goes wrong on real footage (skin and floor inside the torso
crop); these show it."""
import cv2
import numpy as np
import pandas as pd

SKIN = [(185, 205, 238), (150, 180, 225), (110, 145, 195), (80, 110, 160), (55, 75, 115), (40, 55, 85)]
MAPLE = (110, 165, 210)          # BGR
REF_SHIRT, REF_PANEL = (150, 150, 150), (25, 25, 25)

# (jersey, trim) BGR per team, as worn on NBA broadcasts.
MATCHUPS = {
    "white_vs_purple": (((238, 238, 238), (120, 40, 85)), ((120, 40, 85), (238, 238, 238))),
    "white_vs_black": (((238, 238, 238), (30, 30, 30)), ((28, 28, 28), (230, 230, 230))),
    "gold_vs_navy": (((40, 185, 245), (120, 40, 85)), ((80, 35, 15), (30, 160, 230))),
    "red_vs_white": (((40, 30, 200), (235, 235, 235)), ((238, 238, 238), (40, 30, 200))),
    "green_vs_gray": (((55, 105, 0), (235, 235, 235)), ((130, 125, 120), (25, 25, 25))),
    "navy_vs_maroon": (((95, 45, 15), (230, 230, 230)), ((45, 25, 115), (60, 180, 230))),
}


def floor(h, w, rng, paint=(120, 40, 85)):
    """Maple boards with grain, a painted lane in the home colour and white lines."""
    img = np.empty((h, w, 3), np.float32)
    img[:] = MAPLE
    boards = (np.sin(np.arange(h, dtype=np.float32)[:, None] / 3.5 + rng.random() * 6) * 10
              + rng.normal(0, 6, (h, 1)).astype(np.float32) + 4 * rng.standard_normal((h, w), dtype=np.float32))
    img += boards[..., None]
    lane = (slice(int(h * 0.35), int(h * 0.75)), slice(int(w * 0.62), int(w * 0.9)))
    img[lane] = np.array(paint, np.float32) + 5 * rng.standard_normal(img[lane].shape, dtype=np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    cv2.line(img, (0, int(h * 0.82)), (w, int(h * 0.78)), (235, 235, 235), 3)
    cv2.line(img, (int(w * 0.62), 0), (int(w * 0.62), h), (235, 235, 235), 3)
    return img


def draw_player(img, x, y, h, jersey, trim, skin, rng, number=None, referee=False, arms_out=0.0):
    """A player standing with feet at (x, y), h pixels tall. Returns the detection box (jittered)."""
    w = 0.42 * h
    cx = x
    s = lambda v: tuple(int(c) for c in v)
    pt = lambda fx, fy: (int(cx + fx * w), int(y - h + fy * h))
    shoe = (240, 240, 240) if rng.random() < 0.5 else (30, 30, 30)
    shorts = (20, 20, 20) if referee else jersey
    # legs and shoes
    for side in (-1, 1):
        cv2.rectangle(img, pt(side * 0.12 - 0.07, 0.62), pt(side * 0.12 + 0.07, 0.96), s(skin), -1)
        cv2.rectangle(img, pt(side * 0.12 - 0.09, 0.94), pt(side * 0.12 + 0.09, 1.0), s(shoe), -1)
    # shorts
    cv2.rectangle(img, pt(-0.27, 0.46), pt(0.27, 0.66), s(shorts), -1)
    # arms (skin; sleeveless), hanging or held out from the body
    for side in (-1, 1):
        a0 = pt(side * 0.27, 0.19)
        a1 = pt(side * (0.33 + arms_out), 0.55)
        cv2.line(img, a0, a1, s(skin), max(2, int(0.09 * w)))
    # torso: the shirt
    body = np.array([pt(-0.24, 0.17), pt(0.24, 0.17), pt(0.26, 0.48), pt(-0.26, 0.48)], np.int32)
    cv2.fillPoly(img, [body], s(REF_SHIRT if referee else jersey))
    if referee:
        for side in (-1, 1):   # black side panels and collar
            panel = np.array([pt(side * 0.24, 0.17), pt(side * 0.13, 0.17), pt(side * 0.15, 0.48),
                              pt(side * 0.26, 0.48)], np.int32)
            cv2.fillPoly(img, [panel], s(REF_PANEL))
    else:
        cv2.line(img, pt(-0.24, 0.17), pt(0.24, 0.17), s(trim), max(1, int(0.03 * h)))
        if number is not None:
            scale = 0.010 * h
            (tw, th), _ = cv2.getTextSize(str(number), cv2.FONT_HERSHEY_SIMPLEX, scale / 2.2, 2)
            o = pt(0, 0.36)
            cv2.putText(img, str(number), (o[0] - tw // 2, o[1]), cv2.FONT_HERSHEY_SIMPLEX, scale / 2.2,
                        s(trim), max(1, int(0.02 * h)), cv2.LINE_AA)
    # neck and head
    cv2.rectangle(img, pt(-0.06, 0.12), pt(0.06, 0.18), s(skin), -1)
    cv2.ellipse(img, pt(0, 0.07), (int(0.13 * w), int(0.065 * h)), 0, 0, 360, s(skin), -1)
    hair = (20, 20, 20)
    cv2.ellipse(img, pt(0, 0.04), (int(0.13 * w), int(0.035 * h)), 0, 180, 360, hair, -1)
    # the detector's box: around the body, a little loose or tight
    span = 0.5 + arms_out
    j = rng.normal(0, 0.04, 4)
    return (cx - (span + j[0]) * w, y - h * (1.02 + j[1] * 0.5), cx + (span + j[2]) * w, y + h * j[3] * 0.3)


def finish(img, rng):
    """Broadcast look: uneven lighting, blur, sensor noise, JPEG."""
    h, w = img.shape[:2]
    gx = np.linspace(0.8 + 0.2 * rng.random(), 1.1, w, dtype=np.float32)[None, :, None]
    out = img.astype(np.float32) * gx * np.float32(0.9 + 0.2 * rng.random())
    out = cv2.GaussianBlur(np.clip(out, 0, 255).astype(np.uint8), (3, 3), 0.8)
    out = np.clip(out + 4 * rng.standard_normal(out.shape, dtype=np.float32), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 55])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def game(matchup="white_vs_purple", n_frames=14, size=(1280, 720), seed=0, ref_as_player=1, paint=None,
         scale=1.0, spread=1.0):
    """Ten players (five a team), three referees (ref_as_player of them called "player" by the
    detector) seen over n_frames frames. Players wander and sometimes stand in front of each other;
    scale sets their size (1 = about 70 to 130 px tall), spread < 1 crowds them together.

    Returns (frames {frame: image}, tracks table, truth {track_id: 0, 1 or "ref"})."""
    rng = np.random.default_rng(seed)
    (j0, t0), (j1, t1) = MATCHUPS[matchup]
    W, H = size
    people = []
    for i in range(13):
        kind = 0 if i < 5 else 1 if i < 10 else "ref"
        people.append(dict(kind=kind, skin=SKIN[rng.integers(len(SKIN))], number=int(rng.integers(0, 45)),
                           x=(0.5 + spread * rng.uniform(-0.42, 0.42)) * W, y=(0.7 + spread * rng.uniform(-0.25, 0.25)) * H,
                           vx=rng.normal(0, 12), vy=rng.normal(0, 5)))
    frames, rows = {}, []
    for f in range(n_frames):
        img = floor(H, W, rng, paint=paint or j1)
        boxes = []
        for p in people:
            p["x"] = float(np.clip(p["x"] + p["vx"], 0.05 * W, 0.95 * W))
            p["y"] = float(np.clip(p["y"] + p["vy"], 0.4 * H, 0.97 * H))
        for tid, p in sorted(enumerate(people), key=lambda e: e[1]["y"]):   # far players first
            h = scale * 110 * (0.55 + 0.6 * p["y"] / H)
            if p["kind"] == "ref":
                box = draw_player(img, p["x"], p["y"], h, None, None, p["skin"], rng, referee=True)
            else:
                jersey, trim = (j0, t0) if p["kind"] == 0 else (j1, t1)
                box = draw_player(img, p["x"], p["y"], h, jersey, trim, p["skin"], rng, number=p["number"],
                                  arms_out=0.25 * rng.random() ** 2)
            boxes.append((tid, box))
        frames[f] = finish(img, rng)
        for tid, (x1, y1, x2, y2) in boxes:
            kind = people[tid]["kind"]
            role = "referee" if kind == "ref" and tid >= 10 + ref_as_player else "player"
            rows.append((f, tid + 1, role, x1, y1, x2, y2, 0.9))
    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    truth = {i + 1: p["kind"] for i, p in enumerate(people)}
    return frames, tracks, truth
