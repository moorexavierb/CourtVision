"""Synthetic broadcast clips with a score bug whose game state is known at every moment.

A textured background pans (so only the graphics stay still), and a score bug in one of three
layouts shows the score, period, game clock, shot clock and timeout marks of a scripted game
moment: a basket, a foul with a timeout and two free throws, the clock entering the last minute
(tenths shown) and a replay that hides the bug.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
SIZE = (1280, 720)


def truth(t: float) -> dict:
    """The game at video time t (s): Q4, 1:06.0 left when the clip starts."""
    clock, shot, running = 660.0, 240.0, True          # tenths
    score_a, score_b, to_a, to_b = 88, 91, 3, 5
    # 0-4 s running; basket by a at 4.0 s (+2, shot clock reset to 24, clock keeps running)
    # 8.0 s foul on b: clock stops; 9.5 s team b timeout; free throws by a at 11.0 s and 12.0 s (both
    # made); 13.0 s play resumes, shot clock 14
    # 16-18 s replay: bug hidden (clock running in the game)
    def run(t0, t1):
        return max(0.0, min(t, t1) - t0) * 10
    clock -= run(0, 8.0)
    if t >= 8.0:
        running = False
    if t >= 13.0:
        running = True
        clock -= run(13.0, 1e9)
    if t < 4.0:
        shot -= run(0, 4.0)
    elif t < 8.0:
        shot = 240 - run(4.0, 8.0)
    elif t < 13.0:
        shot = 240 - 40
    else:
        shot = 140 - run(13.0, 1e9)
    if t >= 4.0:
        score_a += 2
    score_a += (t >= 11.0) + (t >= 12.0)
    if t >= 9.5:
        to_b -= 1
    return {"period": 4, "clock": clock, "running": running, "shot": max(shot, 0.0), "score_a": score_a,
            "score_b": score_b, "to_a": to_a, "to_b": to_b, "visible": not (16.0 <= t < 18.0)}


def clock_display(tenths: float) -> str:
    t = int(np.floor(tenths + 1e-6))
    return f"{t // 600}:{(t // 10) % 60:02d}" if t >= 600 else f"{t // 10}.{t % 10}"


def shot_display(tenths: float) -> str:
    return str(int(np.floor(tenths / 10 + 1e-6)))


def background(t: float, rng_tex: np.ndarray) -> np.ndarray:
    """A pan across a textured arena: everything moves except the graphics."""
    w, h = SIZE
    x = int(40 * t) % (rng_tex.shape[1] - w)
    return rng_tex[:h, x:x + w].copy()


def texture(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (60, 400, 3), dtype=np.uint8)
    tex = cv2.resize(small, (4000, 720), interpolation=cv2.INTER_CUBIC)
    for i in range(0, 4000, 170):   # arena text that moves with the camera (ads, jersey numbers)
        cv2.putText(tex, f"{(i // 170) % 40}", (i, 300), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    return tex


def draw_bug(img: np.ndarray, s: dict, layout: str = "bar", teams=("LAL", "BOS")) -> np.ndarray:
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    big, small = ImageFont.truetype(FONT, 28), ImageFont.truetype(FONT, 21)
    white, gold, grey = (255, 255, 255), (255, 210, 0), (70, 70, 80)
    clock, shot = clock_display(s["clock"]), shot_display(s["shot"])
    if layout == "bar":            # bottom centre, one row, timeout marks under the team codes
        x0, y0 = 330, 642
        d.rectangle([x0, y0, x0 + 620, y0 + 54], fill=(18, 22, 40))
        d.text((x0 + 12, y0 + 9), teams[0], font=big, fill=white)
        d.text((x0 + 84, y0 + 9), str(s["score_a"]), font=big, fill=white)
        d.text((x0 + 170, y0 + 9), teams[1], font=big, fill=white)
        d.text((x0 + 244, y0 + 9), str(s["score_b"]), font=big, fill=white)
        d.text((x0 + 350, y0 + 13), "4TH", font=small, fill=gold)
        d.text((x0 + 412, y0 + 13), clock, font=small, fill=white)
        d.text((x0 + 520, y0 + 13), shot, font=small, fill=gold)
        for i in range(7):
            for side, xs in (("a", x0 + 12), ("b", x0 + 170)):
                on = i < s["to_" + side]
                d.rectangle([xs + i * 10, y0 + 45, xs + i * 10 + 6, y0 + 49], fill=gold if on else grey)
    elif layout == "stacked":      # top left, away above home, clock column on the right
        x0, y0 = 40, 30
        d.rectangle([x0, y0, x0 + 330, y0 + 92], fill=(235, 235, 235))
        dark = (20, 20, 20)
        d.text((x0 + 10, y0 + 8), teams[0], font=big, fill=dark)
        d.text((x0 + 84, y0 + 8), str(s["score_a"]), font=big, fill=dark)
        d.text((x0 + 10, y0 + 50), teams[1], font=big, fill=dark)
        d.text((x0 + 84, y0 + 50), str(s["score_b"]), font=big, fill=dark)
        for i in range(7):
            for side, yy in (("a", y0 + 22), ("b", y0 + 64)):
                on = i < s["to_" + side]
                cx = x0 + 140 + i * 11
                d.ellipse([cx, yy, cx + 6, yy + 6], fill=(200, 0, 0) if on else (225, 225, 225))
        d.text((x0 + 230, y0 + 8), "Q4", font=small, fill=dark)
        d.text((x0 + 230, y0 + 50), clock, font=small, fill=dark)
        d.rectangle([x0 + 290, y0 + 46, x0 + 326, y0 + 80], fill=(200, 0, 0))
        d.text((x0 + 295, y0 + 50), shot, font=small, fill=white)
    elif layout == "logos":        # scores around a logo, no team codes, no timeout marks
        x0, y0 = 860, 650
        d.rectangle([x0, y0, x0 + 400, y0 + 46], fill=(30, 30, 30))
        d.text((x0 + 10, y0 + 8), str(s["score_a"]), font=big, fill=white)
        d.rectangle([x0 + 62, y0 + 8, x0 + 92, y0 + 38], fill=(120, 40, 160))
        d.text((x0 + 104, y0 + 8), str(s["score_b"]), font=big, fill=white)
        d.text((x0 + 175, y0 + 12), clock, font=small, fill=white)
        d.text((x0 + 265, y0 + 12), shot, font=small, fill=gold)
        d.text((x0 + 320, y0 + 12), "4TH", font=small, fill=white)
    return np.array(pil)[:, :, ::-1].copy()


def make_clip(layout: str = "bar", seconds: float = 22.0, fps: float = 30.0, seed: int = 0, quality: int = 70):
    """(frames, truth per frame)."""
    tex = texture(seed)
    frames, states = [], []
    for f in range(int(seconds * fps)):
        t = f / fps
        s = truth(t)
        img = background(t, tex)
        if s["visible"]:
            img = draw_bug(img, s, layout)
        else:   # a replay: another picture, no bug
            img = cv2.GaussianBlur(img, (0, 0), 3)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        frames.append(cv2.imdecode(enc, 1))
        states.append(s)
    return frames, states


def bug_reads(n: int = 220, sides=("a", "b"), hidden=(), rng=None, hz: float = 10.0, fps: float = 30.0,
              t0: float = 0.0) -> pd.DataFrame:
    """What a perfect reader gets from the bug at each 10 Hz sample of the scripted moment, video
    starting t0 s in (scorebug.read_bug's table). sides: which bug side shows team a's score;
    hidden: samples with no bug; rng: misreads the game clock as "8:18" 5% of the time."""
    rows = []
    for s in range(n):
        st = truth(t0 + s / hz)
        vis = st["visible"] and s not in hidden
        r = {"sample": s, "frame": int(round(s / hz * fps)), "present": vis}
        if vis:
            r.update(game_clock=clock_display(st["clock"]), shot_clock=shot_display(st["shot"]), period="4TH",
                     team_a="LAL", team_b="BOS", timeouts_a=st["to_a"], timeouts_b=st["to_b"])
            r[f"score_{sides[0]}"], r[f"score_{sides[1]}"] = str(st["score_a"]), str(st["score_b"])
            if rng is not None and rng.random() < 0.05:
                r["game_clock"] = "8:18"
        rows.append(r)
    return pd.DataFrame(rows)


def pbp_json(fmt: str = "live") -> dict:
    """The scripted moment as NBA.com play-by-play (fmt "live": the live data feed; "v3": stats
    playbyplayv3), away CLE and home GSW: a layup at 1:02, then at 58.0 (the stoppage) a GSW
    timeout, an official timeout and two made free throws, and a GSW challenge at 50.0 that
    overturns the call (the timeout is not charged)."""
    acts = [  # (period, clock, team, kind, made, points, away, home, desc, sub)
        (4, "PT12M00.00S", None, "period", None, 0, 80, 85, "Start of 4th Period", "start"),
        (4, "PT01M10.00S", "CLE", "2pt", True, 2, 88, 91, "James 2' Layup", ""),
        (4, "PT01M02.00S", "CLE", "2pt", True, 2, 90, 91, "Love 3' Layup", ""),
        (4, "PT00M58.00S", "GSW", "timeout", None, 0, 90, 91, "Warriors Timeout: Regular", "full"),
        (4, "PT00M58.00S", None, "timeout", None, 0, 90, 91, "Timeout: Official", "official"),
        (4, "PT00M58.00S", "CLE", "freethrow", True, 1, 91, 91, "James Free Throw 1 of 2 (1 PTS)", ""),
        (4, "PT00M58.00S", "CLE", "freethrow", True, 1, 92, 91, "James Free Throw 2 of 2 (2 PTS)", ""),
        (4, "PT00M50.00S", "GSW", "timeout", None, 0, 92, 91, "Warriors Timeout: Coach Challenge", "challenge"),
        (4, "PT00M50.00S", "GSW", "instantreplay", None, 0, 92, 91, "Instant Replay Challenge: Overturn Ruling", "overturned"),
    ]
    out = []
    for i, (p, clock, team, kind, made, pts, away, home, desc, sub) in enumerate(acts):
        a = {"actionNumber": i + 1, "orderNumber": (i + 1) * 10000, "clock": clock, "period": p, "teamTricode": team,
             "description": desc, "subType": sub, "scoreAway": str(away), "scoreHome": str(home)}
        if fmt == "live":
            a["actionType"] = kind
            if made is not None:
                a["shotResult"] = "Made" if made else "Missed"
        else:
            a["actionType"] = {"2pt": "Made Shot", "freethrow": "Free Throw", "timeout": "Timeout",
                               "instantreplay": "Instant Replay"}.get(kind, kind)
            a["location"] = {"CLE": "v", "GSW": "h"}.get(team, "")
            if kind == "timeout" or kind == "instantreplay" or kind == "period":
                a["scoreAway"] = a["scoreHome"] = ""
        out.append(a)
    return {"game": {"gameId": "0041500407", "actions": out}}
