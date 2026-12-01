"""The score bug: finding its fields and reading them (scorebug.py).

Unit tests use made-up word boxes and drawn shapes. The last test runs RapidOCR on the three
synthetic bug designs of tests/bug_scene.py (a panning background, JPEG, a replay without the bug)
and checks every decoded field against the scripted game.
"""
import cv2
import numpy as np
import pandas as pd
import pytest

from bug_scene import SIZE, background, draw_bug, make_clip, texture, truth
from courtvision import gamestate as gsm
from courtvision import scorebug as sb

HZ, FPS = 10.0, 30.0


def test_split_words_and_kinds():
    box = np.array([[100, 10], [230, 10], [230, 40], [100, 40]], float)
    words = sb.split_words(box, "LAL 88 BOS 91", 0.9)
    assert [w[1] for w in words] == ["LAL", "88", "BOS", "91"]
    xs = [w[0][0] for w in words]
    assert xs == sorted(xs) and words[0][0][0] == 100 and abs(words[-1][0][2] - 230) < 1e-6
    for text, kind in [("1:06", "clock"), ("45.3", "tenths"), (":04.2", "tenths"), ("88", "int"), ("4TH", "period"),
                       ("Q2", "period"), ("LAL", "team"), ("BONUS", "word"), ("...", "other"), ("", "other")]:
        assert sb.kind_of(text) == kind, text


def fake_dets(boxes: dict, texts: dict, n: int = 10):
    """OCR detections in n frames: every word at its place, its text from texts[name](frame)."""
    return [[(boxes[k], texts[k](f), 0.95) for k in boxes] for f in range(n)]


def test_assign_fields_side_by_side():
    boxes = {"team_a": (342, 651, 390, 683), "score_a": (414, 651, 450, 683), "team_b": (500, 651, 548, 683),
             "score_b": (574, 651, 610, 683), "period": (680, 655, 712, 679), "game_clock": (742, 655, 790, 679),
             "shot_clock": (850, 655, 872, 679), "ad": (1100, 40, 1200, 70)}
    texts = {"team_a": lambda f: "LAL", "score_a": lambda f: str(88 + 2 * (f > 4)), "team_b": lambda f: "BOS",
             "score_b": lambda f: "91", "period": lambda f: "4TH", "game_clock": lambda f: f"1:{6 - f // 2:02d}",
             "shot_clock": lambda f: str(20 - f), "ad": lambda f: "ARENA"}
    dets = fake_dets(boxes, texts)
    dets[3] = dets[3][:-1]
    fields, orient, keep = sb.assign_fields(sb.cluster_words(dets), 10)
    assert orient == "horizontal"
    for name in ["game_clock", "period", "score_a", "score_b", "shot_clock", "team_a", "team_b"]:
        assert tuple(fields[name].box) == boxes[name], name


def test_assign_fields_stacked():
    boxes = {"team_a": (50, 38, 100, 70), "score_a": (124, 38, 160, 70), "team_b": (50, 80, 100, 112),
             "score_b": (124, 80, 160, 112), "period": (270, 38, 295, 60), "game_clock": (270, 80, 320, 102),
             "shot_clock": (335, 80, 360, 102)}
    texts = {"team_a": lambda f: "GSW", "score_a": lambda f: "101", "team_b": lambda f: "CLE",
             "score_b": lambda f: str(99 + f // 5), "period": lambda f: "Q4", "game_clock": lambda f: f"{50 - f}.{f % 10}",
             "shot_clock": lambda f: str(14 - f)}
    fields, orient, _ = sb.assign_fields(sb.cluster_words(fake_dets(boxes, texts)), 10)
    assert orient == "vertical" and tuple(fields["score_a"].box) == boxes["score_a"]   # a = top
    assert tuple(fields["score_b"].box) == boxes["score_b"] and tuple(fields["game_clock"].box) == boxes["game_clock"]
    assert tuple(fields["shot_clock"].box) == boxes["shot_clock"] and tuple(fields["team_b"].box) == boxes["team_b"]


def test_glyph_band_and_rows_of_marks():
    ink = np.zeros((40, 30), bool)
    ink[8:20, 2:28] = True          # the text
    ink[30:33, 4:26:4] = True        # a row of marks under it
    assert sb.glyph_band(ink, pad=0) == (8, 20)
    assert sb.glyph_band(ink, pad=0, center=31) == (30, 33)
    marks = [(10 + 12 * i, 50, 6, 4) for i in range(5)]
    other = [(200, 10, 30, 20), (300, 52, 6, 4)]
    rows = sb._rows(marks + other)
    assert len(rows) == 1 and sorted(rows[0]) == marks
    assert sb._rows([(10 + 12 * i, 50, 6, 4) for i in range(9)]) == []     # 9 in a row: not timeout marks


def text_crop(text, quality=70):
    img = np.full((30, 70, 3), (40, 22, 18), np.uint8)
    cv2.putText(img, text, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(enc, 1)


def test_changed_sees_one_digit_not_jpeg_noise():
    a = sb._norm_gray(text_crop("1:06", 70))
    assert not sb.changed(a, sb._norm_gray(text_crop("1:06", 50)))
    assert sb.changed(a, sb._norm_gray(text_crop("1:05", 70)))
    assert sb.changed(None, a)


def scene_frames(times, layout="bar", hidden=()):
    tex = texture(0)
    out = []
    for t in times:
        img = background(t, tex)
        out.append(cv2.GaussianBlur(img, (0, 0), 3) if t in hidden else draw_bug(img, truth(t), layout))
    return out


def test_layout_by_hand_presence_and_timeout_marks():
    w, h = SIZE
    x0, y0 = 330, 642          # the "bar" design (tests/bug_scene.py)
    px = {"team_a": [x0 + 8, y0 + 6, x0 + 72, y0 + 42], "score_a": [x0 + 80, y0 + 6, x0 + 120, y0 + 42],
          "team_b": [x0 + 166, y0 + 6, x0 + 230, y0 + 42], "score_b": [x0 + 240, y0 + 6, x0 + 280, y0 + 42],
          "period": [x0 + 346, y0 + 10, x0 + 395, y0 + 40], "game_clock": [x0 + 408, y0 + 10, x0 + 470, y0 + 40],
          "shot_clock": [x0 + 516, y0 + 10, x0 + 550, y0 + 40]}
    frac = {k: [b[0] / w, b[1] / h, b[2] / w, b[3] / h] for k, b in px.items()}
    times = list(np.arange(0, 14, 0.7))
    lay = sb.layout_from_fractions(frac, SIZE, scene_frames(times))
    assert lay.orientation == "horizontal" and lay.found_in == 1.0
    assert [len(lay.timeout_marks.get(s, [])) for s in "ab"] == [7, 7]
    on, off = scene_frames([1.0, 16.5], hidden=(16.5,))
    assert sb.presence(on, lay) > 0.9 and sb.presence(off, lay) < 0.6
    for t in (1.0, 12.0):
        x1, y1, x2, y2 = lay.region
        g = cv2.cvtColor(scene_frames([t])[0][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        assert (sb.count_lit(g, lay, "a"), sb.count_lit(g, lay, "b")) == (truth(t)["to_a"], truth(t)["to_b"])
    assert sb.draw_layout(on, lay).shape == on.shape


@pytest.mark.parametrize("design", ["bar", "stacked", "logos"])
def test_reads_three_bug_designs_end_to_end(design):
    """Find the bug with no help, read it at 10 Hz, decode: every field right in every sample."""
    pytest.importorskip("rapidocr")
    ocr = sb.OCR()
    frames, states = make_clip(design, seconds=22)
    pick = np.linspace(0, len(frames) - 1, 12).astype(int)
    lay = sb.find_layout([frames[i] for i in pick], ocr, progress=False)
    assert lay is not None and lay.found_in > 0.8
    assert {"game_clock", "shot_clock", "period", "score_a", "score_b"} <= set(lay.fields)
    assert bool(lay.timeout_marks) == (design != "logos")      # the logos design has no timeout marks
    n = int(len(frames) / FPS * HZ)
    at = [int(round(s / HZ * FPS)) for s in range(n)]
    reads = sb.read_bug(((s, f, frames[f]) for s, f in enumerate(at)), lay, ocr, progress=False)
    assert reads.attrs["ocr_calls"] < 4 * n                    # only crops that changed are read
    tr = pd.DataFrame([states[f] for f in at])
    assert (reads.present == tr.visible).all()
    state, summary = gsm.decode_reads(reads, n, HZ, FPS)
    assert np.nanmax(np.abs(state.game_clock_s * 10 - tr.clock)) <= 1 and state.game_clock_s.notna().all()
    assert (state.clock_running.astype(bool) == tr.running).all()
    assert np.nanmax(np.abs(state.shot_clock_s * 10 - tr.shot)) <= 10
    assert (state.away_score == tr.score_a).all() and (state.home_score == tr.score_b).all()
    assert (state.period == 4).all()
    if design != "logos":
        assert (state.away_timeouts_left == tr.to_a).all() and (state.home_timeouts_left == tr.to_b).all()
        assert summary["teams_on_bug"] == {"away": "LAL", "home": "BOS"}
    assert summary["game_clock"]["consistent_share"] == 1.0
