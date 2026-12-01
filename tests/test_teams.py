"""Teams by jersey colour on broadcast-like players (tests/players.py): skin on the arms and
neck, floor between arm and body, numbers, a lane painted in one team's colour, uneven light and
JPEG. The first version split these by skin tone or floor about a third of the time."""
import cv2
import numpy as np
import pandas as pd
import pytest

from courtvision import teams
from courtvision.video import iter_frames_at, save_video
from players import MATCHUPS, game


def run(frames, tracks, on_court=None, **kw):
    plan = teams.sample_frames(tracks, roles=("player", "referee"))
    s = teams.describe(frames, tracks, plan)
    return teams.assign_teams(s.crops, s.roles, on_court, s.palette, skipped=s.skipped, **kw), s


def split_is_right(team_of, truth):
    by_truth = {k: {team_of[t] for t in team_of if truth[t] == k} for k in (0, 1)}
    return all(len(v) == 1 for v in by_truth.values()) and by_truth[0] != by_truth[1]


def lab_of_bgr(bgr):
    return cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)


@pytest.mark.parametrize("matchup", list(MATCHUPS))
def test_every_player_gets_his_team(matchup):
    frames, tracks, truth = game(matchup, seed=0)
    r, s = run(frames, tracks)
    assert split_is_right(r.team_of, truth), r.summary
    # the referee the detector called a player is recognised by his shirt, the real players are not
    assert r.referees == [11]
    assert r.summary["separation"] > 0.5 and r.summary["unsure_tracks"] == 0
    assert min(r.confidence.values()) > 0.8
    # the colours reported are the jerseys (not skin or floor), and team 0 is the lighter one
    (j0, _), (j1, _) = MATCHUPS[matchup]
    jerseys = sorted([lab_of_bgr(j0), lab_of_bgr(j1)], key=lambda c: -c[0])
    for got, want in zip(r.colors, jerseys):
        assert np.linalg.norm(got - want) < 30, (r.summary["colours"], matchup)


@pytest.mark.parametrize("kw", [dict(spread=0.35), dict(scale=0.55), dict(scale=0.6, spread=0.4)],
                         ids=["crowded", "small", "small_and_crowded"])
def test_crowded_and_distant_players(kw):
    for matchup in ["white_vs_black", "gold_vs_navy"]:
        frames, tracks, truth = game(matchup, seed=1, **kw)
        r, _ = run(frames, tracks)
        assert split_is_right(r.team_of, truth), (matchup, r.summary)


def test_referees_called_players_do_not_form_a_team():
    # Two of the three referees are tagged "player": as a pair they stand out more than either
    # team, so a plain two-way split would make them one "team" and merge the real teams.
    for matchup in ["white_vs_purple", "red_vs_white", "white_vs_black"]:
        frames, tracks, truth = game(matchup, seed=0, ref_as_player=2)
        r, _ = run(frames, tracks)
        assert split_is_right(r.team_of, truth), (matchup, r.summary)
        assert sorted(r.referees) == [11, 12]
    # a team in black and grey (closest to the referees' grey and black) stays a team
    frames, tracks, truth = game("green_vs_gray", seed=2, ref_as_player=0)
    r, _ = run(frames, tracks)
    assert split_is_right(r.team_of, truth) and r.referees == []


def test_people_off_the_court_do_not_shape_the_teams():
    # Histograms over three colours: team A wears colour 0, team B colour 1, and four people off
    # the court (bench, fans) colour 2 with a bit of 0. Without the on-court filter they are a
    # third of the tracks and can pull the split.
    rng = np.random.default_rng(0)
    crops, roles, truth = {}, {}, {}
    for t in range(14):
        kind = 0 if t < 5 else 1 if t < 10 else "off"
        base = {0: [0.8, 0.0, 0.2], 1: [0.0, 0.8, 0.2], "off": [0.3, 0.0, 0.7]}[kind]
        crops[t] = [(f, np.sqrt(np.abs(np.array(base) + rng.normal(0, 0.03, 3))), None, 1.0) for f in range(8)]
        roles[t], truth[t] = "player", kind
    on_court = {t: 0.0 if truth[t] == "off" else 1.0 for t in crops}
    r = teams.assign_teams(crops, roles, on_court)
    assert split_is_right({t: k for t, k in r.team_of.items() if truth[t] != "off"}, truth)


def test_occlusion_and_sampling_prefer_clear_views():
    rows = [(0, 1, "player", 100, 100, 140, 200, 0.9),    # behind (feet higher in the picture)
            (0, 2, "player", 95, 110, 145, 215, 0.9),     # in front, covering 1's torso
            (1, 1, "player", 100, 100, 140, 200, 0.9),
            (1, 2, "player", 300, 110, 350, 215, 0.9)]
    t = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    occ = teams.box_occlusion(t)
    assert occ[0] == pytest.approx(1.0) and occ[1] == 0 and occ[2] == 0 and occ[3] == 0
    # a long track sampled only where nobody stands in front of it
    rows = [(f, 1, "player", 100, 100, 140, 200, 0.9) for f in range(100)]
    rows += [(f, 2, "player", 95, 110, 145, 215, 0.9) for f in range(0, 100, 2)]   # in front on even frames
    t = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    plan = teams.sample_frames(t, per_track=10)
    assert len(plan[1]) == 10 and all(f % 2 == 1 for f in plan[1])


def test_a_player_hidden_in_every_frame_is_flagged_unsure():
    frames, tracks, truth = game("white_vs_purple", seed=4, n_frames=4)   # player 6 is behind someone throughout
    r, _ = run(frames, tracks)
    assert r.confidence[6] < 0.2 and r.summary["unsure_tracks"] >= 1
    assert all(r.team_of[t] == r.team_of[1 if truth[t] == 0 else 7] for t in r.team_of if t != 6)


def test_id_swap_between_teams_is_split():
    frames, tracks, truth = game("gold_vs_navy", seed=3)
    # the tracker swaps ids 2 (gold) and 8 (navy) from frame 7 on
    late = tracks.frame >= 7
    a, b = late & (tracks.track_id == 2), late & (tracks.track_id == 8)
    tracks.loc[a, "track_id"], tracks.loc[b, "track_id"] = 8, 2
    r, _ = run(frames, tracks)
    mine = {t: c for t, c in r.crops.items() if t in r.team_of}
    out, born, _ = teams.split_team_switches(tracks, mine, r.classify)
    assert sorted(born.values()) == [2, 8]
    for new, old in born.items():   # cut between the last crop before the swap and the first after it
        first = out[out.track_id == new].frame.min()
        assert 6 <= first <= 7 and out[out.track_id == old].frame.max() == first - 1


def test_team_sheet_and_display_colours():
    frames, tracks, truth = game("white_vs_black", seed=0)
    r, _ = run(frames, tracks)
    sheet = teams.team_sheet(r, teams.mark_referees(tracks, r.referees))
    assert sheet.ndim == 3 and sheet.shape[1] == 16 * teams.THUMB[0] and sheet.shape[0] > 3 * teams.THUMB[1]
    white, black = teams.team_bgr(r.colors)
    assert min(white) > 180 and max(black) < 80
    # two jerseys that would look alike on screen get a contrasting display colour
    navy, black = lab_of_bgr((60, 25, 10)), lab_of_bgr((20, 20, 20))
    a, b = teams.team_bgr(np.stack([navy, black]))
    assert np.abs(np.subtract(a, b)).sum() > 150


def test_sampled_frames_are_streamed(tmp_path):
    video = tmp_path / "v.mp4"
    save_video((np.full((64, 64, 3), 10 * i, np.uint8) for i in range(10)), video, 25)
    got = list(iter_frames_at(video, [7, 2, 5]))
    assert [f for f, _ in got] == [2, 5, 7] and abs(int(got[1][1].mean()) - 50) < 6
