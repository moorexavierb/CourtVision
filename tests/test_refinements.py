"""Speed and acceleration, possession and shots, the wide table, and the post-training refinements
(Kalman/RTS smoothing, basketball limits, global relinking, mapping stabilisation, team-switch
splits)."""
import numpy as np
import pandas as pd

from courtvision.camera import stabilize_homographies
from courtvision.config import Config
from courtvision.court import NBA, apply_h
from courtvision.events import detect_events, made_baskets
from courtvision.kinematics import add_kinematics, segment_ids
from courtvision.output import wide_table
from courtvision.positions import basketball_limits, kalman_path, relink, smooth
from courtvision.teams import split_team_switches

HZ, FPS = 10.0, 30.0


def table_for(xy, ids=None, obj="player"):
    n = len(xy)
    return pd.DataFrame({"sample": np.arange(n), "time_s": np.arange(n) / HZ, "frame": np.arange(n) * 3,
                         "object": obj, "id": 7 if ids is None else ids, "team": 0,
                         "x_m": xy[:, 0], "y_m": xy[:, 1], "has_ball": False, "source": "tracked"})


# ------------------------------------------------------------------ kinematics

def test_speed_and_acceleration_of_an_accelerating_player_through_noise():
    t = np.arange(60) / HZ
    a = 2.0                                     # m/s^2 from 1 m/s along x
    x = 3 + 1.0 * t + 0.5 * a * t ** 2
    rng = np.random.default_rng(1)
    xy = np.column_stack([x + rng.normal(0, 0.03, len(t)), np.full(len(t), 7.0) + rng.normal(0, 0.03, len(t))])
    k = add_kinematics(table_for(xy), HZ, FPS)
    mid = k.iloc[10:50]
    assert np.allclose(mid.speed_mps, 1.0 + a * t[10:50], atol=0.35)
    assert abs(mid.accel_mps2.median() - a) < 0.4 and abs(mid.accel_total_mps2.median() - a) < 0.6
    assert (k.vx_mps > 0).all()


def test_braking_is_negative_acceleration():
    t = np.arange(19) / HZ
    x = 5 + 6 * t - 0.5 * 3.0 * t ** 2          # 6 m/s, braking at 3 m/s^2 (to 0.6 m/s)
    k = add_kinematics(table_for(np.column_stack([x, np.full(len(t), 7.0)])), HZ, FPS)
    assert abs(k.accel_mps2.iloc[3:16].median() + 3.0) < 0.2


def test_no_spike_across_a_cut_a_relink_seam_or_a_gap():
    xy = np.column_stack([np.linspace(5, 7, 40), np.full(40, 7.0)])
    xy[20:, 0] += 4.0                            # the mapping (or the id) jumps by 4 m at sample 20
    base = table_for(xy)
    raw = add_kinematics(base, HZ, FPS)
    assert raw.speed_mps.max() > 10              # differentiated straight through: a spike
    for kw in [{"cuts": [60]}, {"seams": {7: [59]}}]:   # sample 20 is frame 60
        k = add_kinematics(base, HZ, FPS, **kw)
        assert k.speed_mps.max() < 1.0, kw
    gap = add_kinematics(base.drop(index=[19]), HZ, FPS)   # a missing sample splits too
    assert gap.speed_mps.max() < 1.0


def test_segments_too_short_get_nan_not_a_guess():
    k = add_kinematics(table_for(np.array([[5.0, 7.0], [5.1, 7.0], [5.2, 7.0], [5.3, 7.0]])), HZ, FPS)
    assert k.speed_mps.notna().all() and k.accel_mps2.isna().all()
    assert segment_ids(np.array([0, 1, 2, 5, 6]), np.array([0, .1, .2, .5, .6]), [0.15]).tolist() == [0, 0, 1, 2, 2]


def test_ball_gets_speed_too():
    t = np.arange(20) / HZ
    k = add_kinematics(table_for(np.column_stack([5 + 8 * t, np.full(20, 7.0)]), ids=-1, obj="ball"), HZ, FPS)
    assert np.allclose(k.speed_mps, 8.0, atol=0.05)


# ------------------------------------------------------------------ smoothing and limits

def test_rts_is_unbiased_at_track_ends_and_rejects_spikes():
    f = np.arange(90)
    rng = np.random.default_rng(0)
    z = np.column_stack([5 + 0.1 * f, np.full(90, 7.0)]) + rng.normal(0, 0.1, (90, 2))   # 3 m/s
    z[45] = (20, 2)                              # a foot-point spike
    z[60:64] = np.nan                            # a short gap
    k = kalman_path(z, FPS)
    assert np.abs(k[:, 2] - 3.0).max() < 0.6     # including the first and last frames
    assert abs(k[45, 0] - 9.5) < 0.2 and abs(k[62, 0] - 11.2) < 0.2
    fast = kalman_path(np.column_stack([np.arange(30) * 0.6, np.zeros(30)]), FPS, max_speed_mps=11.0)
    assert np.hypot(fast[:, 2], fast[:, 3]).max() <= 11.0 + 1e-9     # 18 m/s input is capped


def test_smooth_splits_at_cuts_and_methods_agree_on_a_clean_path():
    rows = [(f, 1, 5 + 0.05 * f + (3.0 if f >= 30 else 0.0), 5.0) for f in range(60)]
    pos = pd.DataFrame(rows, columns=["frame", "player_id", "x_m", "y_m"])
    for method in ["rts", "kalman", "moving_average"]:
        sm = smooth(pos, FPS, method=method, cuts=[30]).set_index("frame")
        assert abs(sm.loc[29, "x_m"] - 6.45) < 0.15 and abs(sm.loc[30, "x_m"] - 9.5) < 0.15, method
        assert sm.speed_mps.max() < 3.0, method   # the 3 m jump at the cut is not a sprint


def test_basketball_limits_drop_ghosts_and_cap_five_a_team():
    rows = [(f, p, 5.0 + p, 5.0) for f in range(30) for p in range(6)]   # six team-0 players
    rows += [(f, 9, 1.0, 1.0) for f in range(3)]                           # a 3-frame ghost
    pos = pd.DataFrame(rows, columns=["frame", "player_id", "x_m", "y_m"])
    pos = pos[~((pos.player_id == 5) & (pos.frame < 20))]                  # id 5 is the shortest lived
    out = basketball_limits(pos, {p: 0 for p in range(6)} | {9: 1}, FPS)
    assert 9 not in set(out.player_id)
    assert out.groupby("frame").player_id.nunique().max() == 5 and 5 not in set(out.player_id)


def test_relink_assignment_beats_greedy():
    # a1 ends near both starts; greedy takes the cheapest (a1-b1) and leaves a2 alone; the optimal
    # assignment links both (a1-b2, a2-b1).
    rows = [(f, 1, 10.0, 5.0) for f in range(30)] + [(f, 2, 10.0, 8.0) for f in range(30)]
    rows += [(f, 3, 10.0, 6.0) for f in range(36, 60)] + [(f, 4, 10.0, 4.0) for f in range(36, 60)]
    pos = pd.DataFrame(rows, columns=["frame", "track_id", "x_m", "y_m"])
    remap = relink(pos, {1: 0, 2: 0, 3: 0, 4: 0}, FPS, max_speed_mps=7.0, slack_m=0.5)
    assert remap == {3: 2, 4: 1}


def test_mapping_stabilisation_removes_jitter_and_a_jump(broadcast_cam):
    from conftest import floor_homography
    P, *_, size = broadcast_cam
    G = floor_homography(P)
    rng = np.random.default_rng(0)
    Hs = []
    for t in range(40):
        J = np.eye(3)
        J[0, 2], J[1, 2] = rng.normal(0, 0.06, 2)          # 6 cm court-space shimmer
        if t == 20:
            J[0, 2] += 3.0                                   # one frame 3 m off
        Hs.append(J @ G)
    calib = [{} for _ in Hs]
    out = stabilize_homographies(Hs, [], size, calib=calib)
    pt = np.array([[size[0] / 2, size[1] * 0.8]])
    truth = apply_h(G, pt)[0]
    err = lambda L: np.array([np.linalg.norm(apply_h(H, pt)[0] - truth) for H in L])
    assert calib[20]["h_jump_rejected"] and sum(c["h_jump_rejected"] for c in calib) == 1
    assert err(out)[20] < 0.2 and err(out).mean() < 0.75 * err([H for i, H in enumerate(Hs) if i != 20]).mean()


def test_team_switch_is_split_at_the_crossing():
    centres = np.array([[200.0, 128, 128], [40.0, 150, 100]])
    rows = [(f, 1, "player", 100 + 2 * f, 100, 140 + 2 * f, 200, 0.9) for f in range(100)]
    rows += [(f, 2, "player", 300 - 2 * f, 100, 340 - 2 * f, 200, 0.9) for f in range(100)]   # they cross at f=50
    tracks = pd.DataFrame(rows, columns=["frame", "track_id", "role", "x1", "y1", "x2", "y2", "conf"])
    crops = {1: [(f, centres[0] if f < 50 else centres[1]) for f in range(0, 100, 8)],
             2: [(f, centres[1]) for f in range(0, 100, 8)]}
    out, born, new_crops = split_team_switches(tracks, crops, centres)
    assert born == {3: 1}
    first = out[out.track_id == 3].frame.min()
    assert 48 <= first <= 52 and (out[out.track_id == 1].frame < first).all()
    assert len(new_crops[3]) >= 3


# ------------------------------------------------------------------ possession and shots

def events_scene():
    """Team 0 (player 1) scores a three; team 1 inbounds (player 5), misses, rebounds (player 6),
    then team 0 (player 2) steals it."""
    n = 220
    holder = np.full(n, -1)
    holder[0:30] = 1
    holder[60:100] = 5
    holder[125:150] = 6
    holder[160:200] = 2
    u, v = np.full(n, 500.0), np.full(n, 500.0)
    for f in range(30, 44):                      # rising and arcing to above the rim
        s = (f - 30) / 14
        u[f], v[f] = 600 + 330 * s, 400 - 300 * np.sin(np.pi * s * 0.8) + 0 * s
    u[40:44], v[40:44] = 930, [200, 240, 270, 300]
    u[44:50], v[44:50] = 930, [320, 335, 345, 355, 370, 400]   # through the rim and the net
    u[100:125], v[100:125] = np.linspace(700, 1000, 25), np.linspace(400, 280, 25)   # miss: passes right of the rim
    hoop = [(f, "hoop", 900, 300, 960, 360, 0.9) for f in range(n)]
    dets = pd.DataFrame(hoop, columns=["frame", "role", "x1", "y1", "x2", "y2", "conf"])
    ball = pd.DataFrame({"frame": np.arange(n), "u": u, "v": v, "holder": holder})
    pos = pd.DataFrame([(f, p, x, y) for f in range(n) for p, (x, y) in
                        {1: (19.0, 7.6), 5: (24.0, 7.0), 6: (25.0, 6.0), 2: (15.0, 8.0)}.items()],
                       columns=["frame", "player_id", "x_m", "y_m"])
    return ball, dets, pos, {1: 0, 2: 0, 5: 1, 6: 1}


def test_possession_changes_and_shots():
    ball, dets, pos, team_of = events_scene()
    ev, possession = detect_events(ball, dets, pos, team_of, [], NBA, FPS, Config().events)
    shots = ev[ev.event == "shot"]
    made = shots[shots.made]
    assert len(made) == 1
    m = made.iloc[0]
    assert m.team == 0 and m.player_id == 1 and m.points == 3 and m.confirmed and not m.replay_suspect
    assert 8.0 < m.shot_distance_m < 8.2
    miss = shots[~shots.made.astype(bool)]
    assert len(miss) == 1 and miss.iloc[0].team == 1 and miss.iloc[0].player_id == 5
    ch = ev[ev.event == "possession_change"]
    assert ch.cause.tolist() == ["made_shot", "steal_or_turnover"] and ch.team.tolist() == [1, 0]
    assert (ev.event == "offensive_rebound").sum() == 1
    assert possession[10] == 0 and possession[80] == 1 and possession[140] == 1 and possession[190] == 0


def test_short_holds_do_not_change_possession():
    ball, dets, pos, team_of = events_scene()
    ball.loc[15:17, "holder"] = 5                  # three frames of a defender's hand: not control
    ev, possession = detect_events(ball, dets, pos, team_of, [], NBA, FPS, Config().events)
    assert (possession[0:30] == 0).all()
    assert (ev[ev.event == "possession_change"].frame > 30).all()


def test_ball_in_front_of_the_rim_is_not_a_make():
    n = 30
    hoops = np.tile([900.0, 300, 960, 360], (n, 1))
    uv = np.full((n, 2), np.nan)
    uv[5:15] = np.column_stack([np.full(10, 1000.0), np.linspace(250, 400, 10)])   # drops beside the rim
    assert made_baskets(uv, hoops, [], FPS) == []
    uv[5:15, 0] = 930.0                                                            # straight through it
    assert made_baskets(uv, hoops, [], FPS) == [9]   # first frame below the rim


def test_replay_of_a_basket_is_flagged():
    ball, dets, pos, team_of = events_scene()
    ball2 = ball.copy()
    # after a cut at frame 52 the broadcast replays the same basket (frames 52-70), before the inbound
    ball2.loc[52:59, ["u", "v"]] = np.column_stack([np.full(8, 930.0), [240, 270, 300, 320, 335, 345, 355, 370]])
    ball2.loc[60:100, "holder"] = -1
    ball2.loc[100:140, "holder"] = 5
    ev, _ = detect_events(ball2, dets, pos, team_of, [52], NBA, FPS, Config().events.__class__(make_debounce_s=0.3))
    made = ev[(ev.event == "shot") & ev.made.astype(bool)]
    assert len(made) == 2 and made.replay_suspect.tolist() == [False, True]


# ------------------------------------------------------------------ wide table

def test_wide_table_has_one_row_per_sample():
    xy = np.column_stack([np.linspace(5, 7, 20), np.full(20, 7.0)])
    t = pd.concat([table_for(xy), table_for(xy + 1, ids=3).iloc[5:], table_for(xy, ids=-1, obj="ball")])
    t = add_kinematics(t, HZ, FPS)
    ev = pd.DataFrame([{"frame": 31, "event": "shot", "team": 0, "player_id": 7, "cause": None, "made": True,
                        "points": 3, "replay_suspect": False}])
    w = wide_table(t, 25, HZ, FPS, events=ev, possession=np.zeros(80, int))
    assert len(w) == 25 and w["sample"].tolist() == list(range(25))
    assert {"a1_id", "a1_x_m", "a1_speed_mps", "a1_accel_mps2", "a1_has_ball", "a2_x_m", "b5_x_m", "ball_x_m",
            "possession_team", "event"} <= set(w.columns)
    assert not any(c.startswith("u") for c in w.columns)          # every player has a team
    assert (w.a1_id.iloc[:20] == 7).all() and w.a1_x_m.iloc[20:].isna().all() and w.a1_id.iloc[20:].isna().all()
    assert w.a2_x_m.iloc[:5].isna().all() and (w.a2_id.iloc[5:20] == 3).all() and w.a2_x_m.iloc[5:20].notna().all()
    assert w.b1_x_m.isna().all()
    assert w.event.iloc[11] == "made_shot 3pt" and w.event.notna().sum() == 1


def test_wide_slots_follow_players_and_stay_fixed_width():
    # Team 0: id 1 the whole time, id 2 leaves at sample 4 and id 5 arrives at sample 6, taking the
    # slot id 2 freed; team 1: id 9; one player without a team.
    rows = []
    for s in range(10):
        on = [(1, 0), (9, 1)] + ([(2, 0)] if s < 4 else []) + ([(5, 0)] if s >= 6 else []) + ([(4, -1)] if s == 3 else [])
        rows += [{"sample": s, "object": "player", "id": i, "team": t, "x_m": float(i), "y_m": 1.0, "speed_mps": 1.0,
                  "accel_mps2": 0.0, "has_ball": i == 1} for i, t in on]
    w = wide_table(pd.DataFrame(rows), 10, HZ, FPS)
    assert w.a1_id.tolist() == [1] * 10 and w.b1_id.tolist() == [9] * 10 and w.a1_has_ball.all()
    assert w.a2_id.tolist()[:4] == [2] * 4 and w.a2_id.iloc[4:6].isna().all() and w.a2_id.tolist()[6:] == [5] * 4
    assert w.u1_id.iloc[3] == 4 and w.u1_id.notna().sum() == 1
    assert len([c for c in w.columns if c.endswith("_id")]) == 11     # 5 + 5 + 1 slots, however many ids
