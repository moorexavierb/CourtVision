# Architecture

The goal is one table: the court x, y of every on-court player and the ball, ten times a second,
from NBA broadcast video. Each stage is a function with tables in and tables out, and every
intermediate table is kept on the pipeline's `Result`, so any stage can be inspected in a
notebook. Only `detect.py` needs a GPU; `pipeline.analyze` (everything after the model passes) is
what the tests run, on synthetic clips with a known camera.

```
run(video)
  detect.detect_objects      boxes: frame, role (player, referee, ball, hoop), x1 y1 x2 y2, conf   cached
  detect.detect_keypoints    (frames, 18, 3) court landmarks                                         cached
  camera.estimate_motion     frame-to-frame camera motion, candidate cuts                            cached
analyze(...)
  camera.track_homographies  image -> court mapping for every frame
  camera.confirm_cuts        keep cuts where the mapping really jumps
  track.track_people         track ids for players and referees
  pipeline.assign_teams      team per track by jersey colour, referees by colour, ID swaps split
  positions.player_positions court positions per player per frame
  ball.ball_table            ball image track, holder, court position per frame
  output.tracking_table      the 10 Hz table
  diagnostics                one number per stage, plus a per-frame table
```

## Detection (`detect.py`)

One YOLO pass per frame at `imgsz` 1280 (broadcast balls are 15 to 30 px). Each class name maps
to a role through `detection.class_names`, so a model with other names only needs a config
change. The ball gets a lower confidence bar than people. Results are cached per video
(`video.cached`), keyed by the model and the settings, so re-running the pipeline after a code
change skips the GPU.

## Court mapping through camera motion (`court.py`, `camera.py`)

`court.py` holds the 18 landmarks at true NBA (or FIBA) positions in metres, in the order of the
public court-keypoint dataset. With 4 or more confident, non-collinear landmarks,
`fit_homography` fits the image -> court mapping with RANSAC and rejects fits whose median error
is over 1 m.

Keypoints are only visible now and then (a zoomed half-court view shows a few lines, a pan shows
none for a second), but a broadcast camera pans and zooms about a fixed point, so consecutive
frames are related by one homography. `estimate_motion` measures it from optical flow on the
background (player boxes and screen graphics masked out) and marks candidate cuts where the
brightness histogram jumps. `track_homographies` then:

1. drops mirror-image fits: a model that swaps the two halves of the court can still fit
   perfectly, but the mapping is the wrong way round (`court.orientation`); every real view of a
   game has the same orientation, so the one most fits share is the real one;
2. carries each frame's mapping forward through the motion; a keypoint fit that agrees with the
   carried mapping is blended in (`court.smoothing`), one that disagrees by more than
   `court.reject_m` metres is rejected, unless several fits in a row agree with each other
   (then the carried mapping had drifted and is reset);
3. fills backwards from each fit the same way and blends both directions by distance, for up to
   `court.max_flow_frames`.

`confirm_cuts` keeps only the cuts where the mapping jumps or is lost (camera flashes and
graphics swing the histogram without the camera moving). A shot that never shows 4 landmarks (a
close-up, a replay) gets no mapping, so no positions.

## Tracking (`track.py`)

ByteTrack predicts each track with a constant-velocity filter and matches by box overlap. In
screen pixels a pan makes everyone appear to sprint at the camera's speed and tracks break, so
each box is first mapped into the first frame of its shot through the accumulated camera motion:
the tracker only sees the players' own motion. At a cut the tracker restarts with fresh ids, so
an id is never handed to whoever stands on the same screen spot in the next shot. Players and
referees share one tracker; each track's role is a confidence-weighted vote over its life.

## Teams (`teams.py`)

1. Crops: each player and referee track is cut into `teams.crops_per_track` stretches (more on
   long tracks) and each stretch gives its clearest frame, the one least covered by a box in
   front of it (feet lower in the picture). The crop is the middle half of the box between
   shoulders and waist. Frames are streamed from the video, never held all at once.
2. Colour words: pixels in CIELAB (lightness at half weight, so shading counts less than hue).
   A `palette_size`-colour palette is learnt from torso pixels plus floor pixels sampled around
   the players' feet; a colour at least twice as common on the floor as in torsos is floor and is
   ignored. Each crop is a histogram over the rest.
3. Two teams: track histograms (square-rooted, Hellinger distance) are clustered in two, then
   each colour is weighted by how well it separates the groups (Fisher ratio) and the split is
   redone until stable, so skin, numbers and trim, which both teams show, stop counting. Tracks
   on the court under `min_on_court` of the time don't shape the split, and a small outlier group
   (under 15% of the weight) is set aside rather than called a team.
4. Referees: when the detector found referees, the split has a third group pinned to their
   colours, and a "player" much closer to it than to either team (`referee_ratio`) becomes a
   referee. Without the pin, two referees tagged as players can stand out more than the teams do
   and pass for a team.
5. Vote: each crop is classified and votes for its track, weighted by how visible it is; the
   margin times the mean visibility is the track's confidence (`Result.teams.confidence`).

Team 0 wears the lighter jersey. `diagnostics.json` has a `teams` block (jersey colours,
`separation` = mean silhouette of the split, unsure tracks, referees found by colour), and
`teams.jpg` shows one crop per track in rows by team, for checking by eye.

The first version took each crop's two dominant colours and called the one owning the crop's
corners background; a torso crop is mostly shirt, so it often returned skin or floor, and
opponents ended up on one team. On broadcast-like test players (`tests/players.py`) it got 66 to
85% of players right; this version gets all of them, apart from players hidden behind someone in
every sampled frame, which it flags as unsure.

## Player positions (`positions.py`)

1. `project`: the foot point (bottom centre of the box) through that frame's mapping; points
   off the court (bench, coaches) are dropped.
2. `relink`: a track that ends is joined to one that starts within `relink_max_gap_s`, on the
   same team, never on screen together, and reachable at `relink_max_speed_mps`. This mends
   breaks from occlusion, missed detections and cuts.
   Links are chosen together over the whole clip (maximum-weight assignment, look-ahead and
   back), not greedily.
3. `basketball_limits`: ids seen for under `min_track_s` are dropped; at most
   `max_players_per_team` (5) per team per frame, the shortest-lived ids losing out.
4. `smooth` (`tracking.smoother`): `rts` (default) is a constant-velocity Kalman filter with a
   Rauch-Tung-Striebel backward pass: chi-square gating drops foot-point spikes, the velocity is
   capped at `max_speed_mps`, short gaps are bridged by the motion model, paths are split at
   long gaps and cuts, and unlike a moving average the ends of a track are not biased. `kalman`
   is the same forward only (no look-ahead, for live use); `moving_average` is the old 5-frame
   median + moving average.

Before that, `teams.split_team_switches` cuts a track in two where its jersey colour changes team
(an ID swap when two opponents cross), at the frame its box overlaps another most, so relinking
can give each half to the right player. Swaps between teammates are not caught by colour.

## Court mapping, last step (`camera.stabilize_homographies`)

A grid of floor points is mapped to the court every frame. Within each shot, a frame whose grid
lands more than `court.jump_m` from the running median of its neighbours is replaced, and every
grid point's court track is smoothed (Savitzky-Golay, `court.stabilize_window` frames); the
homography is refitted to the smoothed points. Standing players stop shimmering, and a bad
frame no longer teleports everyone.

## Ball (`ball.py`)

* Image track: per frame, the candidate that best continues the track (confidence weighted by
  distance from the last position); impossible jumps dropped; short gaps interpolated.
* Holder: the ball near one of a player's hand points, in box heights so it works at any zoom,
  and moving with them (a pass flying past a player in the picture is not a catch).
* Court position: a floor mapping is only right for points on the floor, and the ball rarely
  is. Held: the holder's position (through dribbles too). In flight: between release and catch
  the ball's horizontal velocity is constant, so the point under it moves in a straight line at
  constant speed, and interpolating between the two holders is its exact ground track; a shot
  goes release, rim, rebounder. Loose with nothing to aim at: the bottom of the ball box,
  projected.

## The 10 Hz table (`output.py`)

The per-frame positions are linearly resampled onto a uniform clock (`output.hz`, 10: one
sample per 0.1 s). A sample is left out when the observations around it are more than 0.2 s
apart, so gaps are never papered over. `coverage` reports players per sample, the share of
samples with all ten players, and the ball's share by how it was placed.

## Speed and acceleration (`kinematics.py`)

On each object's 10 Hz path, split at missing samples, cuts and relink seams: a Savitzky-Golay
quadratic fit over `speed_window_s` (0.5 s) for velocity and `accel_window_s` (1.0 s) for
acceleration. `accel_mps2` is the tangential part (speeding up or slowing down);
`accel_total_mps2` the full vector. Segments under 3 samples get no speed, under 5 no
acceleration.

## Possession and shots (`events.py`)

Possession follows NBA team control: a team gains it after holding the ball for
`events.min_control_s`; passes, shots and loose balls do not change it. Shots are free balls
that reach the rim area; a make is the ball seen above the rim and then, within
`events.max_drop_s`, below it, with the line between crossing the rim height inside the rim, and
the ball seen in the net. Makes are confirmed by the other team gaining control within
`events.confirm_window_s`, and a second make by the same team across a cut with no opposing
control in between is flagged as a likely replay. Points from the release spot against the
three-point arc and corner strip.

## Diagnostics (`diagnostics.py`)

`diagnostics.json` and `frames.csv`: court mapping share and source, keypoints per frame,
rejected and mirror-image fits, cuts; players detected vs placed per frame, tracks, relinks,
short tracks; ball detected and placed; dataset coverage. Read top to bottom: a stage can only be
as good as the ones before it.

## Training data (`training/`)

| Module | |
|---|---|
| `sources.py` | builds one dataset from several (`build`): image and label checks, class-name mapping with a guard for unmapped person classes, background cap, leakage checks, leave-one-dataset-out (`lodo_folds`) and grouped k-fold (`kfold_folds`) |
| `sportsmot.py` | basketball-only SportsMOT zip from the 23 GB download; frames to YOLO, named by game |
| `labels.py` | YOLO rows; missing classes filled from a model (per frame, or a whole dataset with `fill_dataset`); geometry-checked court labels |
| `crops.py` | zoomed half-court crops of full-court keypoint labels |
| `evaluate.py` | per-frame detector scores, HOTA / MOTA / IDF1 through TrackEval, court mapping coverage and PCK, new vs current |
| `tracking_eval.py` | detector + pipeline tracker on labelled sequences, threshold sweeps; Ultralytics BoT-SORT / ByteTrack for comparison |
| `clip_eval.py` | the real pipeline on game clips: scored against SportsMOT tracks (overlay video, ID timeline, per-box table) or, on your clips, sanity checks (players per team, speeds, jumps, duplicate ids) |
| `mining.py` | which frames of your own clips are worth labelling |
| `look.py` | label grids, to check a dataset by eye |

Leakage rules in `build`:

* every source's own train/valid/test split is ignored;
* images are tied when they share a video (file name without frame number and Roboflow's
  export suffix), a SportsMOT game, or look the same (64-bit difference hash within 6 bits),
  across datasets too; tied images form a component and every component is in one split;
* splits are drawn per source by component (a component bigger than twice a split's share
  trains, so one video can't be most of a test split);
* `role="test"` sources (clips kept back) pull every component they touch into test;
* `leakage_report` must show zeros, and also reports how many images were tied across datasets.

Input checks in `build` (counted per source in `checks.yaml`): unreadable or tiny images are left
out and truncated JPEGs re-saved (as Ultralytics' `verify_image_label` does); label rows are
cleaned (polygons to boxes, clipped to the image, no-area / bad / repeated rows dropped, pose rows
checked against `kpt_shape`); an image with no label file is left out, an empty one is background;
background images are capped at 10% of training images; a class name that looks like a person but
maps to none of ours (`team_a`) stops the build. Flat images (black frames) are never tied as
near-duplicates.

Scoring rules in the notebooks: each source is scored only on the classes it labels itself
(SportsMOT's referee, ball and hoop boxes, and the court pseudo-labels, came from the current
models); court frames held back for scoring are chosen before pseudo-labelling; the new model is
compared with the previous one on test images not tied to the dataset the previous model was
trained on, and warnings name any metric where it is worse, but the new model always replaces it
(notebook 01 trains the models the pipeline uses).
