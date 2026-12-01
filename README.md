# CourtVision

NBA broadcast video in; a **10 Hz player tracking dataset** out: the court x, y (metres) of every
on-court player and the ball, ten times a second.

```
broadcast video ─► detect players, referees, ball, hoop (every frame)
                ─► court keypoints ─► image-to-court mapping, carried through pans by camera motion
                ─► track ids (camera-compensated, restarted at cuts) ─► teams by jersey colour, referees
                ─► player court positions (relinked, Kalman/RTS-smoothed, 5 a team) ─► ball court position
                ─► possession changes, shots and makes ─► resample to 10 Hz, speed and acceleration
score bug (OCR) ─► period, game clock, shot clock, score, timeouts ─► checked against NBA.com play-by-play
                ─► tracking.parquet, tracking_wide.csv, events.csv
```

| Column | |
|---|---|
| `sample`, `time_s`, `frame` | sample number, time on the 10 Hz clock, nearest video frame |
| `object`, `id`, `team` | `player` (player id, team) or `ball` (id -1) |
| `x_m`, `y_m` | court position (x along the sideline 0 to 28.65 m, y across 0 to 15.24 m) |
| `vx_mps`, `vy_mps`, `speed_mps` | velocity along the court axes and speed, m/s (players and ball) |
| `accel_mps2` | rate of change of speed, m/s²: + speeding up, − slowing down |
| `accel_total_mps2` | size of the acceleration vector, m/s², which also counts changes of direction |
| `has_ball` | this player holds the ball |
| `possession` | team in possession (NBA "team control": changes only when the other team gains control) |
| `source` | players: `tracked`; ball: `held` (at the holder), `flight` (ground line of a pass or shot), `floor` (loose) |
| `period` | 1 to 4, 5 = first overtime, 6 = second... |
| `game_clock_s`, `clock_running` | game clock in seconds left in the period, and whether it is running (live ball) |
| `shot_clock_s` | shot clock in seconds (empty when it is switched off) |
| `away_score`, `home_score` | the score |
| `away_timeouts_left`, `home_timeouts_left` | timeouts left (from the bug's marks, or counted from the play-by-play) |

Speed and acceleration come from a Savitzky-Golay fit of each 10 Hz path, split at gaps, camera
cuts and relink seams so none of them shows up as a spike. Samples where an object was not seen
for more than 0.2 s are left out, not guessed.

### Game state: score, quarter, game clock, shot clock, timeouts

Read from the broadcast **score bug**, with no setup: words that stay put while the camera moves
mark the bug; their content says which is which (`7:45` or `45.3` is the game clock, two
equal-height numbers side by side or stacked are the scores, a number up to 24 next to the clock
is the shot clock, `4TH`/`Q4`/`OT` the period, rows of 2 to 7 marks by each team its timeouts).
Each field is read by OCR ([RapidOCR](https://github.com/RapidAI/RapidOCR), PP-OCR models, CPU,
offline) only when its picture changes, then decoded as the most likely sequence that obeys the
rules of a score bug (Viterbi): the game clock is stopped or runs at video speed and shows whole
seconds above a minute and tenths below ([NBA Rule 5](https://official.nba.com/rule-no-5-scoring-and-timing/)),
so a run of reads pins it to 0.1 s; scores only go up by 1 to 3; the period only goes up. A
misread is outvoted by its neighbours; nothing is carried more than 5 s into a stretch where the
bug is hidden (a replay), except values the bug shows the same on both sides of it.

When the game is known (`game_state.game_id`: an NBA.com game id or game URL; or found from a date
and the teams in the file name, e.g. `2016-06-19_CLE_GSW.mp4`), the official **play-by-play** is
fetched from NBA.com (the [live data feed](https://cdn.nba.com/static/json/liveData/playbyplay/playbyplay_0041500407.json),
or NBA Stats `playbyplayv3`) and placed in the video by the game clock. It checks the score read
from the bug (and fills it where the bug was unreadable), tells which side of the bug is home, adds
every timeout to `events.csv`, and counts timeouts left under the [2017-18 timeout rules](https://pr.nba.com/nba-rules-changes-2017-18/)
(seven per game, at most four in the fourth quarter and two after its 3:00 mark, two per
overtime; a won coach's challenge is not charged). If the bug's score disagrees with the game's
play-by-play (wrong game id), the play-by-play is not used and `diagnostics.json` says so. The
baskets also tell which jersey team is home: the team that had the ball just before the bug's
score went up scored (`game.json`, `jersey_teams`).
Validated so far on synthetic broadcasts (three bug designs, JPEG down to quality 35, 0.75x to 1.5x
size): every field right in every sample. Check `scorebug_layout.png` on a real game; if a field
is missed, give the boxes by hand in `game_state.fields`.

Also written per run:

* `tracking_wide.csv`: the same data with **one row per 10 Hz sample**: `possession_team`,
  `event` (what happened since the previous sample, e.g. `made_shot 3pt; possession_change made_shot`),
  then `p<id>_team, _x_m, _y_m, _speed_mps, _accel_mps2, _has_ball` per player id and `ball_*`.
* `events.csv` / `.parquet`: possession changes (cause: `made_shot`, `defensive_rebound`,
  `steal_or_turnover`), offensive rebounds, and every shot that reaches the rim with `made`,
  `points` (2 or 3 from the release spot), `shot_distance_m`, shooter, `confirmed` (the other
  team inbounded afterwards) and `replay_suspect`. See `courtvision/events.py` for the rules and
  how reliable each is.
* per-frame tables, `diagnostics.json` (which stage is weak on this clip) and an annotated video:
  ids, team colours, speed and acceleration under each player (red above 10 m/s), the ball's
  speed, a possession banner, flashes for possession changes and shots, and a minimap with
  velocity arrows.
* `teams.jpg`: one crop per player track in rows by team (Team A wears the lighter jersey), then
  the referees, to check the jersey-colour split by eye; unsure tracks have a red frame.
* `game_state.csv` (the game state per sample, with `game_clock` as shown, `bug_visible`, timeouts
  used and `game_state_source`: `bug`, `bug+pbp`, `pbp` or `carried`), `game.json` (teams, game
  id, how well each field was read), `pbp_aligned.csv` (the play-by-play with the video time of
  each action) and `scorebug_layout.png` (the fields found, to check by eye). Every event also
  gets the period, game clock and score.

Starting point: [abdullahtarek/basketball_analysis](https://github.com/abdullahtarek/basketball_analysis).
What CourtVision does beyond it:

| Area | Reference repo | CourtVision |
|---|---|---|
| Court model | 28 × 15 m approximation | true NBA (or FIBA) landmark positions |
| Court mapping | per frame, unchecked | RANSAC with an error gate, carried through pans and zooms by camera motion, bad fits rejected |
| Tracking | ByteTrack on raw boxes | boxes warped into a camera-stable frame, tracker restarted at cuts, broken tracks relinked on the court |
| Ball on the court | projects the ball box (wrong whenever it is in the air) | holder's spot when held, straight ground line of a pass or shot, floor projection only when loose |
| Output | annotated video | uniform 10 Hz table plus diagnostics |
| Game state | none | period, game clock, shot clock, score and timeouts per sample, from the score bug, checked against the official play-by-play |
| Training data | one Roboflow set, random split | several datasets, split by video with near-duplicates tied across datasets, scored per dataset, leave-one-dataset-out cross-validation |

## Models and training data

Two YOLO models, trained in Colab (`notebooks/`), weights in `MyDrive/courtvision/models/`:

| Model | Notebook | Datasets |
|---|---|---|
| `player_detector.pt`: Player, Ref, Ball, Hoop | 01 (part A) | your Roboflow set (v17), Basketball Game Detection, Basketball Broadcast, SportsMOT basketball, your own labelled frames |
| `court_keypoints.pt`: 18 court landmarks | 01 (part B) | the public court-keypoint set (reloc2), plus geometry-checked labels on Basketball Game Detection and Basketball Broadcast frames, your own labelled frames |

How leakage between training and scoring is kept out (`courtvision/training/sources.py`):

* each dataset's own random split is ignored; images are tied by video (file names), by SportsMOT
  game, and by look (an image hash, across datasets), and tied images always share a split;
* clips you keep back for testing pull everything tied to them into test;
* each dataset is scored only on the classes it labels itself, and labels made by a model are
  never used to measure accuracy;
* frames held back for scoring are chosen before any model labels the rest;
* a new model replaces the current one only if it is at least as good on test images the current
  model cannot have seen.

## Quick start (Colab)

1. `notebooks/01_train_models.ipynb`: trains both models in one run, top to bottom. Thresholds
   are tuned for tracking (player threshold by HOTA on held-out SportsMOT clips, scored with
   TrackEval) and saved to `models/tuned_config.yaml`. The models it trains always replace
   `models/player_detector.pt` and `models/court_keypoints.pt` (old ones kept as `*_prev.pt`), so
   everything downstream uses them; a comparison with the previous models is reported, with warnings. Part C runs the real pipeline on held-out SportsMOT games (scored against their
   tracks, with overlay videos and ID timelines) and on your own clips (sanity checks), and saves a
   short tracking dataset per clip in `reports/clips_<RUN_TAG>/`.
2. `notebooks/00_end_to_end_colab.ipynb`: run on a clip; shows diagnostics, the 10 Hz table, a top-down replay and the annotated video. Reads `models/tuned_config.yaml` when it exists.
3. `notebooks/02_collect_frames_to_label.ipynb`: picks the frames of your clips the models get wrong and exports them with pre-labels for Roboflow; corrected, they feed back into 01.

Each notebook has a `BRANCH` setting in its clone cell for testing a pull request. Store the
Roboflow key in Colab **Secrets** as `ROBOFLOW_API_KEY` (and a Hugging Face token as `HF_TOKEN`
for SportsMOT); never paste keys into a cell.

## Quick start (local)

```bash
pip install -e ".[models,dev]"
# weights in models/: player_detector.pt, court_keypoints.pt
courtvision input_videos/game.mp4 --config configs/default.yaml     # -> output/game/tracking.parquet
pytest
```

## Layout

```
courtvision/
  config.py       all settings (configs/default.yaml overrides them)
  court.py        court landmarks in metres, homography fitting
  video.py        frame reading, per-video cache of model passes
  detect.py       the GPU passes: boxes and court keypoints
  camera.py       camera motion, cuts, a court mapping for every frame
  track.py        camera-compensated tracking of players and referees
  kinematics.py   speed and acceleration on the 10 Hz paths
  events.py       possession changes, shots and makes
  scorebug.py     score bug: find its fields, read them by OCR
  gamestate.py    period, clocks, score, timeouts decoded from the reads (Viterbi over the bug's rules)
  pbp.py          NBA.com play-by-play: find the game, fetch, place in the video, timeouts left
  teams.py        team by jersey colour (torso colour histograms, floor ignored, vote per track), referees
  positions.py    court positions: project, relink, smooth, speed
  ball.py         ball: image track, holder, court position
  output.py       the 10 Hz table and its coverage
  diagnostics.py  per-stage numbers and a per-frame table
  render.py       annotated video with minimap
  pipeline.py     run (model passes, cached) and analyze (everything after, no GPU)
  training/       dataset build and cross-validation, labels, crops, scoring, frame mining
tests/            synthetic broadcast camera and clips with known answers
```

More detail: [docs/architecture.md](docs/architecture.md).
