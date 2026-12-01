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
  the game state, then ten player slots, `a1`..`a5` (Team A) and `b1`..`b5` (Team B), each with
  `_id, _x_m, _y_m, _speed_mps, _accel_mps2, _has_ball`, and `ball_*`. A player keeps his slot
  while he is seen and a new id takes the lowest free one, so the width is fixed however many ids
  a game has (the tracker restarts ids at every camera cut: thousands over a full game).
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

## Full games

A 2-hour broadcast is about 216,000 frames (30 fps). What keeps that practical:

* **Model passes in pieces** (`video.chunk_s`, 10 minutes of video): each piece of the detection,
  court-keypoint and camera-motion passes is saved to the cache as soon as it is done, so a Colab
  disconnect loses at most one piece; the next run carries on from there, then merges the pieces
  into one cache file. Cache files are written under a temporary name and renamed, so a file cut
  short by a disconnect is never read as finished.
* **59.94 fps video at every 2nd frame** (`video.max_fps: 30`): the tracker and thresholds are made
  for ~30 fps, and it halves the GPU time. Frame numbers in every table count processed frames.
* **Half precision** for the detector on a GPU (`detection.half`): about twice as fast on a T4.
* Every stage after the models scales linearly: per-frame work uses array slices instead of a
  pandas group per frame, relinking only compares tracks that start within `relink_max_gap_s`
  of another's end and solves each group of candidate links on its own, the team split's
  separation score samples at most 2,000 tracks, and `teams.jpg` shows the 96 longest tracks per
  team. On a synthetic 2-hour game (216,000 frames, 2.7 million boxes, 604 camera cuts) everything
  after the models took 13 minutes on one CPU core with a 3.9 GB memory peak, and the workbook
  (72,000 rows by 102 columns of 10 Hz tracking) 22 seconds.
* The annotated video is written as H.264 through ffmpeg (about 1 GB per hour at 720p instead of
  10+ GB with OpenCV's mp4v), on local disk first and then moved into place.

Not yet measured on a real game: our estimate is about 1.5 hours per game on an A100 and 3 to 4 on
a T4 for the model passes, plus about an hour for each marked-up video.

## Quick start (Colab)

1. `notebooks/01_train_models.ipynb`: trains both models in one run, top to bottom. Thresholds
   are tuned for tracking (player threshold by HOTA on held-out SportsMOT clips, scored with
   TrackEval) and saved to `models/tuned_config.yaml`. The models it trains always replace
   `models/player_detector.pt` and `models/court_keypoints.pt` (old ones kept as `*_prev.pt`), so
   everything downstream uses them; a comparison with the previous models is reported, with warnings. Part C runs the real pipeline on held-out SportsMOT games (scored against their
   tracks, with overlay videos and ID timelines) and on your own clips (sanity checks), and saves a
   short tracking dataset per clip in `reports/clips_<RUN_TAG>/`.
2. `notebooks/00_end_to_end_colab.ipynb`: runs **every full game** in `input_videos/classic_playoffs/`
   (downloaded by `fetch_classic_playoffs.py`; shorter videos such as test clips are skipped) and
   writes, in `output/classic_playoffs/`, **one Excel workbook per game named after it**
   (`2016-06-19 CLE vs GSW.xlsx`: game sheet, 10 Hz tracking, events, players, official
   play-by-play), **a marked-up video for 3 games picked at random**, `games.csv` (dates, teams,
   NBA.com game ids, progress) and each game's full outputs in `data/<game>/`. Each game's NBA.com
   id is looked up from its title's date and teams (NBA Stats scoreboard, else NBA.com's games
   page), so the official play-by-play checks the score bug; where neither answers, paste the
   game's nba.com address into `games.csv` and run again. Resumable: after a Colab disconnect, run all again; finished games are skipped and the
   model passes continue from their last saved piece (every 10 minutes of video). Then it shows
   diagnostics, the 10 Hz table, the game state, a top-down replay and the video for one game.
   Reads `models/tuned_config.yaml` when it exists. Also runs in local Jupyter (Windows, Mac, Linux).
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
  video.py        frame reading (every 2nd frame of 60 fps video), per-video cache of model passes
                  (saved in pieces, so a long game resumes), H.264 writer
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
  batch.py        every game in a folder: which game each video is, NBA.com ids, resumable runs
  excel.py        one Excel workbook per game
  training/       dataset build and cross-validation, labels, crops, scoring, frame mining
tests/            synthetic broadcast camera and clips with known answers
```

More detail: [docs/architecture.md](docs/architecture.md).
