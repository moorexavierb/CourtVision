# Architecture

The goal is one table: the court x, y of every on-court player and the ball, ten times a second,
from NBA broadcast video. Each stage is a function with tables in and tables out, and every
intermediate table is kept on the pipeline's `Result`, so any stage can be inspected in a
notebook. Only `detect.py` needs a GPU; `pipeline.analyze` (everything after the model passes) is
what the tests run, on synthetic clips with a known camera.

```
run(video)
  detect.detect_objects      boxes: frame, role (player, referee, ball, hoop), x1 y1 x2 y2, conf   cached in pieces
  detect.detect_keypoints    (frames, 18, 3) court landmarks                                         cached in pieces
  camera.estimate_motion     frame-to-frame camera motion, candidate cuts                            cached in pieces
  scorebug.read_video        score bug layout, its fields' text at every 10 Hz sample (OCR)         cached
  pipeline.load_pbp          the game's official play-by-play and box score from NBA.com, when known cached
  pipeline.load_rosters      rosters with numbers of the two teams on the score bug (rosters.py)    cached
analyze(...)
  pipeline.build_game_state  period, clocks, score, timeouts per sample (gamestate.py, pbp.merge)
  camera.track_homographies  image -> court mapping for every frame
  camera.confirm_cuts        keep cuts where the mapping really jumps
  track.track_people         track ids for players and referees
  pipeline.assign_teams      team per track by jersey colour, referees by colour, ID swaps split
  identity.build             jersey numbers read per track (OCR, cached), which jersey is which
                             team, teammate ID swaps split (jerseys.py, identity.py)
  positions.player_positions court positions per player per frame, relinked by position and number
  ball.ball_table            ball image track, holder, court position per frame
  output.tracking_table      the 10 Hz table
  pipeline.join_pbp          each official action's moment in the video, matched to the tracked
                             events; names, lineups, official possession per sample (pbp_join.py)
  identity.finish            number and name per player id, merged with the play-by-play's names
  diagnostics                one number per stage, plus a per-frame table
```

Long videos (`video.py`): frames faster than `video.max_fps` are processed at every 2nd frame
(`frame_stride`; frame t is raw frame t x stride everywhere), and the three model passes run in
pieces of `video.chunk_s` seconds (`cached_chunks`): each piece is saved when done, a rerun skips
saved pieces (camera motion hands its state, the last frame and the screen-graphics statistics,
from one piece to the next, so the pieces equal one pass), and the finished pass is merged into
one cache file. `batch.py` runs a folder of full games (resumable, a failed game noted and
skipped) and `excel.py` writes each game's workbook from its output folder.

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
can give each half to the right player. Swaps between teammates are not caught by colour; the
jersey numbers catch them (below).

## Jersey numbers (`jerseys.py`, `rosters.py`, `identity.py`)

* **Reading.** Each player track is sampled every `identity.every_s` (boxes of at least
  `min_height_px`, covered under `max_occlusion`, capped per track and per video). The upper half
  of the box is searched with RapidOCR (PP-OCR text detector and recogniser, ONNX on the CPU, or
  the GPU when onnxruntime has CUDA) at two heights (`scales`), with lower detection thresholds
  than the defaults. A read counts when the text is 0-99 or 00, scores at least `min_score`, and
  its box is number-sized (at most 60% of the crop's height and 70% of its width): on the 1080p
  lebron_block clip the general-purpose models also "read" digits in arms, shorts and blur, always
  as a box covering the whole crop. Reads are cached per crop (frame and box) and saved as they
  come.
* **Evidence.** A read r with score s of a player wearing n: P(r | n) = q M(r, n) + (1 - q) / 101
  with q = 0.9 s, M = 1 for r = n (1 - `partial` for a two-digit n) and `partial` / 2 when r is
  one of n's digits. Reads within `view_gap_s` are one view (their mean log-likelihood); views add.
  The prior is the team's roster (`off_roster` for other numbers), narrowed by the play-by-play's
  lineups (`on_court_share` on the five on the court); without a roster every number is alike.
  A number is decided at posterior `min_posterior`: with a roster, one clear view; without, two
  (three for a one-digit number, which could also be 17 or 70).
* **Rosters.** The teams are the score bug's team codes. Numbers from the game's box score
  (`jerseyNum`, only when its teams are the bug's; else ESPN's roster for that game from the
  GitHub copy, `mirror.box_json`), else `roster_csv`, else NBA.com's `commonteamroster` for the
  season (numbers at its end; else ESPN's season roster from the copy). The jersey team (0, 1) to NBA team: the
  numbers read on each jersey against both rosters, both ways round (log-likelihood ratio at
  least 3), else the bug's baskets and matched made shots.
* **One player or two.** Two tracks are compared by the log-likelihood ratio of one player (one
  number: sum pa pb / prior) against two teammates (two different numbers: (1 - sum pa pb) /
  (1 - sum prior^2)), from their posteriors pa, pb. Court relinking skips candidate links below
  -`refuse_llr`; relinked chains are cut before a track below -`refuse_llr` against the chain so
  far; then one team's pieces are joined agglomeratively, best pair first, while the pooled reads
  stay at `link_llr` or more and the two are on screen together for at most `max_overlap_s`. A
  track whose reads before and after some view are below -`split_llr` is split there, at the
  frame its box overlaps a teammate's most (a swap between teammates).
* **Names.** Each player id's number, decided on all its tracks' reads, is looked up on its team's
  roster; two ids of one team with one number at once are `contested` and not named. The
  play-by-play's votes (pbp_join) name the ids the numbers leave unnamed; `player_names.csv`
  shows both and whether they agree.

Cost: two OCR passes of about 30 and 60 ms per crop on 4 CPU cores (about twice that on Colab's
two). A 30 s clip has about 1,000 crops; a full game is capped at `max_crops` (15,000, about an
hour on Colab), spread over its tracks.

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

`wide_table` (tracking_wide.csv, the workbook's tracking sheet) puts each sample on one row with
ten player slots (a1..a5 for team 0, b1..b5 for team 1): `assign_slots` keeps a player in his
slot while he is seen in consecutive samples and gives a new id the lowest free slot. One column
block per player id would not scale: ids restart at every cut, thousands per full game.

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

## Game state (`scorebug.py`, `gamestate.py`, `pbp.py`)

**Finding the bug.** RapidOCR (PP-OCR detection and recognition, ONNX on the CPU) runs on
`game_state.layout_frames` frames spread over the video. Words found at the same place in many
frames (box overlap 0.4) are the graphics, since the camera moves everything else. Each recurring
word is classified by what it says (`7:45` clock, `45.3` tenths, a number, a period like `4TH` or
`2OT`, a team code) and the fields are assigned by role: the game clock is the most frequent clock
reading; the scores are the best pair of equal-glyph-height numbers aligned side by side or
stacked (side a is the left or top one, the away team in US broadcasts unless
`game_state.home_first`); the shot clock is a number up to 24 near the game clock; each team code
is the nearest one to its score. Word boxes are shrunk to the rows of their glyphs (a detected box
spans its whole line). The median of the bug region over the frames that show it is its usual
look; its pixels that never change tell later whether the bug is on screen (a replay hides it).
Timeout marks: in the brightest (or darkest) value each pixel takes over the frames, rows of 2 to
7 equal, solid, evenly spaced shapes beside each team, outside the text, on both sides with the
same size; a mark is lit when it stands out from the bug's background by more than halfway
between its lit and unlit contrast. `scorebug_layout.png` shows what was found;
`game_state.fields` takes boxes by hand instead.

**Reading.** At every 10 Hz sample, each field's crop is compared with the one last read
(contrast-normalised grey, 3x3 mean, largest difference over 0.3: one changed digit is over 0.5,
JPEG noise under 0.02); only changed crops go to OCR, and a cache of binarised crops catches
values seen before. A game of 2.5 hours (90,000 samples) needs some tens of thousands of OCR
calls, not hundreds of thousands.

**Decoding** (`gamestate.py`): each field is the minimum-cost sequence of states (Viterbi; the
cost of disagreeing with a read, of a start or stop, of a jump) over its rules. Game clock: 7,201
values × stopped/running, one tick per 0.1 s when running, jumps only to the start of a period
(12:00, 5:00 in overtime) or at a video edit; reads above a minute are a one-second interval
(the display truncates), so a running clock is pinned to 0.1 s where its display changes. Shot
clock: 0 to 24.0 s or off, ticking only while the game clock runs, resets to 24 or 14. Score:
up 1 to 3 at a time, a correction down costs more. Period: up by one. Timeouts left: down by one,
back up only rarely (a won challenge). The Viterbi pass keeps only one cost vector per 1,000
samples and recomputes chunks on the way back, so memory does not grow with the game's length.
Reported values: within `max_carry_s` after a consistent read; across a whole gap only when the
reads on both sides agree (the same score; a clock stopped, or running, the whole time). Where the
clock stopped or started inside a gap, the video is decoded in pieces split there, so the clock
before the gap follows its own reads.

**Play-by-play** (`pbp.py`): the game id comes from `game_state.game_id` (an id or an NBA.com
game URL), an id in the file name, or a date and two teams in the file name (or the bug's team
codes), looked up in the NBA Stats scoreboard (`GAMECODE` "20160619/CLEGSW"), NBA.com's games page for
the date (`www.nba.com/games?date=…` links each game as `/game/<away>-vs-<home>-<id>`), or the
GitHub copy of ESPN's schedule with NBA.com ids, or the NBA.com schedule. stats.nba.com gets the
headers Chrome sends from NBA.com's stats pages; a host that has answered is asked again after a
timeout or a busy answer, and a host that fails three times in a row is not asked again in that
run. Sources, tried in order and cached as `pbp_<id>.json` in `output.cache_dir`: the NBA.com
live data feed (`cdn.nba.com/static/json/liveData/playbyplay/playbyplay_<id>.json`, recent
seasons), NBA Stats `playbyplayv3` (stats.nba.com; blocks many cloud servers, Colab included),
and a public copy of `playbyplayv3` on GitHub (`mirror.py`: shufinskiy/nba_data, one archive per
season, kept in `cache_dir/nba_mirror/`; team actions get their team back). `game_state.pbp_file`
takes a saved JSON of any of them. The box score falls back the same way to ESPN's game rosters
(sportsdataverse/hoopR-nba-data, mapped to NBA.com person ids by its crosswalk). Both are normalised into one table; home and away follow from which score rose
when a team scored. Each action is placed at the first run of samples where the decoded clock
shows its period and time at display resolution (an action at 58.0 during a stoppage spans the
stoppage). The bug's score is compared with the play-by-play's within ±3 s of game time (the bug
updates a moment after a basket; free throws share a clock time): agreeing samples keep the bug's
exact timing, the others take the play-by-play's. If the bug's sides agree better swapped, the bug
lists home first; under 50% agreement over 20 samples, the play-by-play is from another game and
is dropped with a warning. Timeouts left are counted from the 2017-18 season on with the rules
of that season (NBA Rule 5 Section VI and the 2017-18 rule changes): seven per team per game, at
most four in the fourth period and two after its 3:00 mark, two per overtime; official timeouts
and a coach's challenge that overturns the call are not charged. Earlier seasons had other rules
(20-second timeouts, more per half), so for them only timeouts used are counted and timeouts left
come from the bug.

The two formats differ, and `pbp.normalize` makes one table of them: the live feed has a row each
for a player subbed out and in, and ids for the assist, steal, block and the player fouled; NBA
Stats `playbyplayv3` writes a substitution as one row `SUB: X FOR Y` (its `personId` is the
player going out), a steal or block as an untyped row sharing the turnover's or shot's
`actionNumber`, the assist only in the description (`(Green 2 AST)`), and leaves the score blank
on rows that did not score. Names in descriptions are matched to players within the team (two
Thompsons, one a team), with the box score's roster when there is one; a name nobody matches gets
a negative id so the lineups can still follow it. The box score (`pbp.fetch_boxscore`: the live
feed, then `boxscoretraditionalv3`, then `v2`; cached as `box_<id>.json`) gives the roster and
the game's starters.

## Play-by-play joined to the tracking (`pbp_join.py`, `lineups.py`)

`pbp_join.join` runs after the game state, when the play-by-play was used. The module docstring
has the rules; in short:

* **Placement.** `pbp.merge` only gives the samples where the clock showed an action's time. Each
  action then gets one sample: a basket or made free throw where the bug's score reached its
  score (`bug_lag_s` earlier); an action the tracker matched at the tracked event (accepted only
  inside the action's clock window ±0.5 s); a whistle where the clock stopped; the rebound of a
  missed last free throw where it started again; other live-ball actions in the middle of their
  clock second; the rest spread in order through the stoppage. A steal shares its turnover's
  sample, a block its shot's. The longest run of placements in play-by-play order is kept
  (longest non-decreasing subsequence); the others are spread again between their neighbours.
  Baskets the bug's score shows happened before or after the clip are `not in the video`.
* **Matching** (`match`): greedy one to one by cost `|dt| + 2 s (other team) + 1 s (other
  result)`, within `match_window_s` (+1 s for turnovers). Made shots are matched first to decide
  which jersey team is which NBA team (`decide_sides`, with the bug's basket votes), then
  everything, then the actions are placed again with the matches as anchors.
* **Names** (`name_players`): matched shots, rebounds and steals vote the official player onto the
  tracked id when the jersey team agrees; 60% of an id's votes names it.
* **Lineups** (`lineups.py`): a period's starters are everyone who acts, or is subbed out before
  being subbed in, during the period (technical fouls and ejections ignored: a bench player can
  draw one); a team with fewer than five found asks the box score for the period's first seconds
  (`RangeType=2`, tenths of a second from the opening tip), else uses the game starters, else
  carries the previous period's five as a guess. Subs walk the five forward; a run of subs at
  one clock time all take effect together. `lineup_ok` is true where both fives have five known
  players.
* **Official possession** (`official_possession`): team control changes on a made field goal, a
  made last free throw (not after a technical, flagrant or clear-path foul, where the shooting
  team keeps the ball), a defensive rebound, a turnover or a steal; at a period's start and after
  a jump ball, it is the team whose next shot, turnover or free throw shows it had the ball. The
  live feed's own `possession` field wins where it is given.
* **Per sample** (`per_sample`): the last action at or before each sample, by placed sample and by
  game clock, gives `pbp_possession`, `pbp_event` and both fives in `tracking_wide.csv`.
* **Checks** (`checks`, `summary_line`): official baskets in the video the tracker found, tracked
  makes that are official, made/missed and two/three agreement, median shot distance error,
  free throws matched, team agreement, the median timing offset and possession agreement, written
  to `diagnostics.json` and the workbook's Game sheet.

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
