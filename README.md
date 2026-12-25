# Driver Drowsiness Detection

A driver drowsiness detection system built with Python, OpenCV and the MediaPipe Face Landmarker.
It follows the driver's eyes, mouth and head in ordinary camera images, combines blinks, long eye closures, yawns, head
drops and PERCLOS into one state (NORMAL / ATTENTION / FATIGUED) and sounds an alarm. It is a single-person project, built
in eight work packages (WP), all of which are implemented. It is a prototype: it was not tested in a moving car.

## Features

- 478-point face landmarks from a camera or a video file (MediaPipe Face Landmarker, Tasks API).
- **Privacy mode:** the camera image is discarded and only the face mesh is drawn on a black canvas.
  The application never writes any frame to disk.
- **Eye tracking (EAR):** 3-second calibration, blink counting, slow-blink counting and a warning for
  eye closures longer than 1.5 s. EAR value, threshold and a 10-second EAR graph are shown live.
- **Yawn tracking (MAR):** mouth aspect ratio, a yawn counter, the number of yawns in the last 5 minutes and a
  10-second MAR graph.
- **Head pose (solvePnP):** pitch, yaw and roll from six landmarks; a head drop (more than 20 degrees forward from the
  calibration pose for at least 1 s, or the face disappearing for 1 s right after a forward movement) is detected.
- **PERCLOS:** the share of closed-eye time in the last 60 s.
- **Decision and alarm:** NORMAL / ATTENTION / FATIGUED from the indicators above, with an audible alarm while
  FATIGUED; every event is written with its time to a CSV file in `logs/`.
- **Driver profile:** the normal EAR of a rested driver can be kept between drives (`--profile NAME`), so a driver who is
  already tired when the system starts is judged against the rested baseline.
- **Sunglasses mode:** the eye based measures are switched off (the eyes are hidden); yawns and head drops still count.
- Tools to measure the face detection rate, label blinks and yawns by hand, review the labels against the detections and
  evaluate the detectors, including a large evaluation against the YawDD+ labels (see WP5 below).

## Setup (Python 3.12 is required; MediaPipe does not support 3.13)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the model (about 3.7 MB, the official Google MediaPipe model) to `models\face_landmarker.task`:

```powershell
New-Item -ItemType Directory -Force models
curl.exe -L -o models\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

Check the installation with the unit tests (`.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`, then
`.\.venv\Scripts\python.exe -m pytest tests`) and start the application with `start.bat` or `.\.venv\Scripts\python.exe gui.py`.
The YawDD videos are only needed for the evaluations and the demo videos (see "Data and privacy").

Install `opencv-contrib-python` only (do not also install `opencv-python`; the two conflict).

## Usage

### Desktop application (WP6)

Double-click `start.bat`, or run:

```powershell
.\.venv\Scripts\python.exe gui.py
.\.venv\Scripts\python.exe gui.py --source data\YawDD\video.avi --start      # open a video and start at once
```

Choose the camera (and its number) or a video file, optionally type a driver profile name and press **Start**. The first
3 s are calibration (head straight, eyes open, looking at the camera). The window shows:

- the video with the face contour, eye and mouth points (in privacy mode only the face mesh on black; videos without image
  sharing permission switch to privacy mode by themselves), with a coloured frame while the state is not NORMAL
- the state NORMAL / ATTENTION / FATIGUED in a coloured box with its reasons, and the calibration countdown
- the measurements: face found, EAR and its threshold, eyes open / closed (with duration), MAR, mouth, head angle,
  PERCLOS, blinks, long eye closures, yawns (total and last 5 min), head drops, alarms and processing speed
- live EAR and MAR graphs of the last 10 s with their thresholds
- options that also work while driving: privacy mode (`g`), sunglasses mode (`s`), low light enhancement with CLAHE
  (`c`, see "Low light and CLAHE" below), alarm sound (`m`); buttons to recalibrate (`r`) and to save the driver profile
  (`p`); `Esc` stops

Every event is written to `logs/session_<date>_<time>.csv`; when the drive ends (Stop, end of the video or closing the
window) a summary window shows the duration, the face detection rate, the counts, the alarms, the highest PERCLOS and the
log file. The video is processed in a background thread, so the window stays responsive; no image is ever saved.
Unexpected errors are written to `app_log.txt`.

### OpenCV window (command line)

The original live window is still available, e.g. for quick tests:

```powershell
.\.venv\Scripts\python.exe app.py                                   # camera
.\.venv\Scripts\python.exe app.py --source data\YawDD\video.avi     # video file
.\.venv\Scripts\python.exe app.py --pick                            # choose a video in a file dialog
.\.venv\Scripts\python.exe app.py --privacy                         # start in privacy mode
.\.venv\Scripts\python.exe app.py --sunglasses                      # start with eye tracking off
.\.venv\Scripts\python.exe app.py --no-sound --no-log               # no audible alarm, no session CSV
.\.venv\Scripts\python.exe app.py --profile samet                  # use / create the saved normal EAR of this driver
```

Keys: `g` toggle privacy mode, `r` recalibrate and reset counters, `s` toggle sunglasses mode, `m` mute / unmute the
alarm, `p` save the calibration as the driver profile, `q` / `ESC` / window close button quit.

**Decision (WP4).** FATIGUED (audible alarm): eyes closed longer than 1.5 s, or PERCLOS above 20 %, or a head drop.
ATTENTION (visual warning): 3 or more yawns in the last 5 minutes, or PERCLOS above 15 %. Otherwise NORMAL.
FATIGUED is kept for 1.5 s after its last cause so the alarm does not stutter. PERCLOS is only used once 20 s of
the 60 s window have been observed. During the 3 s calibration the state is always NORMAL. In sunglasses mode only
yawns and head drops count. The head drop is measured against the pose in the first 3 s, so sit upright at the start. When the head really falls forward
the face detector usually loses the face (in the live test about 3.5 s in 9 of 10 trials, after a forward movement of only
10-20 degrees), so a face that disappears right after a quick forward movement counts as the head being down; a face lost
without such a movement (a hand, turning away) does not.

**Eyes.** During calibration (first 3 s) look at the camera with open eyes. The EAR threshold is the median
EAR multiplied by 0.72 (limited to 0.10-0.28). A closure of 0.066-0.40 s (at least 2 closed frames) is a **blink**, 0.40-1.5 s a
**slow blink**, and an eye closure that reaches **1.5 s** raises a **long eye closure** warning while the eyes
are still closed. Shorter dips and single closed frames are treated as noise. A face lost for less than 0.3 s during a
closure does not end it; a longer loss discards it.

**Mouth.** MAR = ||p13 - p14|| / ||p78 - p308|| (inner lips over inner mouth corners). The mouth counts as open
above MAR 0.35; an opening is a **yawn** if it stays open for at least **1.2 s** and reaches MAR 0.5 at least once.
Dips shorter than 0.2 s do not end an opening, a face lost for less than 0.5 s neither. The yawn warning appears
while the mouth is still open.

Sunglasses hide the eyes, so eye-based measurements are not reliable with them. For YawDD files whose name
contains "SunGlasses" the app switches to sunglasses mode by itself.

`demo.bat` is a small demo menu for Windows (camera, sample videos, results page, file dialog). `eye_tests.bat`,
`yawn_tests.bat` and `system_tests.bat` are the menus for the blink, yawn and system (WP4 / WP5) tests and evaluations.

## Measurements

Face detection rate and speed on a folder of videos (WP1 targets: >= 90 % and >= 15 fps):

```powershell
.\.venv\Scripts\python.exe measure_detection.py data\YawDD --output yawdd_detection_rate.csv
.\.venv\Scripts\python.exe tools\results_page.py        # HTML summary of the CSV
```

Blink detection (WP2 targets: >= 85 % of manually counted blinks, >= 90 % of planned closures longer than
1.5 s), using `eye_tests.bat` or directly:

```powershell
.\.venv\Scripts\python.exe tools\test_videos.py label    # label the videos listed in labels\test_videos.txt
.\.venv\Scripts\python.exe tools\evaluate_blinks.py      # compare detection with the labels (tolerance 0.25 s)
.\.venv\Scripts\python.exe tools\controlled_test.py      # live test: close eyes at the high beep, keep them closed until the low beep (3.5 s)
```

To label a video set again from scratch (the first labels are kept in a `previous` folder) use
`tools\test_videos.py label --fresh` (add `--kind yawn` for yawns); `tools\compare_labels.py` then shows how well
the two labeling rounds agree. `tools\test_videos.py one` (add `--kind yawn`) lets you pick a single video from the
list and either continue or redo its labels.

To see where your labels and the detections of the system agree, use `tools\review_events.py` (option 8 in
`eye_tests.bat`, option 9 in `yawn_tests.bat`). It plays a test video and shows below it the EAR / MAR curve, your
labels (green = found, red = missed) and the detections (blue = matches a label, orange = no label) on one timeline.
Click on the timeline to jump, `n` / `p` jump to the next / previous mismatch, `g` toggles privacy mode.

Yawn detection (WP3 targets: >= 85 % of manually counted yawns in 5 test videos, at most 1 false yawn per talking
video), using `yawn_tests.bat` or directly:

```powershell
.\.venv\Scripts\python.exe tools\pick_test_videos.py                       # picks the 5 test videos (fixed rule and seed)
.\.venv\Scripts\python.exe tools\test_videos.py label --kind yawn          # label them: B in the middle of each yawn
.\.venv\Scripts\python.exe tools\evaluate_yawns.py                         # recall on labels + false yawns in talking videos
```

Labeling rules (second labeling round): mark a **blink** when the eyelids visibly close (press B at the moment
they are lowest; partial flutters where the pupil stays visible are not marked) and mark a **yawn** once, in the
middle of the wide-open mouth. The 5 yawn test videos were chosen by a fixed rule and seed
(`tools/pick_test_videos.py`); the 5 blink test videos are 3 without glasses and 2 with glasses (no sunglasses).

Label files in `labels/` store video paths relative to the YawDD folder. The folder is found through the
`YAWDD_DIR` environment variable, `data\YawDD`, or a sibling folder named `YawDD dataset`.

Head drop, PERCLOS, decision and the evaluation of WP4 and WP5 (menu: `system_tests.bat`):

```powershell
.\.venv\Scripts\python.exe tools\head_test.py                # live test: nod forward at the high beep, hold until the low beep (privacy mode, no image saved)
.\.venv\Scripts\python.exe tools\build_series_cache.py       # EAR / MAR / head angles of all YawDD videos as numbers (once, about 20 min)
.\.venv\Scripts\python.exe tools\yawddplus.py download       # public YawDD+ yawn labels (76 MB, non-commercial research use), then:
.\.venv\Scripts\python.exe tools\yawddplus.py convert
.\.venv\Scripts\python.exe tools\evaluate_yawns_plus.py      # precision / recall / F1 of the yawn detector on all YawDD videos
.\.venv\Scripts\python.exe tools\tune_yawn.py                # yawn rule search with participant-wise cross-validation
.\.venv\Scripts\python.exe tools\evaluate_system.py          # alarms per minute of the complete system on the driving videos
.\.venv\Scripts\python.exe tools\perclos_uta.py              # PERCLOS of alert / low vigilant / drowsy UTA-RLDD videos
.\.venv\Scripts\python.exe tools\tune_perclos.py             # PERCLOS thresholds against false alarms and UTA-RLDD
.\.venv\Scripts\python.exe tools\validate_head_pose.py       # head pitch against MediaPipe's own pose estimate
.\.venv\Scripts\python.exe tools\head_angle_check.py         # head angle against the angle read from a phone's inclinometer
.\.venv\Scripts\python.exe tools\performance_report.py       # tables and charts in docs\performance_report.md
```

The evaluation tools need the packages in `requirements-eval.txt` for the charts (matplotlib; pandas and scikit-learn
are listed because the project plan names them, the metrics are also checked against scikit-learn in the tests).
The YawDD+ labels are public but are not redistributed here: `tools/yawddplus.py` downloads them from the authors.
`tools/pick_blink_videos.py` adds 10 more blink test videos (fixed rule and seed) to `labels/test_videos.txt`, 15 in
total; label them with `eye_tests.bat` option 1 and evaluate with option 3.

### Results so far

| Measurement | Result | Notes |
|---|---|---|
| Face found in frame (YawDD, 349 videos) | 99.4 % | share of frames with a face, **not** landmark accuracy |
| Face found in frame (UTA-RLDD, 18 videos, first 300 frames each) | 99.9 % | 6 participants x 3 states; phone videos, shown only in privacy mode |
| Processing speed | about 84 fps (detection only), 63 fps with trackers, drawing and graphs | CPU only; target is 15 fps; `docs/performance_report.md` reports 83 fps for the detector plus all trackers, without drawing |
| Blink detection (15 videos, 104 labeled blinks) | 86.5 % recall, 85.7 % precision, F1 86.1 % | the first 5 videos alone: 96.9 % recall (31 of 32); the 10 videos added later and never used for any tuning before: 81.9 % (59 of 72); leave-one-video-out validation of the parameters: 86.5 % |
| Controlled long-closure test | 10 of 10 caught (100 %) | 3.5 s closure commands, one person (the developer), one session; no long-closure alarm outside the commands; an earlier attempt with 2.5 s commands failed because of the test design |
| Yawn detection, labeled recall (5 videos) | 100 % (7 of 7 labeled yawns), no extra detections | very small sample |
| Yawn detection against YawDD+ (320 mirror videos, 160 yawns of at least 1 s) | precision 98.5 %, recall 84.4 %, **F1 90.9 %** | 5-fold cross-validation over participants: F1 90.3 %; dash camera (29 videos, never used for choosing): F1 90.9 % |
| False yawns, 100 YawDD talking videos | 3 in total, at most 1 per video (target met in all 100) | rule 0.35 / 0.5 / 1.2 s / 0.2 s (see below) |
| False yawns, 105 YawDD normal videos | 0 | |
| Alarm delay after 1.5 s of closed eyes | at most 0.03 s (10 live camera trials); the alarm thread starts beeping within a few ms | WP4 target: at most 0.5 s; the delay is at most one frame |
| False alarms, normal driving without sunglasses (92 YawDD videos, 32 min) | 0.12 per minute (4 alarms in 2 videos: 2 eyes closed, 2 head drop) | WP4 target: below 1 per minute; talking videos 0.68 per minute, see below |
| PERCLOS on UTA-RLDD (6 participants, alert vs drowsy) | higher in the drowsy video for 5 of 6 participants (alert 1.3-4.5 %, drowsy 3.4-16.8 %) | person dependent, see below |
| Controlled head drop test (nod forward over 20 degrees) | **10 of 10 caught (100 %)** in the repeated live test; the first attempt, with the angle rule only, caught 0 of 10 | one person, one session; the face was lost for about 3.4 s in every trial and the tracked angle reached only 11-22 degrees, so the catches rely on the lost-face rule; no head drop outside the commands; the angle estimation itself is checked with synthetic projections (error below 1 degree) |

6 of the 349 YawDD videos are below 90 % face found (84.1-89.9 %, all mirror camera; none of them is a test video).
There are two causes. In 3 normal driving videos the driver turns the head further to the side: the camera under the
mirror already sees the face at a yaw of -30 to -50 degrees, and 12-23 degrees more turn the face into a profile that the
detector loses for up to 2 s. In 3 yawning videos the face mesh is lost for moments when the mouth is opened extremely
wide (MAR 0.85-1.73); most of these losses are shorter than 0.5 s and are bridged by the face-loss tolerance of the trackers.

### How the yawn rule was chosen (WP3, improved in WP5)

The first rule (open above MAR 0.4 for 1.3 s, peak 0.5) was chosen by hand from video-level counts on 307 YawDD
mirror videos: the proposal's starting values (open above MAR 0.6 for 1 s) found an event in only 78 % of the yawning
videos, a lower threshold with a peak condition raised this to 92 %, and the duration was raised from 1.0 to 1.3 s to
remove 3 false yawns in one sunglasses talking video. That number is only "videos with at least one event", not a
recall, and the settings were tuned and evaluated on the same videos.

In WP5 the public YawDD+ labels (see `tools/yawddplus.py`, below) gave a frame-level reference for all 320 mirror
videos (160 yawns of at least 1 s, median 2.9 s) and 29 dash camera videos. With them the rule was searched properly
(`tools/tune_yawn.py`): 420 rules (open threshold, peak, minimum duration, gap tolerance) were scored by F1 against
YawDD+ with the extra requirement of the project plan that no talking video has more than one false yawn. A
5-fold cross-validation over the 90 participants (the rule is chosen on 4/5 of the participants and measured on the
held-out 1/5) estimates the quality honestly. Result: the old rule had an F1 of 86.1 % (precision 100 %, recall 75.6 %);
the best rule that respects the talking requirement, **open 0.35 / peak 0.5 / minimum 1.2 s / gap 0.2 s**, reaches
F1 90.9 % on all mirror videos (precision 98.5 %, recall 84.4 %) and **90.3 % cross-validated**. On the 29 dash camera
videos, which were never used for the choice, it reaches F1 90.9 % (precision 93.3 %, recall 88.6 %; the old rule 86.9 %). Without the talking requirement
the search prefers a minimum duration of 0.8 s (F1 91.4 %), but that gives up to 3 false yawns in one talking video,
so it was not used. With the final rule 3 of the 100 talking videos contain one false yawn, none contains more, and the
105 normal videos contain none; the 7 yawns labeled by hand are all found. In the cross-validation the bound of one false
yawn per talking video held in 4 of the 5 held-out participant groups (in one group a talking video had 3 false yawns), so it is
not guaranteed for new drivers.

**Limitations:** the final rule was still selected on the whole mirror set (the cross-validation shows how well the
selection procedure generalizes to other participants, not the exact final numbers), YawDD+ was made by other researchers
and its quality was not checked here, and the dataset has 90 participants recorded in
one car with two camera positions.

### Head pose validation and ideas that were tested but not adopted

**Head angle.** There is no ground truth for the head angle in YawDD, so `tools/validate_head_pose.py` compares our solvePnP
pitch with the head pose that MediaPipe itself estimates (its facial transformation matrix) on 16 randomly chosen
videos (fixed seed). In the 10 videos in which the head moves by at least 8 degrees the two agree well on the movement:
median correlation 0.87 (0.98 in the video with the largest movement), median RMS difference 2.1 degrees after removing
the constant offset. The scales differ, though: our pitch changes only about 0.6 times as much as MediaPipe's (median slope
0.62). That fits the live head test, where the tracked angle reached only 11-22 degrees during a full nod, and it means the
20 degree threshold of our angle corresponds to roughly 30 degrees of the MediaPipe pose. Neither estimate is an absolute
measurement; the generic 3D face model and the focal length equal to the image width are approximations.
`tools/head_angle_check.py` (option A of `system_tests.bat`) gives a real reference: with the angle read from a phone's
inclinometer held against the head it fits our angle and MediaPipe's against the true angle at 4 or more poses and prints the
factor that would make our angle correct. The result of this measurement decides whether our angle needs a scale correction;
until it has been done the 20 degree threshold refers to our own angle.

**Calibration that follows the open-eye level.** The first 3 s are not always representative of a driver (one normal video
has an EAR of 0.44 at the start and 0.27 afterwards). A baseline that follows the median of the open-eye frames of the last
15-60 s was tested on the complete system: blink F1 87.3 % instead of 86.1 %, talking videos 0.50 instead of 0.68 alarms per
minute, normal driving unchanged (0.12), but the alarm time of the PERCLOS rule in the drowsy UTA-RLDD videos fell from 9.1 %
to 4.0 % because a slowly closing eye is accepted as the new normal. The drowsiness indicator matters more than the false alarms
of talking drivers, so it was not adopted.

**Ignoring eye closures while the mouth is open.** In the talking videos 8 of the 16 eye-closure alarms happen with a mostly
open mouth (laughing, speaking), but the same rule would also silence all 23 such alarms in the yawning videos and 1 of the 9
eye-closure alarms in the drowsy UTA-RLDD videos (people who fall asleep often open the mouth), so it was not adopted.

### PERCLOS and the decision thresholds (WP4, improved in WP5)

PERCLOS is the share of time with EAR below the personal threshold in the last 60 s. On the 6 UTA-RLDD participants
(10-minute videos, every 3rd frame analysed) it is higher in the drowsy than in the alert video for 5 of 6 participants with
the personal calibration of the first 3 s of each video (6 of 6 when the threshold of the alert video is used). The
difference is large for two participants (alert 1.5 % / 4.3 %, drowsy 14.9 % / 16.8 %) and small for the others
(alert 1.3-4.5 %, drowsy 3.4-6.2 %); participant 06 has a higher PERCLOS in the low vigilant video (12.6 %) than in the
drowsy one (3.4 %). So PERCLOS alone is a weak and person dependent indicator here, which is why the decision combines it
with the eye closure, yawn and head drop indicators.

The proposal's starting thresholds (ATTENTION above 10 %, FATIGUED above 15 %) gave 1.03 alarms per minute in the 90 YawDD
talking videos of drivers without sunglasses (speaking and smiling narrow the eyes), 0.16 per minute in the normal driving
videos. `tools/tune_perclos.py` replays the complete system with other thresholds: **ATTENTION above 15 %, FATIGUED above
20 %** gives 0.68 alarms per minute in talking videos and 0.12 in normal driving, and still raises the alarm for 9.1 % of
the time of the drowsy UTA-RLDD videos (12.0 % with the old thresholds) against 0.0 % of the alert ones. The choice is a
trade-off made on the same videos it is measured on.

**Closure level and driver profile (tested in WP5).** Two ways to strengthen PERCLOS were tried on the cached data.
(1) A stricter closure level, closer to the classical PERCLOS that counts eyes that are 80 % closed (EAR below 0.30-0.50
times the normal EAR instead of 0.72): the ratio of drowsy to alert PERCLOS rises (2.8 times at 0.72, 12 times at 0.30,
6 of 6 participants higher in the drowsy video at 0.30 instead of 5 of 6), but the false alarms of talking drivers
rise in the same proportion. With thresholds re-chosen for each level, the level 0.72 with 15 % / 20 % still keeps
the alarm sounding for the longest time in the drowsy videos at the same talking false alarm rate (9.1 % of the time against at most 4.6 %
for the stricter levels), so it was kept; `DrowsinessMonitor(perclos_ratio=...)` can still change it.
(2) A **driver profile**: the normal EAR of a rested driver is saved (`app.py --profile NAME`, folder `profiles/`, one number
and a date) and used from the first frame of the next drives. Calibrating on the first 3 s of every UTA-RLDD video, which
for a drowsy video already shows drowsy eyes, gives an alarm time of 9.1 % in the drowsy videos; with the normal EAR of the alert
video of the same participant, as a profile would give it, it is 14.1 % (low vigilant 4.7 % instead of 2.0 %), still 0.0 % in the
alert videos (the YawDD videos have no second, rested recording of the same driver, so the effect of a profile on their false
alarms could not be measured). The profile was adopted. It only helps when the profile was made
while the driver was rested; the r key discards it for the current drive, the p key saves the current calibration as the profile.
During the first 3 s of a drive with a saved profile the open-eye EAR of that day is measured too: if it is more than 20 % below the
profile the screen shows a warning (tired eyes, or a profile that was made when the driver was already tired), and a profile
older than 30 days is reported.

### Blink parameters and the personal EAR threshold (WP2, re-examined with 15 videos in WP5)

With the first 5 labeled videos the detector found 93.8 % of the blinks. When 10 more blink test videos were picked with a
fixed rule and labeled, the same detector found only 76.0 % of the 104 blinks in all 15 videos (about 68 % in the 10 new
ones), so the first result had been too optimistic. Most missed blinks were dips that lasted only 2 frames (0.067 s at
30 fps) and were thrown away by the minimum blink time of 0.10 s.

A grid over the threshold ratio (0.72-0.88) and the minimum blink time (0.033, 0.066, 0.10 s) was evaluated on all 15
videos. A minimum of **0.066 s together with at least 2 closed frames** (single noisy frames never count, at any frame
rate) with the ratio 0.72 gives 86.5 % recall, 85.7 % precision and F1 86.1 % (before: 76.0 % / 85.9 % / 80.6 %). Leave-one-video-out validation
(the setting is chosen on 14 videos and measured on the 15th) picks this setting every time and gives the same 86.5 % /
85.7 %. A higher ratio or a minimum of one frame (0.033 s) adds many false alarms (precision 66-81 %). A relative rule
(EAR divided by the open-eye level of the last 5 or 10 s) was worse (F1 76-79 % in leave-one-video-out). On the first 5 videos the
earlier attempts to catch two very shallow blinks (lowest EAR 0.197 and 0.230 against a threshold of 0.217), by changing the
ratio, with a relative rule or with the `eyeBlinkLeft/Right` blendshape scores of the Face Landmarker, did not give a robust
gain either: the blendshape variant worked only in a narrow band (ratio 0.70: 0 false alarms; 0.68 loses recall, 0.74 adds
false alarms) and the scores of those two blinks (0.40, 0.42) were not above the video's normal noise.

14 labeled blinks are still missed, 9 of them in two videos of men with glasses (6 and 3 missed blinks). Looking at enlarged
eye crops of these videos (both have image sharing permission "yes"; the crops are not part of the repository) shows two
different causes, both related to the glasses and the low resolution (the eye is only about 34 pixels wide and 11 pixels
high when open, in every YawDD video):

- `19-MaleGlassesmoustache-Normal` (6 of 8 missed): a bright reflection on the lens covers the eye completely. No eyelid is visible
  in the image and the EAR stays at 0.34-0.37 through the labeled blinks, so no method can find these blinks from the EAR.
- `30-MaleGlasses-Normal` (3 of 4 missed): the eye is visible but small and dim behind the lens, and the blink is real (the eye
  closes between 8.54 s and 8.64 s), yet the EAR only falls from 0.34 to 0.25 and stays below the threshold (0.257) for a single
  frame, which is not counted as a blink (at least 2 closed frames).

Simple image quality measures do not show this: the eye region of the glasses videos is not less sharp, less contrasted or darker
than that of the videos without glasses (the per-video recall has no relation to sharpness, contrast, brightness or eye size,
rank correlation 0.15 or less in absolute value), and the glare measure that counts saturated pixels is 0 % because the
reflection is bright grey, not saturated. The EAR of the glasses videos is noisier (median change between frames 0.0031
against 0.0022 without glasses; 0.0060 in video 19). The YawDD recordings (640 x 480, no infrared light) are the limit;
a camera with a higher resolution or infrared illumination, as used in cars, would help glasses wearers most.

**Fixed versus personal threshold.** On the same 15 videos a fixed EAR threshold of 0.21 (the example value in the project plan) gives
81.7 % recall and 81.7 % precision (F1 81.7 %), the best fixed value 0.18 gives F1 82.4 %, 0.23 gives 80.6 % and 0.27
gives 69.1 %; the personal threshold (0.72 x median EAR of the first 3 s) gives F1 86.1 %. The personal thresholds of the 15 videos
range from 0.155 to 0.257, so no single fixed value fits everybody; the calibration is worth about 4 percentage points of F1 here and
protects against badly chosen values.

**Low light and CLAHE.** Night driving was a risk in the project plan, with contrast enhancement (CLAHE) as the planned answer.
`tools/low_light_test.py` darkens every frame of the 15 labeled blink videos (brightness x0.25 or x0.12 plus a little noise; frames are
kept in memory only) and runs the same detection with and without CLAHE on the lightness channel (clip limit 2, 8 x 8 tiles):

| Condition | Face found | Blink recall | Precision | Recall without / with glasses |
|---|---|---|---|---|
| Original | 99.5 % | 86.5 % (90/104) | 85.7 % | 96.2 % / 76.5 % |
| Original + CLAHE | 99.5 % | 87.5 % | 86.7 % | 94.3 % / 80.4 % |
| Dark (x0.25) | 99.6 % | 77.9 % | 87.1 % | 92.5 % / 62.7 % |
| Dark (x0.25) + CLAHE | 99.7 % | 81.7 % | 89.5 % | 92.5 % / 70.6 % |
| Very dark (x0.12) | 99.2 % | 57.7 % | 93.8 % | 81.1 % / 33.3 % |
| Very dark (x0.12) + CLAHE | 99.4 % | 66.3 % | 84.1 % | 84.9 % / 47.1 % |

The face is still found in the dark, but the small eye opening is lost in the noise, mostly behind glasses. CLAHE gets back part of
the loss, costs about 4-5 ms per frame and does not hurt in normal light, so it is an option of the desktop application (checkbox or the `c` key; `app.py` has no CLAHE).
The darkening is artificial; a real night recording, ideally with infrared light, would be the proper test.

Run the unit tests with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests
```

### Integration test and bug list (WP7)

`tools/integration_test.py` (`system_tests.bat` option B, or C with 30 s of camera at the end) runs the complete application
on 14 videos that cover the driver groups: female and male drivers, no glasses, glasses, sunglasses, a moustache, normal
driving, talking, yawning, the mirror and the dashboard camera, odd file names (`x.avi.avi`, `x .avi`) and two UTA-RLDD
phone videos without sharing permission. It tests two levels: the drive session with the real detector while all options
are switched during the drive (privacy, CLAHE, sunglasses on and off, recalibration, saving a profile), and the desktop
application itself, started once per video. All 14 videos pass on both levels, and a 30 s run on the laptop camera in
privacy mode also finished without errors (842 frames, a face in all of them). The results are in `docs/integration_test.md`; every bug found during the
project and its fix is listed in `docs/bug_list.md`.

### Tests with other people

The controlled tests so far were done by one person. Other people can take the same tests; the results of all participants go to the same
files (`controlled_test_results.csv`, `head_test_results.csv`) with a participant column, and `tools/performance_report.py` shows one row
per participant. Ask for the person's permission first; only numbers are stored (no image), and a code such as `P2` is better than
a real name when the tool asks for the participant.

1. Eye closure: `eye_tests.bat` option 4. Sit about 50-60 cm from the camera in good light, look at the camera for the 3 s calibration, close
   your eyes at the high beep and keep them closed until the low beep (10 trials, about 2 minutes).
2. Head drop: `system_tests.bat` option 1. Sit upright for the calibration, nod forward (chin towards the chest) at the high beep and hold it
   until the low beep, then sit up again (10 trials, about 2 minutes). The face is usually lost during the nod; that is expected.
3. Optional: the head angle check (`system_tests.bat` option A) with a phone inclinometer, see above.

People with glasses are the most valuable participants (the blink detector is weakest there).

## Project structure

- `drowsiness/landmarks.py`: Face Landmarker wrapper (478 points), eye and mouth point indices
- `drowsiness/source.py`: frame reading from a camera or a video file
- `drowsiness/drawing.py`: normal and privacy-mode drawing, EAR/MAR graphs, warning banners
- `drowsiness/eye.py`: EAR computation, calibration, blink and long-closure tracker
- `drowsiness/mouth.py`: MAR computation and yawn tracker
- `drowsiness/eye_evaluation.py`, `drowsiness/mouth_evaluation.py`: matching detections with manual labels
- `drowsiness/controlled.py`: flow of the controlled long-closure test (commands, trials, diagnostics)
- `drowsiness/consent.py`: per-video image sharing permission (see below)
- `drowsiness/head.py`: head pose (solvePnP) and head drop tracker; `drowsiness/perclos.py`: PERCLOS over 60 s
- `drowsiness/decision.py`: NORMAL / ATTENTION / FATIGUED rules; `drowsiness/alarm.py`: audible alarm;
  `drowsiness/session_log.py`: event CSV; `drowsiness/profile.py`: saved driver profile; `drowsiness/monitor.py`: everything together, used by the app, the
  evaluations and the tests
- `drowsiness/dataset.py`, `drowsiness/metrics.py`, `drowsiness/evaluation.py`: YawDD file names and cache, precision /
  recall / F1 / confidence intervals, offline evaluation on the cached measurements
- `drowsiness/session.py`: one drive of the desktop application (enhancement, detection, monitor, profile, picture,
  summary), independent of the window; `drowsiness/enhance.py`: CLAHE low light enhancement
- `gui.py` / `start.bat`: desktop application (Tkinter); `app.py`: OpenCV live window; `measure_detection.py`: batch measurement
- `tools/`: labeling, label comparison, label/detection review, evaluation, controlled tests, head angle check, low light test,
  integration test, test video picker, results page, permission list builder
- `docs/performance_report.md`: generated tables and charts of the evaluation (WP5); `docs/integration_test.md` and
  `docs/bug_list.md`: integration test results and bug list (WP7)
- `tests/`: unit tests (synthetic EAR / MAR / head pose sequences, decision rules, metrics)

## Data and privacy

The datasets are **not included** in this repository and must be obtained from their owners:

- **YawDD** (Yawning Detection Dataset), Abtahi et al., 2014, IEEE DataPort,
  [doi:10.21227/e1qm-hb90](https://doi.org/10.21227/e1qm-hb90). Free for non-commercial / academic use
  with attribution. Participants gave different permissions for sharing their images;
  `tools/yawdd_permission_list.py` extracts them from the dataset's `Table1.pdf` / `Table2.pdf` into
  `yawdd_sharing_permission.csv`. Videos whose permission is not "yes" automatically open in privacy mode
  and no screenshot of them should be shared.
- **UTA-RLDD** (Real-Life Drowsiness Dataset), Ghoddoosian et al., CVPR Workshops 2019. Its sharing
  permissions are unknown here, so its videos are always shown in privacy mode.

The application does not save camera frames. Note that MediaPipe's native library contains an embedded
usage-logging request to `play.googleapis.com/log` (observed to fail with HTTP 500 here); its content was
not inspected.

## Roadmap

Done: WP1 face landmarks, WP2 eyes, WP3 yawns, WP4 head pose + PERCLOS + decision logic + audible alarm, WP5 performance
evaluation, WP6 desktop interface, WP7 software testing (unit tests, integration test on videos and the camera, bug list),
WP8 documentation.

Possible next steps: controlled tests with more people (especially with glasses), real night recordings with an infrared
camera, checking the head angle against a phone inclinometer (`tools/head_angle_check.py`), comparing the rules with a small
learned model, and a port to an embedded board.
