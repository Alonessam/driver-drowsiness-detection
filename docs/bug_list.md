# Bug list (WP7)

All bugs found during development and testing, with their fix. Severity follows the project plan: **critical** = affects
the alarm or the decision, **major** = wrong measurement, wrong result or a crash in normal use, **minor** = usability,
tools or documentation. Every critical bug is fixed; the unit tests named in the last column guard against its return.

| # | Found | Where | Severity | Bug | Fix | Status |
|---|---|---|---|---|---|---|
| 1 | 2026-11-05, WP2 | eye tracker | major | A short face loss during an eye closure (e.g. the head moving) ended the closure, so long closures were split and missed. | A face lost for less than 0.3 s no longer ends a closure; a longer loss discards it (`tests/test_eye.py`). | fixed |
| 2 | 2026-11-06, WP2 | controlled closure test | major | The first controlled test failed: with a 2.5 s command the reaction time left only about 1.5 s of real closure, at the limit. | Command lengthened to 3.5 s; the trial flow moved to `drowsiness/controlled.py` with simulated-person tests (`tests/test_controlled.py`). | fixed |
| 3 | 2026-11-06, WP3 | menus | minor | The prompts of the single-video picker were not visible, because the menus redirect the error output to the log file. | Prompts are written to the screen. | fixed |
| 4 | 2026-11-06, WP3 | yawn tracker | critical | The tolerance time while the mouth was closing was counted into the open time, so a slightly too short opening could count as a yawn. | The open time ends at the last frame in which the mouth was open (`tests/test_mouth.py`). | fixed |
| 5 | 2026-11-25, WP1 | drawing | minor | On bright images the text was unreadable: the black outline did not line up with the text (OpenCV 5 changes the glyph width with the thickness). | Text drawn on a darkened box sized with the same font settings. | fixed |
| 6 | 2026-11-25, WP3 | labeling tool | minor | Stepping one frame back failed at a frame the video file could not deliver. | The current frame stays on screen when the previous one cannot be read. | fixed |
| 7 | 2026-11-25, WP5 | yawn tracker | critical | A yawn could be completed inside a short dip below the open threshold (the duration was reached during the tolerated gap). | A yawn is only reported on an open frame (`tests/test_mouth.py`). | fixed |
| 8 | 2026-11-26, WP4 | head tracker | critical | Live head drop test: 0 of 10 nods caught. During a real nod the face detector loses the face after only 10-20 degrees, so the "more than 20 degrees for 1 s" rule never saw the drop. | A face that disappears right after a quick forward movement counts as the head being down (`tests/test_head.py`); repeated live test 10 of 10. | fixed |
| 9 | 2026-11-26, WP5 | eye tracker | major | With 10 more labeled videos the blink recall fell to 76 %: the minimum blink time of 0.10 s was too long for 30 fps video. | Minimum 0.066 s with at least 2 closed frames, chosen with leave-one-video-out (recall 86.5 %). | fixed |
| 10 | 2026-11-27, WP5 | README | minor | Three command lines had lost their backslashes (they had turned into control characters). | Lines repaired; all tracked text files checked for control characters. | fixed |
| 11 | 2026-12-04, WP7 | alarm | major | Muting (the `m` key / checkbox) during an active alarm did not stop the beeping until the alarm ended; unmuting during an alarm did not start it again. | The beeping loop checks the sound setting; `Alarm.set_sound` takes effect at once (`tests/test_monitor.py`). | fixed |
| 12 | 2026-12-04, WP7 | decision | minor | The reason text rounded PERCLOS to whole percents, so it could read "PERCLOS 15% > 15%". | One decimal ("PERCLOS 15.3% > 15%") (`tests/test_session.py`). | fixed |
| 13 | 2026-12-04, WP7 | desktop application | minor | A camera that stopped sending frames (unplugged, taken by another program) ended the drive like a normal end. | Reported as an error with its likely cause. | fixed |
| 14 | 2026-12-04, WP7 | driver profile, session log | major | Found by the integration test: a profile folder or log path given as text instead of a path object crashed the drive session. | Both accept text and path objects (`tests/test_session.py`). | fixed |
| 15 | 2026-12-04, WP7 | README | minor | The description of the yawn rule still gave the old values (open 0.4, 1.3 s) instead of 0.35 and 1.2 s. | Corrected. | fixed |
| 16 | 2026-12-04, WP8 | README setup | major | Found by following the setup guide in a fresh clone: the `models` folder is not in the repository, so the model download command failed. | The guide creates the folder first (`curl.exe` is named explicitly, because `curl` is an alias in Windows PowerShell 5) and tells how to check the installation. | fixed |

## Known limitations (not bugs)

These are limits of the method or of the data, measured and documented in `docs/performance_report.md` and the README:

- Blink detection is weaker for drivers with glasses (76.5 % against 96.2 % without), because of lens reflections and the
  small eye image behind the lens; in very low light it drops further (see "Low light and CLAHE" in the README).
- Talking drivers get more false alarms (0.68 per minute against 0.12 in normal driving), mostly eye closures while the mouth
  is open; the rule that would silence them also silences real drowsiness alarms and was not adopted.
- The thresholds are personal and measured in the first 3 s. A driver who is already tired, yawns or squints during the
  calibration gets a lower threshold; the driver profile (a calibration made while rested) is the remedy.
- The head angle from the generic 3D face model is about 0.6 of MediaPipe's own estimate; the comparison with a phone
  inclinometer (`tools/head_angle_check.py`) is ready but not done yet.
- When the head is turned far to the side (profile view) or the mouth is opened extremely wide the face can be lost for
  up to 2 s; short losses are bridged by the trackers.
