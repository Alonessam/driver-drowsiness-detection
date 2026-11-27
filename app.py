"""Driver drowsiness detection: live demo from a camera or a video file.

Usage:
    python app.py                           # default camera
    python app.py --pick                    # choose a video with a file dialog
    python app.py --source video.avi        # video file
    python app.py --source video.avi --privacy --no-sound

Videos whose image sharing permission is not "yes" (permission "no", or unknown such as UTA-RLDD)
automatically start in privacy mode.

What it does: the first 3 seconds are calibration (look at the camera with your head straight and the eyes open).
After that it counts blinks, yawns and head drops, measures PERCLOS (share of closed-eye time in the last 60 s) and
decides on one of three states: NORMAL, ATTENTION (3 yawns in 5 min or PERCLOS above 15 %) and FATIGUED (eyes closed
longer than 1.5 s, PERCLOS above 20 % or a head drop), which also sounds an alarm. Every event is written with its time
to a CSV file in the logs folder (numbers and text only; the application never saves images).
Sunglasses hide the eyes, so the eye based measures are switched off for them (automatically for YawDD file names
containing "SunGlasses", or with the s key / --sunglasses); yawns and head drops still count.

Driver profile (--profile NAME): the eye threshold is a fraction of your normal EAR. Measured in the first seconds it is only right if
you are rested at that moment, so the normal EAR can be kept between drives. With --profile NAME the first drive is calibrated as
usual and the result is saved in the profiles folder (one number and a date); later drives start with it immediately, so you are
judged against your rested baseline even if you are already tired. The r key throws it away for this drive and calibrates again,
the p key saves the current calibration as the profile.

Keys: g = toggle privacy mode, r = recalibrate and reset counters, s = toggle sunglasses mode,
      m = mute / unmute the alarm, p = save the calibration as the driver profile, q or ESC = quit
"""
import argparse
import time
from collections import deque
from pathlib import Path

import cv2

from drowsiness.alarm import Alarm
from drowsiness.consent import image_sharing_permission
from drowsiness.decision import ATTENTION, FATIGUED
from drowsiness.drawing import (draw, draw_ear_graph, draw_mar_graph, fit_to_screen, put_info,
                                put_warning)
from drowsiness.landmarks import FaceLandmarkDetector
from drowsiness.monitor import DrowsinessMonitor
from drowsiness.paths import YAWDD_DIR
from drowsiness.profile import DriverProfile
from drowsiness.session_log import SessionLog
from drowsiness.source import VideoSource

WINDOW = "Driver Drowsiness Detection"
AMBER = (0, 150, 230)      # BGR


class ProfileHandler:
    """Loads, saves and describes the driver profile for the application (no profile without --profile NAME)."""

    def __init__(self, name, monitor):
        self.profile = DriverProfile(name) if name else None
        self.pending_save = False
        self.status = ""
        if self.profile and not monitor.sunglasses:
            value = self.profile.load()
            if value is not None:
                monitor.eyes.preset_normal_ear(value)
                self.status = f"loaded, normal EAR {value:.2f}"
            else:
                self.pending_save = True
                self.status = "new, saved after the calibration"

    def update(self, monitor):
        """Called every frame: saves a new profile as soon as its first calibration is finished."""
        if self.pending_save and not monitor.sunglasses and monitor.eyes.is_calibrated:
            self.save(monitor, "saved")

    def save(self, monitor, word="saved"):
        if not self.profile:
            return
        if monitor.sunglasses or not monitor.eyes.is_calibrated:
            self.status = "not saved (calibrate first)"
            return
        self.profile.save(monitor.eyes.normal_ear)
        self.pending_save = False
        self.status = f"{word}, normal EAR {monitor.eyes.normal_ear:.2f}"

    def reset(self):
        """The r key: calibrates again and does not use the stored value for this drive."""
        if self.profile:
            self.pending_save = False
            self.status = "recalibrated (p saves it)"

    def line(self):
        return f"Profile {self.profile.name}: {self.status}" if self.profile else None


def parse_source(value):
    return int(value) if value.isdigit() else value


def pick_video():
    """Opens a file dialog; returns the chosen path (None if cancelled)."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # keep the dialog from hiding behind other windows
    root.update()
    print("Opening file dialog... If you cannot see it, check the taskbar.", flush=True)
    path = filedialog.askopenfilename(
        parent=root,
        title="Select video",
        initialdir=str(YAWDD_DIR if YAWDD_DIR.exists() else Path.home()),
        filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv"), ("All files", "*.*")],
    )
    root.destroy()
    return path or None


def info_lines(monitor, result, landmarks, privacy, fps, permission, timestamp_ms, profile_line=None):
    """The text lines shown in the top-left corner."""
    eyes, yawns, head = monitor.eyes, monitor.yawns, monitor.head
    lines = [f"Face: {'found' if landmarks is not None else 'NONE'} | privacy {'ON' if privacy else 'off'} (g) | {fps:.0f} fps"]
    if monitor.sunglasses:
        lines.append("Eyes: OFF (sunglasses mode, s)")
    elif not eyes.is_calibrated:
        lines.append(f"CALIBRATION: look at the camera, eyes open ({eyes.remaining_s:.0f} s)")
    else:
        state = "CLOSED" if eyes.is_closed else "open"
        extra = f" {eyes.closed_duration_s(timestamp_ms):.1f} s" if eyes.is_closed else ""
        ear = "-" if result.ear is None else f"{result.ear:.2f}"
        lines.append(f"EAR: {ear} (threshold {eyes.threshold:.2f}) | eyes {state}{extra}")
        lines.append(f"Blinks: {eyes.blink_count}  Slow: {eyes.long_blink_count}  Long closures: {eyes.long_closure_count}")
    mar = "-" if result.mar is None else f"{result.mar:.2f}"
    mouth = f"WIDE OPEN {yawns.open_duration_s(timestamp_ms):.1f} s" if yawns.is_open else "closed"
    lines.append(f"MAR: {mar} (open {yawns.mar_threshold:.2f}, yawn {yawns.peak_threshold:.2f}) | mouth {mouth}")
    lines.append(f"Yawns: {yawns.yawn_count} (last 5 min: {yawns.recent_yawns(timestamp_ms)})")
    if head.is_calibrated:
        deviation = "-" if head.deviation is None else f"{head.deviation:+.0f}"
        lines.append(f"Head: {deviation} deg forward (drop > {head.drop_deg:.0f}) | drops: {head.drop_count}")
    else:
        lines.append("Head: calibrating")
    if not monitor.sunglasses:
        perclos = monitor.perclos.perclos
        lines.append("PERCLOS (60 s): " + (f"{perclos * 100:.1f} %" if perclos is not None
                                           else f"collecting ({monitor.perclos.observed_s:.0f}/{monitor.perclos.min_window_s:.0f} s)"))
    reasons = ", ".join(result.decision.reasons)
    lines.append(f"STATE: {result.state}" + (f" ({reasons})" if reasons else ""))
    if profile_line:
        lines.append(profile_line)
    if permission is not None:
        lines.append(f"Image sharing permission: {permission}")
    lines.append("g: privacy | r: recalibrate | s: sunglasses | m: mute | p: save profile | q/ESC/X: quit")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video path (default: 0)")
    ap.add_argument("--pick", action="store_true", help="choose a video with a file dialog")
    ap.add_argument("--privacy", action="store_true", help="start with privacy mode on")
    ap.add_argument("--sunglasses", action="store_true", help="start with eye tracking off (sunglasses)")
    ap.add_argument("--no-sound", action="store_true", help="no audible alarm (the alarm state is still shown)")
    ap.add_argument("--no-log", action="store_true", help="do not write the session CSV file")
    ap.add_argument("--profile", metavar="NAME", help="driver profile: use / create the saved normal EAR of this driver")
    args = ap.parse_args()

    if args.pick:
        source_path = pick_video()
        if not source_path:
            return
    else:
        source_path = parse_source(args.source)

    # For videos, privacy mode starts on unless the image sharing permission is "yes"
    permission = image_sharing_permission(source_path) if isinstance(source_path, str) else None
    privacy = args.privacy or (permission is not None and permission != "yes")
    sunglasses = args.sunglasses or (isinstance(source_path, str) and "sunglasses" in Path(source_path).name.lower())
    log = None if args.no_log else SessionLog()
    alarm = Alarm(sound=not args.no_sound)
    monitor = DrowsinessMonitor(sunglasses=sunglasses, alarm=alarm, log=log)
    profile = ProfileHandler(args.profile, monitor)
    fps = 0.0
    first_frame = True
    ear_history = deque(maxlen=3000)  # (time_s, ear) pairs for the graph
    mar_history = deque(maxlen=3000)  # (time_s, mar) pairs for the graph
    try:
        with VideoSource(source_path) as source, FaceLandmarkDetector() as detector:
            for _, timestamp_ms, frame in source.frames():
                t0 = time.perf_counter()
                landmarks = detector.detect(frame, timestamp_ms)
                height, width = frame.shape[:2]
                result = monitor.process(timestamp_ms, landmarks, width, height)
                profile.update(monitor)
                ear_history.append((timestamp_ms / 1000.0, None if monitor.sunglasses else result.ear))
                mar_history.append((timestamp_ms / 1000.0, result.mar))
                output = fit_to_screen(draw(frame, landmarks, privacy))
                elapsed = time.perf_counter() - t0
                fps = 0.9 * fps + 0.1 / elapsed if fps else 1.0 / elapsed
                put_info(output, info_lines(monitor, result, landmarks, privacy, fps, permission, timestamp_ms, profile.line()))
                if not monitor.sunglasses:
                    draw_ear_graph(output, ear_history, monitor.eyes.threshold)
                draw_mar_graph(output, mar_history, monitor.yawns.mar_threshold)
                row = 0
                if result.state == FATIGUED:
                    put_warning(output, "FATIGUED: " + ", ".join(result.decision.reasons), row)
                    row += 1
                elif result.state == ATTENTION:
                    put_warning(output, "ATTENTION: " + ", ".join(result.decision.reasons), row, AMBER, 0.7)
                    row += 1
                if monitor.yawns.is_open and monitor.yawns.open_duration_s(timestamp_ms) >= monitor.yawns.min_duration_s:
                    put_warning(output, "YAWN DETECTED!", row, AMBER, 0.7)
                cv2.imshow(WINDOW, output)
                if first_frame:  # bring the window to the front (the q key goes to the focused window)
                    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
                    first_frame = False
                # Play video files at real speed
                wait = 1 if source.is_camera else max(1, int(1000 / source.fps - elapsed * 1000))
                key = cv2.waitKey(wait) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # closed with the X button
                    break
                if key == ord("g"):
                    privacy = not privacy
                if key == ord("m"):
                    alarm.sound = not alarm.sound
                if key == ord("s"):
                    monitor.set_sunglasses(not monitor.sunglasses)
                    ear_history.clear()
                if key == ord("p"):
                    profile.save(monitor, "saved")
                if key == ord("r"):
                    monitor.reset()
                    profile.reset()
                    ear_history.clear()
                    mar_history.clear()
    finally:
        monitor.finish()
        if log:
            log.close()
            print(f"Session log: {log.path} ({log.rows} rows)")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
