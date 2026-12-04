"""Driver drowsiness detection: desktop application (Tkinter).

Start it with one command (or double-click start.bat):
    python gui.py
    python gui.py --source path/to/video.avi --start     # open a video and start at once

Choose the camera or a video file, optionally enter a driver profile name and press Start. The first 3 seconds are
calibration (look at the camera with the head straight and the eyes open). The window shows the video (or, in privacy
mode, only the face mesh on black), the state NORMAL / ATTENTION / FATIGUED with its reasons, the counters, PERCLOS and
the live EAR and MAR graphs. Every event is written to a CSV file in the logs folder, and a summary is shown when the
drive ends. The application never saves images.

Options (also while driving): privacy mode (g), sunglasses mode (s), low light enhancement with CLAHE (c), alarm sound
(m); r = recalibrate, p = save the calibration as the driver profile, Esc = stop.
"""
import argparse
import json
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from drowsiness.consent import image_sharing_permission
from drowsiness.decision import ATTENTION, FATIGUED, NORMAL
from drowsiness.paths import YAWDD_DIR
from drowsiness.session import DriveSession

TITLE = "Driver Drowsiness Detection"
VIDEO_W, VIDEO_H = 800, 450
GRAPH_W, GRAPH_H = 390, 110
STATE_COLORS = {NORMAL: "#2e8b3a", ATTENTION: "#e08a00", FATIGUED: "#d22b2b"}
STATE_TEXT = {NORMAL: "NORMAL", ATTENTION: "ATTENTION", FATIGUED: "FATIGUED - ALARM"}
GRAPH_BG = "#1e1e1e"


def fit(frame, max_w, max_h):
    height, width = frame.shape[:2]
    scale = min(max_w / width, max_h / height)
    if abs(scale - 1.0) < 1e-3:
        return frame
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(frame, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=interpolation)


def encode_ppm(frame):
    """BGR frame -> PPM bytes, which Tk can show without extra libraries (about 3 ms for 800 x 450)."""
    ok, buffer = cv2.imencode(".ppm", frame)
    return buffer.tobytes() if ok else None


class Worker(threading.Thread):
    """Reads the source and processes the frames in the background so the window never freezes.

    The latest picture and Snapshot go to `frames` (only the newest is kept); option changes come in through
    `commands` and are applied between two frames; the end of the drive (or an error) goes to `events`."""

    def __init__(self, source, session, pace=True):
        super().__init__(daemon=True)
        self.pace = pace
        self.source = source
        self.session = session
        self.frames = queue.Queue(maxsize=1)
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.stop_event = threading.Event()
        self.fps = 0.0

    def command(self, name, *args):
        self.commands.put((name, args))

    def stop(self):
        self.stop_event.set()

    def _apply_commands(self):
        while True:
            try:
                name, args = self.commands.get_nowait()
            except queue.Empty:
                return
            getattr(self.session, name)(*args)

    def _publish(self, item):
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait(item)

    def run(self):
        from drowsiness.landmarks import FaceLandmarkDetector
        from drowsiness.source import VideoSource
        error = None
        try:
            with VideoSource(self.source) as source, FaceLandmarkDetector() as detector:
                frame_time = 1.0 / source.fps
                for _, timestamp_ms, frame in source.frames():
                    if self.stop_event.is_set():
                        break
                    self._apply_commands()
                    t0 = time.perf_counter()
                    picture, snapshot = self.session.step(frame, timestamp_ms, detector)
                    elapsed = time.perf_counter() - t0
                    self.fps = 0.9 * self.fps + 0.1 / elapsed if self.fps else 1.0 / max(elapsed, 1e-6)
                    self._publish((encode_ppm(fit(picture, VIDEO_W, VIDEO_H)), snapshot, self.fps))
                    if self.pace and not source.is_camera:      # play video files at their real speed
                        rest = frame_time - (time.perf_counter() - t0)
                        if rest > 0:
                            self.stop_event.wait(rest)
                if source.is_camera and not self.stop_event.is_set():
                    error = "The camera stopped sending frames (disconnected or used by another program)."
        except Exception as exc:  # shown to the user; the drive is still closed properly below
            error = f"{type(exc).__name__}: {exc}"
        finally:
            summary = self.session.finish()
            self.events.put(("done", summary, error))


class App:
    def __init__(self, root, source=None, profile="", test_options=None):
        self.root = root
        self.worker = None
        self.photo = None
        # options of the automatic integration test (tools/integration_test.py): no_pacing, log_dir, result_file
        self.test = test_options or {}
        self.shown_frames = 0
        root.title(TITLE)
        root.minsize(1150, 700)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.source_kind = tk.StringVar(value="video" if source else "camera")
        self.camera_index = tk.StringVar(value="0")
        self.video_path = tk.StringVar(value=source or "")
        self.profile_name = tk.StringVar(value=profile)
        self.privacy = tk.BooleanVar(value=False)
        self.sunglasses = tk.BooleanVar(value=False)
        self.clahe = tk.BooleanVar(value=False)
        self.sound = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Choose the camera or a video and press Start.")

        self._build()
        for key, action in (("g", lambda: self._toggle(self.privacy, "set_privacy")),
                            ("s", lambda: self._toggle(self.sunglasses, "set_sunglasses")),
                            ("c", lambda: self._toggle(self.clahe, "set_clahe")),
                            ("m", lambda: self._toggle(self.sound, "set_sound")),
                            ("r", self.recalibrate), ("p", self.save_profile)):
            root.bind(f"<KeyPress-{key}>", self._key(action))
        root.bind("<Escape>", lambda e: self.stop())
        root.report_callback_exception = self._callback_error
        self._poll()

    def _callback_error(self, exc_type, exc, tb):
        """An unexpected error in the window: written to app_log.txt and shown, instead of being lost (pythonw has no console)."""
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(Path(__file__).resolve().parent / "app_log.txt", "a", encoding="utf-8") as f:
                f.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text}\n")
        except OSError:
            pass
        messagebox.showerror(TITLE, f"Unexpected error (details in app_log.txt):\n{exc_type.__name__}: {exc}")

    # ------------------------------------------------------------------ layout
    def _build(self):
        root = self.root
        style = ttk.Style()
        style.configure("Big.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Value.TLabel", font=("Segoe UI", 11, "bold"))

        bar = ttk.Frame(root, padding=(8, 6))
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Radiobutton(bar, text="Camera", variable=self.source_kind, value="camera").pack(side="left")
        ttk.Spinbox(bar, from_=0, to=9, width=3, textvariable=self.camera_index).pack(side="left", padx=(2, 12))
        ttk.Radiobutton(bar, text="Video file", variable=self.source_kind, value="video").pack(side="left")
        ttk.Entry(bar, textvariable=self.video_path, width=42).pack(side="left", padx=2)
        ttk.Button(bar, text="Browse...", command=self.browse).pack(side="left", padx=(2, 12))
        ttk.Label(bar, text="Driver profile:").pack(side="left")
        ttk.Entry(bar, textvariable=self.profile_name, width=12).pack(side="left", padx=(2, 12))
        self.start_button = ttk.Button(bar, text="Start", command=self.start)
        self.start_button.pack(side="left", padx=2)
        self.stop_button = ttk.Button(bar, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=2)

        left = ttk.Frame(root, padding=(8, 0))
        left.grid(row=1, column=0, sticky="nsew")
        holder = tk.Frame(left, width=VIDEO_W, height=VIDEO_H, bg="black")   # fixed size in pixels
        holder.grid(row=0, column=0, columnspan=2)
        holder.pack_propagate(False)
        self.video = tk.Label(holder, bg="black", fg="#bbbbbb", text="No video yet", font=("Segoe UI", 14))
        self.video.pack(fill="both", expand=True)
        self.ear_canvas = tk.Canvas(left, width=GRAPH_W, height=GRAPH_H, bg=GRAPH_BG, highlightthickness=0)
        self.ear_canvas.grid(row=1, column=0, pady=8, sticky="w")
        self.mar_canvas = tk.Canvas(left, width=GRAPH_W, height=GRAPH_H, bg=GRAPH_BG, highlightthickness=0)
        self.mar_canvas.grid(row=1, column=1, pady=8, sticky="e")

        right = ttk.Frame(root, padding=(4, 0, 8, 0))
        right.grid(row=1, column=1, sticky="nsew")
        self.state_label = tk.Label(right, text="-", font=("Segoe UI", 22, "bold"), fg="white", bg="#777777",
                                    width=18, pady=10)
        self.state_label.pack(fill="x")
        self.reason_label = ttk.Label(right, text="", wraplength=300, foreground="#b00000")
        self.reason_label.pack(fill="x", pady=(4, 0))
        self.calibration_label = ttk.Label(right, text="", wraplength=300, foreground="#0050a0")
        self.calibration_label.pack(fill="x", pady=(2, 6))

        grid = ttk.LabelFrame(right, text="Measurements", padding=6)
        grid.pack(fill="x")
        self.values = {}
        rows = [("face", "Face"), ("ear", "EAR / threshold"), ("eyes", "Eyes"), ("mar", "MAR"), ("mouth", "Mouth"),
                ("head", "Head (deg forward)"), ("perclos", "PERCLOS (60 s)"), ("blinks", "Blinks / slow"),
                ("closures", "Long eye closures"), ("yawns", "Yawns (last 5 min)"), ("drops", "Head drops"),
                ("alarms", "Alarms"), ("fps", "Processing speed")]
        for i, (key, text) in enumerate(rows):
            ttk.Label(grid, text=text).grid(row=i, column=0, sticky="w", padx=(0, 10))
            value = ttk.Label(grid, text="-", style="Value.TLabel")
            value.grid(row=i, column=1, sticky="w")
            self.values[key] = value

        options = ttk.LabelFrame(right, text="Options", padding=6)
        options.pack(fill="x", pady=6)
        for text, var, name in (("Privacy mode - face mesh only (g)", self.privacy, "set_privacy"),
                                ("Sunglasses - eye measures off (s)", self.sunglasses, "set_sunglasses"),
                                ("Low light enhancement, CLAHE (c)", self.clahe, "set_clahe"),
                                ("Alarm sound (m)", self.sound, "set_sound")):
            ttk.Checkbutton(options, text=text, variable=var,
                            command=lambda v=var, n=name: self._send(n, v.get())).pack(anchor="w")
        buttons = ttk.Frame(options)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Recalibrate (r)", command=self.recalibrate).pack(side="left")
        ttk.Button(buttons, text="Save profile (p)", command=self.save_profile).pack(side="left", padx=6)
        self.profile_label = ttk.Label(right, text="", wraplength=300)
        self.profile_label.pack(fill="x")

        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w", padding=(6, 2)).grid(
            row=2, column=0, columnspan=2, sticky="ew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self._draw_graph(self.ear_canvas, [], None, 0.45, "EAR (last 10 s)")
        self._draw_graph(self.mar_canvas, [], None, 1.2, "MAR (last 10 s)")

    # ------------------------------------------------------------------ actions
    def _key(self, action):
        def handler(event):
            if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Spinbox)):
                return None       # typing a profile name or a path
            action()
            return "break"
        return handler

    def _toggle(self, var, name):
        var.set(not var.get())
        self._send(name, var.get())

    def _send(self, name, *args):
        if self.worker and self.worker.is_alive():
            self.worker.command(name, *args)

    def recalibrate(self):
        self._send("recalibrate")

    def save_profile(self):
        if not self.profile_name.get().strip():
            self.status.set("Enter a driver profile name before Start to use profiles.")
            return
        self._send("save_profile")

    def browse(self):
        start_dir = YAWDD_DIR if Path(YAWDD_DIR).exists() else Path.home()
        path = filedialog.askopenfilename(title="Select video", initialdir=str(start_dir),
                                          filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.video_path.set(path)
            self.source_kind.set("video")

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if self.source_kind.get() == "camera":
            try:
                source = int(self.camera_index.get())
            except ValueError:
                messagebox.showerror(TITLE, "The camera number must be 0, 1, 2 ...")
                return
            note = f"camera {source}"
        else:
            source = self.video_path.get().strip()
            if not source or not Path(source).is_file():
                messagebox.showerror(TITLE, "Choose an existing video file (Browse...).")
                return
            note = Path(source).name
            permission = image_sharing_permission(source)
            if permission != "yes" and not self.privacy.get():
                self.privacy.set(True)      # no permission to show the person: face mesh only
                note += " - privacy mode on (no image sharing permission)"
            if "sunglasses" in Path(source).name.lower():
                self.sunglasses.set(True)
        try:
            log_path = None
            if self.test.get("log_dir"):
                log_path = Path(self.test["log_dir"]) / f"session_{time.strftime('%Y%m%d_%H%M%S')}_{Path(str(source)).stem}.csv"
            session = DriveSession(sunglasses=self.sunglasses.get(), privacy=self.privacy.get(), clahe=self.clahe.get(),
                                   sound=self.sound.get(), profile_name=self.profile_name.get().strip() or None,
                                   log_path=log_path)
        except OSError as exc:
            messagebox.showerror(TITLE, f"Could not start: {exc}")
            return
        self.worker = Worker(source, session, pace=not self.test.get("no_pacing"))
        self.worker.start()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.set(f"Running: {note}. Event log: {session.log.path if session.log else '-'}")
        self.video.configure(text="Opening...")

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.worker.stop()
            self.status.set("Stopping...")

    def on_close(self):
        if self.worker and self.worker.is_alive():
            self.worker.stop()
            self.worker.join(timeout=3)
        self.root.destroy()

    # ------------------------------------------------------------------ display
    def _poll(self):
        worker = self.worker
        if worker is not None:
            try:
                data, snapshot, fps = worker.frames.get_nowait()
            except queue.Empty:
                pass
            else:
                if data:
                    self.photo = tk.PhotoImage(data=data, format="PPM")
                    self.shown_frames += 1
                    self.video.configure(image=self.photo, text="")
                self._show(snapshot, fps)
            try:
                _, summary, error = worker.events.get_nowait()
            except queue.Empty:
                pass
            else:
                self._finished(summary, error)
        self.root.after(15, self._poll)

    def _finished(self, summary, error):
        self.worker = None
        if self.test.get("result_file"):          # automatic test: write the result and close the window
            result = dict(vars(summary), error=error, shown_frames=self.shown_frames,
                          privacy=self.privacy.get(), sunglasses=self.sunglasses.get())
            Path(self.test["result_file"]).write_text(json.dumps(result, indent=1), encoding="utf-8")
            self.root.destroy()
            return
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if error:
            self.status.set(f"Stopped with an error: {error}")
            messagebox.showerror(TITLE, f"The source could not be read:\n{error}")
        else:
            self.status.set("Drive finished. " + (f"Event log: {summary.log_path}" if summary.log_path else ""))
        if summary.frames:
            self.show_summary(summary)

    def show_summary(self, summary):
        """A small window with the result of the drive and a button that opens the folder of the event log."""
        window = tk.Toplevel(self.root)
        window.title("Drive summary")
        window.transient(self.root)
        window.resizable(False, False)
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Drive summary", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 8))
        for line in summary.lines():
            ttk.Label(frame, text=line, wraplength=560).pack(anchor="w", pady=1)
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=(12, 0))
        if summary.log_path and hasattr(os, "startfile"):      # Windows
            ttk.Button(buttons, text="Open log folder",
                       command=lambda: os.startfile(Path(summary.log_path).parent)).pack(side="left")
        ttk.Button(buttons, text="Close", command=window.destroy).pack(side="right")
        window.bind("<Escape>", lambda e: window.destroy())
        window.focus_set()

    def _show(self, s, fps):
        self.state_label.configure(text=STATE_TEXT[s.state], bg=STATE_COLORS[s.state])
        reasons = ", ".join(s.reasons)
        if s.yawn_now:
            reasons = (reasons + ", " if reasons else "") + "yawn in progress"
        self.reason_label.configure(text=reasons)
        self.calibration_label.configure(text=s.calibration_text)
        v = self.values
        v["face"].configure(text="found" if s.face_found else "NOT FOUND")
        if s.sunglasses:
            v["ear"].configure(text="off (sunglasses)")
            v["eyes"].configure(text="-")
        else:
            ear = "-" if s.ear is None else f"{s.ear:.2f}"
            threshold = "-" if s.ear_threshold is None else f"{s.ear_threshold:.2f}"
            v["ear"].configure(text=f"{ear} / {threshold}")
            v["eyes"].configure(text=f"CLOSED {s.eyes_closed_s:.1f} s" if s.eyes_closed_s else "open")
        v["mar"].configure(text="-" if s.mar is None else f"{s.mar:.2f} (open > {s.mar_threshold:.2f})")
        v["mouth"].configure(text=f"WIDE OPEN {s.mouth_open_s:.1f} s" if s.mouth_open_s else "closed")
        v["head"].configure(text="-" if s.head_deviation is None else f"{s.head_deviation:+.0f}")
        v["perclos"].configure(text=s.perclos_text)
        v["blinks"].configure(text=f"{s.blinks} / {s.slow_blinks}")
        v["closures"].configure(text=str(s.long_closures))
        v["yawns"].configure(text=f"{s.yawns} ({s.recent_yawns})")
        v["drops"].configure(text=str(s.head_drops))
        v["alarms"].configure(text=str(s.alarms))
        v["fps"].configure(text=f"{fps:.0f} frames/s")
        self.profile_label.configure(text="\n".join(s.profile_lines))
        self._draw_graph(self.ear_canvas, [] if s.sunglasses else s.ear_history, s.ear_threshold, 0.45,
                         "EAR (last 10 s)" if not s.sunglasses else "EAR: off (sunglasses)")
        self._draw_graph(self.mar_canvas, s.mar_history, s.mar_threshold, 1.2, "MAR (last 10 s)")

    def _draw_graph(self, canvas, history, threshold, value_max, title, window_s=10.0):
        canvas.delete("all")
        canvas.create_text(6, 4, text=title, anchor="nw", fill="#cccccc", font=("Segoe UI", 9))
        top, bottom = 18, GRAPH_H - 4
        if threshold is not None:
            y = bottom - min(threshold, value_max) / value_max * (bottom - top)
            canvas.create_line(0, y, GRAPH_W, y, fill="#e05050", dash=(4, 3))
        if not history:
            return
        t_last = history[-1][0]
        segment = []
        for t, value in history:
            if value is None:
                if len(segment) >= 4:
                    canvas.create_line(*segment, fill="#50d050", width=2)
                segment = []
                continue
            x = (t - (t_last - window_s)) / window_s * GRAPH_W
            y = bottom - min(max(value, 0.0), value_max) / value_max * (bottom - top)
            segment.extend((x, y))
        if len(segment) >= 4:
            canvas.create_line(*segment, fill="#50d050", width=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", help="video file to open (default: camera)")
    ap.add_argument("--profile", default="", help="driver profile name")
    ap.add_argument("--camera", type=int, help="camera number to select (default 0)")
    ap.add_argument("--start", action="store_true", help="start at once")
    # used by tools/integration_test.py
    ap.add_argument("--no-pacing", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--log-dir", help=argparse.SUPPRESS)
    ap.add_argument("--result-file", help=argparse.SUPPRESS)
    ap.add_argument("--options", default="", help=argparse.SUPPRESS)   # e.g. "privacy,clahe,mute"
    ap.add_argument("--stop-after", type=float, help=argparse.SUPPRESS)  # seconds after the start
    args = ap.parse_args()

    root = tk.Tk()
    test = {"no_pacing": args.no_pacing, "log_dir": args.log_dir, "result_file": args.result_file}
    app = App(root, source=args.source, profile=args.profile, test_options=test)
    if args.camera is not None:
        app.camera_index.set(str(args.camera))
        app.source_kind.set("camera")
    options = {o.strip() for o in args.options.split(",") if o.strip()}
    app.privacy.set("privacy" in options)
    app.sunglasses.set("sunglasses" in options)
    app.clahe.set("clahe" in options)
    app.sound.set("mute" not in options)
    if args.start:
        root.after(200, app.start)
        if args.stop_after:
            root.after(200 + int(args.stop_after * 1000), app.stop)
    root.mainloop()


if __name__ == "__main__":
    main()
