"""Audible alarm (work package 4).

The alarm beeps repeatedly while it is active. It runs in its own thread so that the video processing is never blocked
(a Windows beep blocks for its duration). On systems without `winsound` the terminal bell is used. With
`sound=False` only the state is tracked, which is what the tests and the offline evaluations use.
"""
import sys
import threading
import time


class Alarm:
    def __init__(self, sound=True, frequency=1000, beep_ms=250, pause_s=0.12):
        self.sound = sound
        self.frequency = frequency
        self.beep_ms = beep_ms
        self.pause_s = pause_s
        self.active = False
        self.activations = 0
        self.started_at = None            # time.monotonic() of the last start
        self._thread = None

    def start(self):
        """Starts the alarm (does nothing if it is already sounding)."""
        if self.active:
            return
        self.active = True
        self.activations += 1
        self.started_at = time.monotonic()
        self._start_sound()

    def stop(self):
        self.active = False

    def set_sound(self, value):
        """Mutes or unmutes; takes effect at once, also while the alarm is active."""
        self.sound = bool(value)
        if self.sound and self.active:
            self._start_sound()

    @property
    def beeping(self):
        return self._thread is not None and self._thread.is_alive()

    def _start_sound(self):
        if self.sound and not self.beeping:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self):
        while self.active and self.sound:       # muting stops the beeping at once, not only at the next alarm
            self._beep()
            time.sleep(self.pause_s)

    def _beep(self):
        try:
            import winsound
            winsound.Beep(self.frequency, self.beep_ms)
        except ImportError:
            sys.stdout.write("\a")
            sys.stdout.flush()
            time.sleep(self.beep_ms / 1000.0)
        except RuntimeError:       # no sound device
            time.sleep(self.beep_ms / 1000.0)
