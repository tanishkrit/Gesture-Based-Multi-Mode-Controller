from ctypes import POINTER, cast
import time

import cv2
import numpy as np

try:
    import pyautogui
except Exception:  # pragma: no cover
    pyautogui = None

try:
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
except Exception:  # pragma: no cover
    CLSCTX_ALL = None
    AudioUtilities = None
    IAudioEndpointVolume = None


class VolumeMode:
    def __init__(self) -> None:
        self.min_vol = -65.25
        self.max_vol = 0.0
        self.current_percent = 0.0
        self.smoothed_percent = 0.0
        self.last_applied_percent = -1.0
        self.smooth_alpha = 0.28
        self.distance_min = 25.0
        self.distance_max = 220.0
        self.volume = None
        self.backend = "none"

        self.key_percent = 50.0
        self.last_key_step_time = 0.0
        self.key_step_cooldown = 0.03

        if AudioUtilities and IAudioEndpointVolume and CLSCTX_ALL:
            try:
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self.volume = cast(interface, POINTER(IAudioEndpointVolume))
                vol_range = self.volume.GetVolumeRange()
                self.min_vol = vol_range[0]
                self.max_vol = vol_range[1]
                self.backend = "pycaw"
            except Exception:
                self.volume = None

        if self.volume is None and pyautogui is not None:
            self.backend = "keys"

    def _apply_volume(self, target_percent: float) -> None:
        if self.backend == "pycaw" and self.volume is not None:
            if abs(target_percent - self.last_applied_percent) < 1.0:
                return

            target_db = float(np.interp(target_percent, [0, 100], [self.min_vol, self.max_vol]))
            self.volume.SetMasterVolumeLevel(target_db, None)
            self.last_applied_percent = target_percent
            return

        if self.backend == "keys" and pyautogui is not None:
            now = time.time()
            if now - self.last_key_step_time < self.key_step_cooldown:
                return

            delta = target_percent - self.key_percent
            if abs(delta) < 3:
                return

            steps = int(max(1, min(4, abs(delta) // 4)))
            key = "volumeup" if delta > 0 else "volumedown"
            for _ in range(steps):
                pyautogui.press(key)

            self.key_percent = float(np.clip(self.key_percent + (steps * 4 if delta > 0 else -steps * 4), 0, 100))
            self.last_key_step_time = now

    def process(self, frame, lm_list, fingers):
        volume_bar_top = 140
        volume_bar_bottom = 380
        is_adjusting = False

        if lm_list:
            x1, y1 = lm_list[4][1], lm_list[4][2]
            x2, y2 = lm_list[8][1], lm_list[8][2]

            cv2.circle(frame, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
            cv2.circle(frame, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

            distance = float(np.hypot(x2 - x1, y2 - y1))
            self.current_percent = float(np.interp(distance, [self.distance_min, self.distance_max], [0, 100]))
            self.smoothed_percent = (
                self.smoothed_percent * (1.0 - self.smooth_alpha)
                + self.current_percent * self.smooth_alpha
            )
            self.smoothed_percent = float(np.clip(self.smoothed_percent, 0, 100))

            is_adjusting = (
                len(fingers) == 5
                and fingers[1] == 1
                and fingers[2] == 0
                and fingers[3] == 0
                and fingers[4] == 0
            )

            if is_adjusting:
                self._apply_volume(self.smoothed_percent)

        bar_y = int(np.interp(self.smoothed_percent, [0, 100], [volume_bar_bottom, volume_bar_top]))
        cv2.rectangle(frame, (40, volume_bar_top), (80, volume_bar_bottom), (255, 255, 255), 2)
        cv2.rectangle(frame, (40, bar_y), (80, volume_bar_bottom), (80, 220, 80), cv2.FILLED)
        cv2.putText(
            frame,
            f"{int(self.smoothed_percent)}%",
            (30, 410),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (80, 220, 80),
            2,
        )

        if self.backend == "none":
            cv2.putText(
                frame,
                "System volume unavailable",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 180, 255),
                2,
            )
        elif self.backend == "keys":
            cv2.putText(
                frame,
                "Fallback: keyboard volume keys",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
        else:
            cv2.putText(
                frame,
                "Raise only index finger to adjust",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        cv2.putText(
            frame,
            "Adjusting" if is_adjusting else "Hold index-only gesture",
            (20, 445),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (80, 255, 80) if is_adjusting else (180, 180, 180),
            2,
        )

        return frame
