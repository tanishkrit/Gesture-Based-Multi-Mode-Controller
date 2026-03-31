import time

import cv2
import numpy as np
import pyautogui


class MouseMode:
    def __init__(self, frame_margin: int = 90, smoothening: float = 6.0) -> None:
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0
        if hasattr(pyautogui, "MINIMUM_DURATION"):
            pyautogui.MINIMUM_DURATION = 0
        if hasattr(pyautogui, "MINIMUM_SLEEP"):
            pyautogui.MINIMUM_SLEEP = 0

        self.screen_w, self.screen_h = pyautogui.size()
        self.frame_margin = frame_margin
        self.smoothening = smoothening

        self.prev_x = 0.0
        self.prev_y = 0.0
        self.curr_x = 0.0
        self.curr_y = 0.0

        self.last_click_time = 0.0
        self.click_cooldown = 0.35

        self.last_scroll_y = None
        self.scroll_scale = 1.8

    def process(self, frame, lm_list, fingers):
        frame_h, frame_w, _ = frame.shape

        cv2.rectangle(
            frame,
            (self.frame_margin, self.frame_margin),
            (frame_w - self.frame_margin, frame_h - self.frame_margin),
            (255, 255, 0),
            2,
        )

        if not lm_list:
            self.last_scroll_y = None
            return frame

        index_x, index_y = lm_list[8][1], lm_list[8][2]
        middle_y = lm_list[12][2]
        thumb_x, thumb_y = lm_list[4][1], lm_list[4][2]

        if fingers == [0, 1, 0, 0, 0]:
            mapped_x = np.interp(
                index_x,
                [self.frame_margin, frame_w - self.frame_margin],
                [0, self.screen_w],
            )
            mapped_y = np.interp(
                index_y,
                [self.frame_margin, frame_h - self.frame_margin],
                [0, self.screen_h],
            )

            mapped_x = float(np.clip(mapped_x, 0, self.screen_w - 1))
            mapped_y = float(np.clip(mapped_y, 0, self.screen_h - 1))

            self.curr_x = self.prev_x + (mapped_x - self.prev_x) / self.smoothening
            self.curr_y = self.prev_y + (mapped_y - self.prev_y) / self.smoothening
            if abs(self.curr_x - self.prev_x) > 0.5 or abs(self.curr_y - self.prev_y) > 0.5:
                pyautogui.moveTo(self.curr_x, self.curr_y)
            self.prev_x, self.prev_y = self.curr_x, self.curr_y

            cv2.circle(frame, (index_x, index_y), 10, (80, 255, 80), cv2.FILLED)
            cv2.putText(
                frame,
                "Cursor Move",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (80, 255, 80),
                2,
            )

        pinch_distance = float(np.hypot(index_x - thumb_x, index_y - thumb_y))
        if fingers[1] and pinch_distance < 32:
            now = time.time()
            if now - self.last_click_time > self.click_cooldown:
                pyautogui.click()
                self.last_click_time = now
                cv2.putText(
                    frame,
                    "Click",
                    (20, 155),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )

        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            if self.last_scroll_y is None:
                self.last_scroll_y = middle_y

            scroll_delta = self.last_scroll_y - middle_y
            if abs(scroll_delta) > 2:
                pyautogui.scroll(int(scroll_delta * self.scroll_scale))
            self.last_scroll_y = middle_y

            cv2.putText(
                frame,
                "Scroll",
                (20, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2,
            )
        else:
            self.last_scroll_y = None

        return frame
