import time
from typing import List

import cv2
import numpy as np


class DrawingMode:
    def __init__(self) -> None:
        self.canvas = None
        self.prev_x, self.prev_y = 0, 0
        self.brush_color = (255, 0, 255)
        self.brush_thickness = 8
        self.eraser_thickness = 40
        self.last_clear_time = 0.0
        self.clear_cooldown = 1.0

    def _ensure_canvas(self, frame) -> None:
        if self.canvas is None or self.canvas.shape != frame.shape:
            self.canvas = np.zeros_like(frame)

    def process(self, frame, lm_list, fingers: List[int]):
        self._ensure_canvas(frame)

        if not lm_list:
            self.prev_x, self.prev_y = 0, 0
            return self._blend_canvas(frame)

        index_x, index_y = lm_list[8][1], lm_list[8][2]

        if fingers == [0, 1, 0, 0, 0]:
            cv2.circle(frame, (index_x, index_y), 8, self.brush_color, cv2.FILLED)

            if self.prev_x == 0 and self.prev_y == 0:
                self.prev_x, self.prev_y = index_x, index_y

            cv2.line(
                self.canvas,
                (self.prev_x, self.prev_y),
                (index_x, index_y),
                self.brush_color,
                self.brush_thickness,
            )
            self.prev_x, self.prev_y = index_x, index_y
            cv2.putText(
                frame,
                "Drawing",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 255, 80),
                2,
            )

        elif fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            cv2.circle(frame, (index_x, index_y), self.eraser_thickness // 2, (0, 0, 255), 2)
            cv2.circle(self.canvas, (index_x, index_y), self.eraser_thickness, (0, 0, 0), cv2.FILLED)
            self.prev_x, self.prev_y = 0, 0
            cv2.putText(
                frame,
                "Eraser",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (80, 80, 255),
                2,
            )

        elif fingers == [0, 1, 1, 1, 1]:
            now = time.time()
            if now - self.last_clear_time > self.clear_cooldown:
                self.canvas[:] = 0
                self.last_clear_time = now
            self.prev_x, self.prev_y = 0, 0
            cv2.putText(
                frame,
                "Canvas Cleared",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

        else:
            self.prev_x, self.prev_y = 0, 0

        return self._blend_canvas(frame)

    def _blend_canvas(self, frame):
        return cv2.addWeighted(frame, 1.0, self.canvas, 1.0, 0)
