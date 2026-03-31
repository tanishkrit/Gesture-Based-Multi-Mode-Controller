import urllib.request
from pathlib import Path
import time
from typing import List, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerOptions
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarksConnections


Landmark = Tuple[int, int, int]


class HandTracker:
    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )

    def __init__(
        self,
        max_hands: int = 1,
        detection_conf: float = 0.7,
        tracking_conf: float = 0.7,
    ) -> None:
        root = Path(__file__).resolve().parent.parent
        self.model_path = root / "models" / "hand_landmarker.task"
        self._ensure_model()

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
        )
        self.landmarker = HandLandmarker.create_from_options(options)

        self.results = None
        self.lm_list: List[Landmark] = []
        self.hand_label = "Right"
        self.timestamp_ms = 0

    def _ensure_model(self) -> None:
        if self.model_path.exists():
            return

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(self.MODEL_URL, self.model_path)
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                "Could not download hand_landmarker.task model. "
                "Check internet access and try again."
            ) from exc

    def process(self, frame, draw: bool = True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        now_ms = int(time.monotonic() * 1000)
        self.timestamp_ms = max(self.timestamp_ms + 1, now_ms)
        self.results = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
        self.lm_list = []

        if self.results and self.results.hand_landmarks:
            hand_landmarks = self.results.hand_landmarks[0]
            if self.results.handedness and self.results.handedness[0]:
                self.hand_label = self.results.handedness[0][0].category_name

            height, width, _ = frame.shape
            for idx, lm in enumerate(hand_landmarks):
                cx, cy = int(lm.x * width), int(lm.y * height)
                self.lm_list.append((idx, cx, cy))

            if draw:
                for connection in HandLandmarksConnections.HAND_CONNECTIONS:
                    if connection.start < len(self.lm_list) and connection.end < len(self.lm_list):
                        start = (self.lm_list[connection.start][1], self.lm_list[connection.start][2])
                        end = (self.lm_list[connection.end][1], self.lm_list[connection.end][2])
                        cv2.line(frame, start, end, (80, 200, 255), 2)
                for _, x, y in self.lm_list:
                    cv2.circle(frame, (x, y), 3, (255, 255, 255), cv2.FILLED)

        return frame

    def get_landmarks(self) -> List[Landmark]:
        return self.lm_list

    def fingers_up(self) -> List[int]:
        if len(self.lm_list) < 21:
            return [0, 0, 0, 0, 0]

        fingers = [0, 0, 0, 0, 0]

        thumb_tip_x = self.lm_list[4][1]
        thumb_ip_x = self.lm_list[3][1]
        if self.hand_label == "Right":
            fingers[0] = 1 if thumb_tip_x > thumb_ip_x else 0
        else:
            fingers[0] = 1 if thumb_tip_x < thumb_ip_x else 0

        tip_ids = [8, 12, 16, 20]
        pip_ids = [6, 10, 14, 18]
        for finger_idx, (tip_id, pip_id) in enumerate(zip(tip_ids, pip_ids), start=1):
            fingers[finger_idx] = 1 if self.lm_list[tip_id][2] < self.lm_list[pip_id][2] else 0

        return fingers

    @staticmethod
    def is_all_fingers_open(fingers: List[int]) -> bool:
        return fingers == [1, 1, 1, 1, 1]

    def get_distance(self, idx_1: int, idx_2: int):
        if len(self.lm_list) <= max(idx_1, idx_2):
            return 0.0, (0, 0), (0, 0), (0, 0)

        x1, y1 = self.lm_list[idx_1][1], self.lm_list[idx_1][2]
        x2, y2 = self.lm_list[idx_2][1], self.lm_list[idx_2][2]
        center = ((x1 + x2) // 2, (y1 + y2) // 2)

        distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        return distance, (x1, y1), (x2, y2), center

    def close(self) -> None:
        self.landmarker.close()
