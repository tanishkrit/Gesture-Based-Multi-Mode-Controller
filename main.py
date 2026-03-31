import argparse
import time

import cv2

from src.hand_tracker import HandTracker
from src.modes.drawing_mode import DrawingMode
from src.modes.mouse_mode import MouseMode
from src.modes.volume_mode import VolumeMode


def _try_open_camera(camera_index: int, width: int, height: int):
    api_candidates = [cv2.CAP_DSHOW]
    cap_msmf = getattr(cv2, "CAP_MSMF", None)
    if cap_msmf is not None:
        api_candidates.append(cap_msmf)
    api_candidates.append(None)

    for api in api_candidates:
        cap = cv2.VideoCapture(camera_index, api) if api is not None else cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        ok, _ = cap.read()
        if ok:
            return cap

        cap.release()

    return None


def open_camera(preferred_index: int, width: int, height: int):
    candidates = []
    for idx in [preferred_index, 0, 1, 2]:
        if idx not in candidates:
            candidates.append(idx)

    for idx in candidates:
        cap = _try_open_camera(idx, width, height)
        if cap is not None:
            return cap, idx

    raise RuntimeError(
        "Unable to open any webcam (tried indexes: "
        + ", ".join(str(i) for i in candidates)
        + "). Check camera permissions and whether another app is using the webcam."
    )


def draw_hud(frame, mode: int) -> None:
    mode_labels = {
        0: "Drawing Mode",
        1: "Volume Mode",
        2: "Mouse Mode",
    }

    cv2.rectangle(frame, (10, 10), (340, 85), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        frame,
        f"Mode: {mode_labels[mode]}",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Switch Gesture: 5 fingers open",
        (20, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Gesture-Based Multi-Mode Controller")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=960, help="Capture width (default: 960)")
    parser.add_argument("--height", type=int, default=540, help="Capture height (default: 540)")
    parser.add_argument(
        "--hide-landmarks",
        action="store_true",
        help="Disable hand landmark drawing for higher FPS",
    )
    args = parser.parse_args()

    cap, active_camera_index = open_camera(args.camera, args.width, args.height)
    if active_camera_index != args.camera:
        print(
            f"Requested camera {args.camera} unavailable; switched to camera {active_camera_index}."
        )

    tracker = HandTracker(max_hands=1, detection_conf=0.7, tracking_conf=0.7)
    drawing_mode = DrawingMode()
    volume_mode = VolumeMode()
    mouse_mode = MouseMode()

    mode = 0
    last_mode_switch = 0.0
    mode_switch_cooldown = 1.0

    prev_time = time.time()

    try:
        while True:
            success, frame = cap.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame = tracker.process(frame, draw=not args.hide_landmarks)

            lm_list = tracker.get_landmarks()
            fingers = tracker.fingers_up()

            now = time.time()
            if lm_list and tracker.is_all_fingers_open(fingers):
                if now - last_mode_switch > mode_switch_cooldown:
                    mode = (mode + 1) % 3
                    last_mode_switch = now

            if mode == 0:
                frame = drawing_mode.process(frame, lm_list, fingers)
            elif mode == 1:
                frame = volume_mode.process(frame, lm_list, fingers)
            else:
                frame = mouse_mode.process(frame, lm_list, fingers)

            draw_hud(frame, mode)

            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(
                frame,
                f"FPS: {int(fps)}",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Gesture-Based Multi-Mode Controller", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
