"""Standalone OpenCV desktop runner for SignBridge Phase 2."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.camera import CameraManager
from src.sign_detector import SignDetector
from src.tts_service import TTSService


def main() -> None:
    camera = CameraManager(camera_index=0)
    detector = SignDetector(models_dir=PROJECT_ROOT / "models")
    tts = TTSService()

    if not camera.start():
        print("ERROR: Could not open webcam.")
        detector.close()
        return

    model_status = detector.model_wrapper.status()
    if model_status["model_loaded"]:
        print(f"Loaded ML model: {model_status['model_name']} ({model_status['feature_dim']} features)")
    else:
        print("No trained model loaded from models/ — running live MediaPipe hand tracking only.")

    print("Controls: 'q' quit | 's' speak sentence | 'c' clear sentence | 'b' backspace")

    try:
        while True:
            frame = camera.read(flip_horizontal=True)
            if frame is None:
                print("ERROR: Failed to grab frame.")
                break

            result = detector.process_frame(frame)
            annotated = detector.draw_landmarks(frame, result["hands"])

            mode_label = f"Hands: {result['hand_mode'].upper()} ({result['hand_count']})"
            status_label = result["gesture"] or result["status"]
            cv2.putText(annotated, f"FPS: {camera.fps:.1f} | {mode_label}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (217, 84, 104), 2)
            cv2.putText(annotated, f"State: {status_label}", (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (58, 34, 37), 2)
            if result["sentence"]:
                cv2.putText(annotated, result["sentence"][-60:], (16, annotated.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (217, 84, 104), 2)

            cv2.imshow("Sania - AI Recognition", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                tts.speak(detector.sentence_builder.get_text())
            elif key == ord("c"):
                detector.reset(clear_sentence=True)
            elif key == ord("b"):
                detector.sentence_builder.backspace()
    finally:
        camera.stop()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
