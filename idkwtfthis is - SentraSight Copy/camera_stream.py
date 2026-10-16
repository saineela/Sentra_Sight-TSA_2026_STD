import cv2
import requests
import base64
import json
import time
import argparse
from io import BytesIO
from PIL import Image
import numpy as np
import torch

FACEREC_URL = "http://localhost:8080"
VISION_URL = "http://localhost:8081"


def send_to_facerec(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    img_b64 = base64.b64encode(buffer).decode()
    try:
        r = requests.post(
            f"{FACEREC_URL}/recognize", json={"image": img_b64}, timeout=5
        )
        return r.json()
    except:
        return None


def send_to_vision(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    img_b64 = base64.b64encode(buffer).decode()
    try:
        r = requests.post(f"{VISION_URL}/analyze", json={"image": img_b64}, timeout=5)
        return r.json()
    except:
        return None


def draw_faces(frame, face_result, color=(0, 255, 0)):
    if face_result and face_result.get("status") == "success":
        result = face_result.get("result", {})
        name = result.get("name", "Unknown")
        confidence = result.get("confidence", 0)
        is_known = result.get("is_known", False)

        h, w = frame.shape[:2]

        if name != "no_face":
            center_x, center_y = w // 2, h // 2
            radius = min(w, h) // 4

            cv2.circle(frame, (center_x, center_y), radius, color, 2)

            label = f"{name} ({confidence:.2f})"
            if is_known:
                cv2.putText(
                    frame,
                    f"[KNOWN] {label}",
                    (center_x - 50, center_y - radius - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    f"[STRANGER] {label}",
                    (center_x - 50, center_y - radius - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

    return frame


def draw_vision_info(frame, vision_result):
    if vision_result and vision_result.get("status") == "success":
        y_offset = 30

        cv2.putText(
            frame,
            f"Persons: {vision_result.get('person_count', 0)}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y_offset += 25

        threat = vision_result.get("threat_level", "none")
        threat_color = (0, 0, 255) if threat == "confirmed" else (0, 255, 0)
        cv2.putText(
            frame,
            f"Threat: {threat}",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            threat_color,
            2,
        )
        y_offset += 25

        if vision_result.get("persons"):
            for p in vision_result["persons"][:3]:
                cv2.putText(
                    frame,
                    f"Person: {p['position']} - {p['distance']}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (200, 200, 200),
                    1,
                )
                y_offset += 20

        if vision_result.get("weapons"):
            for w in vision_result["weapons"]:
                cv2.putText(
                    frame,
                    f"WEAPON: {w['item']} ({w['position']})",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                )
                y_offset += 20

    return frame


def main():
    parser = argparse.ArgumentParser(
        description="Camera Stream to FaceRec & Vision APIs"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--fps", type=int, default=5, help="Frames per second to send (default: 5)"
    )
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")
    parser.add_argument("--display", action="store_true", help="Display local preview")
    args = parser.parse_args()

    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if not cap.isOpened():
        print(f"Error: Cannot open camera {args.camera}")
        return

    print(f"Camera opened: {args.width}x{args.height}")
    print(f"Sending to: {FACEREC_URL} and {VISION_URL}")
    print(f"FPS: {args.fps}")

    frame_interval = 1.0 / args.fps
    last_send_time = time.time()
    frame_count = 0

    face_result_cache = None
    vision_result_cache = None

    print("Starting stream... Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        current_time = time.time()

        if current_time - last_send_time >= frame_interval:
            last_send_time = current_time
            frame_count += 1

            try:
                face_response = send_to_facerec(frame)
                if face_response:
                    face_result_cache = face_response
            except Exception as e:
                pass

            try:
                vision_response = send_to_vision(frame)
                if vision_response:
                    vision_result_cache = vision_response
            except Exception as e:
                pass

            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")
                if face_result_cache:
                    face_result = face_result_cache.get("result", {})
                    print(
                        f"  Face: {face_result.get('name', 'N/A')} ({face_result.get('confidence', 0):.3f})"
                    )
                if vision_result_cache:
                    print(
                        f"  Vision: {vision_result_cache.get('person_count', 0)} persons, threat: {vision_result_cache.get('threat_level', 'N/A')}"
                    )

        display_frame = frame.copy()

        if face_result_cache:
            display_frame = draw_faces(display_frame, face_result_cache)
        if vision_result_cache:
            display_frame = draw_vision_info(display_frame, vision_result_cache)

        cv2.putText(
            display_frame,
            f"Frame: {frame_count}",
            (display_frame.shape[1] - 150, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        cv2.imshow("Camera Stream", display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Stream ended")


if __name__ == "__main__":
    main()
