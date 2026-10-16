from flask import Flask, render_template, Response, request, jsonify, session
import cv2
import numpy as np
import threading
import time
from datetime import datetime
from collections import Counter
import os
from vision_helper import VisionHelper, HandDetector, ThreatMonitor

app = Flask(__name__)
app.secret_key = os.urandom(24)

camera = None
camera_lock = threading.Lock()
vision_helper = VisionHelper()
hand_detector = HandDetector()
threat_monitor = ThreatMonitor()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

app_state = {
    "setup_complete": False,
    "user_name": "",
    "user_email": "",
    "user_phone": "",
    "face_count": 0,
    "face_count_history": [],
    "stable_face_count": 0,
    "last_recognition": None,
    "current_alert": "",
    "hand_raised": False,
    "strangers": {},
    "last_analysis_time": 0,
    "analysis_interval": 2.0,
    "last_recognition_time": 0,
    "recognition_interval": 3.0,
    "is_processing": False,
    "is_analyzing": False,
    "hand_detection_running": False,
    "latest_frame": None,
    "frame_lock": threading.Lock(),
    "is_recording": False,
    "current_recording": None,
    "recording_start_time": None,
    "recordings": [],
    "emergency_history": [],
    "emergency_recording": False,
    "emergency_video_writer": None,
    "emergency_video_path": None,
    "emergency_start_time": None,
}


def get_camera():
    global camera
    if camera is None or not camera.isOpened():
        with camera_lock:
            if camera is None or not camera.isOpened():
                camera = cv2.VideoCapture(0)
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
    return camera


def detect_faces_simple(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    return len(faces)


def get_stable_face_count(current_count):
    app_state["face_count_history"].append(current_count)

    if len(app_state["face_count_history"]) > 10:
        app_state["face_count_history"].pop(0)

    if len(app_state["face_count_history"]) < 5:
        return app_state["stable_face_count"]

    count_freq = Counter(app_state["face_count_history"])
    most_common = count_freq.most_common(1)[0][0]

    if app_state["stable_face_count"] != most_common:
        consistency_count = sum(
            1 for c in app_state["face_count_history"][-5:] if c == most_common
        )
        if consistency_count >= 3:
            app_state["stable_face_count"] = most_common
            return most_common

    return app_state["stable_face_count"]


def continuous_hand_detection():
    print("Starting continuous hand detection thread")

    while True:
        try:
            if app_state["latest_frame"] is None:
                time.sleep(0.02)
                continue

            with app_state["frame_lock"]:
                frame_copy = app_state["latest_frame"].copy()

            palm_detected = hand_detector.detect_raised_hand(frame_copy)
            app_state["hand_raised"] = palm_detected

            # 🔥 ONLY cancel if emergency is active
            if palm_detected and threat_monitor.emergency_active:
                print("Open palm detected — cancelling emergency")

                threat_monitor.cancel_emergency()
                app_state["current_alert"] = ""

                recording_result = stop_emergency_recording()

                if recording_result:
                    video_path, duration = recording_result

                    if len(app_state["emergency_history"]) > 0:
                        app_state["emergency_history"][0]["video_path"] = video_path
                        app_state["emergency_history"][0]["duration"] = int(duration)
                        app_state["emergency_history"][0]["status"] = "cancelled"

                        threading.Thread(
                            target=generate_video_summary,
                            args=(video_path, 0),
                            daemon=True,
                        ).start()

            time.sleep(0.03)  # smooth 30fps

        except Exception as e:
            print(f"Hand detection error: {e}")
            time.sleep(0.1)


def continuous_weapon_detection():
    print("Starting continuous weapon detection thread")

    while True:
        try:
            if (
                app_state["setup_complete"]
                and app_state["latest_frame"] is not None
                and not app_state["is_analyzing"]
            ):
                current_time = time.time()

                if (
                    current_time - app_state["last_analysis_time"]
                    >= app_state["analysis_interval"]
                ):
                    app_state["last_analysis_time"] = current_time
                    app_state["is_analyzing"] = True

                    with app_state["frame_lock"]:
                        frame_copy = app_state["latest_frame"].copy()

                    threading.Thread(
                        target=analyze_scene_for_threats,
                        args=(frame_copy,),
                        daemon=True,
                    ).start()

            time.sleep(0.2)

        except Exception as e:
            print(f"Weapon detection error: {e}")
            time.sleep(0.5)


def continuous_face_recognition():
    print("Starting continuous face recognition thread")

    while True:
        try:
            if (
                app_state["setup_complete"]
                and app_state["stable_face_count"] > 0
                and app_state["latest_frame"] is not None
                and not app_state["is_processing"]
            ):
                current_time = time.time()

                if (
                    current_time - app_state["last_recognition_time"]
                    >= app_state["recognition_interval"]
                ):
                    app_state["last_recognition_time"] = current_time
                    app_state["is_processing"] = True

                    with app_state["frame_lock"]:
                        frame_copy = app_state["latest_frame"].copy()

                    threading.Thread(
                        target=run_face_recognition, args=(frame_copy,), daemon=True
                    ).start()

            time.sleep(0.2)

        except Exception as e:
            print(f"Face recognition error: {e}")
            time.sleep(0.5)


def run_face_recognition(frame):
    try:
        recognition = vision_helper.recognize_face(frame)

        if recognition["success"]:
            app_state["last_recognition"] = recognition
    finally:
        app_state["is_processing"] = False


def analyze_scene_for_threats(frame):
    try:
        analysis = vision_helper.analyze_scene(frame)

        if not analysis["success"]:
            return

        if analysis["has_weapons"] and len(analysis["weapons"]) > 0:
            weapon = analysis["weapons"][0]
            position = weapon.get("position", "unknown")

            should_alert, message = threat_monitor.should_alert_weapon(weapon, position)

            if should_alert:
                app_state["current_alert"] = message
                threat_monitor.start_emergency()
                start_emergency_recording()

                person_name = "unknown"
                if app_state["last_recognition"]:
                    person_name = app_state["last_recognition"].get("name", "unknown")

                emergency_entry = {
                    "time": datetime.now().strftime("%I:%M %p"),
                    "type": "weapon",
                    "description": f"Weapon detected: {weapon.get('item', 'unknown')} on {position} side",
                    "person": person_name,
                    "video_path": None,
                }
                app_state["emergency_history"].insert(0, emergency_entry)

                if len(app_state["emergency_history"]) > 10:
                    app_state["emergency_history"].pop()

        elif analysis["person_count"] > 0:
            for person in analysis["persons"]:
                position = person.get("position", "center")
                distance = person.get("distance", "far")

                is_stranger = False
                if app_state["last_recognition"]:
                    is_stranger = not app_state["last_recognition"].get(
                        "is_known", False
                    )
                else:
                    is_stranger = True

                if is_stranger:
                    stranger_key = f"{position}_{int(time.time() / 8)}"

                    if stranger_key not in app_state["strangers"]:
                        app_state["strangers"][stranger_key] = True

                        should_alert, message = threat_monitor.should_alert_stranger(
                            position
                        )
                        if should_alert:
                            app_state["current_alert"] = message

                            emergency_entry = {
                                "time": datetime.now().strftime("%I:%M %p"),
                                "type": "stranger",
                                "description": f"Stranger on {position} side, {distance} distance",
                                "person": "stranger",
                                "video_path": None,
                            }
                            app_state["emergency_history"].insert(0, emergency_entry)

                            if len(app_state["emergency_history"]) > 10:
                                app_state["emergency_history"].pop()

                        break

            if len(app_state["strangers"]) > 30:
                app_state["strangers"].clear()

    finally:
        app_state["is_analyzing"] = False


def generate_video_summary(video_path, history_index):
    try:
        import google.generativeai as genai

        if not app_state["gemini_api_key"]:
            app_state["emergency_history"][history_index]["summary"] = (
                "No API key configured"
            )
            return

        genai.configure(api_key=app_state["gemini_api_key"])
        model = genai.GenerativeModel("gemini-1.5-flash")

        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_rate = max(1, total_frames // 10)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % sample_rate == 0:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(rgb_frame)

            frame_count += 1

            if len(frames) >= 10:
                break

        cap.release()

        if not frames:
            app_state["emergency_history"][history_index]["summary"] = (
                "No frames extracted"
            )
            return

        from PIL import Image
        import io
        import base64

        pil_frames = [Image.fromarray(frame) for frame in frames]

        prompt = """You are a 911 emergency dispatcher reviewing security camera footage. 
        Analyze these frames and create a brief emergency incident report in official format.
        
        Format:
        INCIDENT TYPE: [weapon threat/suspicious person/trespassing]
        SUBJECTS: [number and description of individuals visible]
        ACTIONS OBSERVED: [what they were doing]
        THREAT LEVEL: [immediate/potential/resolved]
        
        Be factual, concise, and professional. Maximum 4 lines."""

        response = model.generate_content([prompt] + pil_frames)
        summary = response.text.strip()

        app_state["emergency_history"][history_index]["summary"] = summary
        print(f"Generated summary for {video_path}: {summary}")

    except ImportError:
        app_state["emergency_history"][history_index]["summary"] = (
            "Gemini API not installed (pip install google-generativeai)"
        )
    except Exception as e:
        app_state["emergency_history"][history_index]["summary"] = (
            f"Summary generation failed: {str(e)}"
        )
        print(f"Summary generation error: {e}")


def recording_worker():
    print("Recording worker thread started")

    while True:
        try:
            if app_state["latest_frame"] is not None:
                with app_state["frame_lock"]:
                    frame_copy = app_state["latest_frame"].copy()

                if (
                    app_state["is_recording"]
                    and app_state["current_recording"] is not None
                ):
                    app_state["current_recording"].write(frame_copy)

                if (
                    app_state["emergency_recording"]
                    and app_state["emergency_video_writer"] is not None
                ):
                    app_state["emergency_video_writer"].write(frame_copy)

            time.sleep(0.033)

        except Exception as e:
            print(f"Recording error: {e}")
            time.sleep(0.5)


def start_emergency_recording():
    if app_state["emergency_recording"]:
        return

    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recordings/emergency_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        app_state["emergency_video_writer"] = cv2.VideoWriter(
            filename, fourcc, 20.0, (640, 480)
        )
        app_state["emergency_recording"] = True
        app_state["emergency_video_path"] = filename
        app_state["emergency_start_time"] = datetime.now()

        print(f"Emergency recording started: {filename}")
    except Exception as e:
        print(f"Failed to start emergency recording: {e}")


def stop_emergency_recording():
    if not app_state["emergency_recording"]:
        return None

    try:
        if app_state["emergency_video_writer"] is not None:
            app_state["emergency_video_writer"].release()
            app_state["emergency_video_writer"] = None

        video_path = app_state["emergency_video_path"]
        duration = (datetime.now() - app_state["emergency_start_time"]).total_seconds()

        app_state["emergency_recording"] = False
        app_state["emergency_video_path"] = None
        app_state["emergency_start_time"] = None

        print(f"Emergency recording stopped: {video_path} ({duration}s)")

        return video_path, duration

    except Exception as e:
        print(f"Failed to stop emergency recording: {e}")
        return None


def generate_frames():
    while True:
        cam = get_camera()
        success, frame = cam.read()

        if not success:
            break

        with app_state["frame_lock"]:
            app_state["latest_frame"] = frame.copy()

        raw_face_count = detect_faces_simple(frame)
        stable_count = get_stable_face_count(raw_face_count)
        app_state["face_count"] = stable_count

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

        time.sleep(0.033)


# Flask routes


@app.route("/")
def index():
    if app_state["setup_complete"]:
        return render_template("dashboard.html")
    return render_template("advisor_setup.html")


@app.route("/advisor_setup", methods=["POST"])
def advisor_setup():
    data = request.json
    app_state["user_name"] = data.get("name", "")
    app_state["user_email"] = data.get("email", "")
    app_state["user_phone"] = data.get("phone", "")

    return jsonify({"success": True})


@app.route("/face_capture")
def face_capture():
    return render_template("face_capture.html", user_name=app_state["user_name"])


@app.route("/training_progress")
def training_progress():
    return render_template("training_progress.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/capture_training_frame", methods=["POST"])
def capture_training_frame():
    cam = get_camera()
    success, frame = cam.read()

    if success:
        _, buffer = cv2.imencode(".jpg", frame)
        img_b64 = buffer.tobytes()
        return jsonify({"success": True, "frame": img_b64.hex()})

    return jsonify({"success": False})


@app.route("/store_training_frame", methods=["POST"])
def store_training_frame():
    if "training_frames" not in app_state:
        app_state["training_frames"] = []

    data = request.json
    frame_hex = data.get("frame", "")

    if frame_hex:
        img_data = bytes.fromhex(frame_hex)
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is not None:
            app_state["training_frames"].append(frame)
            return jsonify(
                {"success": True, "count": len(app_state["training_frames"])}
            )

    return jsonify({"success": False})


@app.route("/upload_training_images", methods=["POST"])
def upload_training_images():
    frames = app_state.get("training_frames", [])
    name = app_state["user_name"]

    if not frames:
        return jsonify({"success": False, "message": "No frames captured"})

    success, message = vision_helper.upload_training_images(name, frames)

    app_state["training_frames"] = []

    return jsonify({"success": success, "message": message})


@app.route("/train_model", methods=["POST"])
def train_model():
    success, message = vision_helper.train_model()

    if success:
        app_state["setup_complete"] = True

    return jsonify({"success": success, "message": message})


@app.route("/get_state")
def get_state():
    emergency_active, countdown = threat_monitor.get_emergency_status()

    return jsonify(
        {
            "face_count": app_state["stable_face_count"],
            "last_recognition": app_state["last_recognition"],
            "current_alert": app_state["current_alert"],
            "hand_raised": app_state["hand_raised"],
            "emergency_active": emergency_active,
            "emergency_countdown": countdown,
            "setup_complete": app_state["setup_complete"],
            "is_recording": app_state["is_recording"],
            "emergency_history": app_state["emergency_history"][:5],
        }
    )


@app.route("/start_recording", methods=["POST"])
def start_recording():
    if app_state["is_recording"]:
        return jsonify({"success": False, "message": "Already recording"})

    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recordings/recording_{timestamp}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        app_state["current_recording"] = cv2.VideoWriter(
            filename, fourcc, 20.0, (640, 480)
        )
        app_state["is_recording"] = True
        app_state["recording_start_time"] = datetime.now()

        return jsonify({"success": True, "filename": filename})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})


@app.route("/stop_recording", methods=["POST"])
def stop_recording():
    if not app_state["is_recording"]:
        return jsonify({"success": False, "message": "Not recording"})

    try:
        if app_state["current_recording"] is not None:
            app_state["current_recording"].release()
            app_state["current_recording"] = None

        duration = (datetime.now() - app_state["recording_start_time"]).total_seconds()

        app_state["recordings"].insert(
            0,
            {
                "timestamp": app_state["recording_start_time"].strftime("%I:%M %p"),
                "duration": int(duration),
                "summary": "Processing...",
            },
        )

        if len(app_state["recordings"]) > 10:
            app_state["recordings"].pop()

        app_state["is_recording"] = False
        app_state["recording_start_time"] = None

        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)})


@app.route("/get_recordings")
def get_recordings():
    return jsonify({"recordings": app_state["recordings"]})


@app.route("/serve_video/<path:filename>")
def serve_video(filename):
    from flask import send_file

    video_path = os.path.join("recordings", filename)
    if os.path.exists(video_path):
        return send_file(video_path, mimetype="video/mp4")
    return jsonify({"error": "Video not found"}), 404


@app.route("/set_api_key", methods=["POST"])
def set_api_key():
    data = request.json
    api_key = data.get("api_key", "")
    app_state["gemini_api_key"] = api_key
    return jsonify({"success": True})


@app.route("/check_servers")
def check_servers():
    face_ok, vision_ok = vision_helper.check_servers()
    return jsonify({"face_server": face_ok, "vision_server": vision_ok})


if __name__ == "__main__":
    print("Starting SentraSight")

    os.makedirs("recordings", exist_ok=True)

    hand_thread = threading.Thread(target=continuous_hand_detection, daemon=True)
    hand_thread.start()
    print("Hand detection started")

    recording_thread = threading.Thread(target=recording_worker, daemon=True)
    recording_thread.start()
    print("Recording worker started")

    weapon_thread = threading.Thread(target=continuous_weapon_detection, daemon=True)
    weapon_thread.start()
    print("Weapon detection started")

    face_rec_thread = threading.Thread(target=continuous_face_recognition, daemon=True)
    face_rec_thread.start()
    print("Face recognition started")

    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True, use_reloader=False)
