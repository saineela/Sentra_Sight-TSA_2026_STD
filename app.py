import os, cv2, time, threading, numpy as np
from flask import Flask, render_template, Response, request, jsonify, send_file
from datetime import datetime
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from vision_helper import VisHelper, HandDetector, ThreatMon

app=Flask(__name__)
PRE_EVENT_SECONDS=15 # how many seconds of video to keep in the pre-event buffer for emergency recording
FRAME_RATE=20 # For the pre-event buffer and segment recording, we use a lower frame rate to save resources, as it is not critical to have super high FPS for these recordings, and it allows us to have more context leading up to the event without consuming too much disk space or processing power.
PRE_EVENT_BUFFER_SIZE=PRE_EVENT_SECONDS*FRAME_RATE
SEG_DURATION_SECONDS=5*60 # Continuous segment recording — cut a new file every 5 minutes, so transcoding doesnt take too long, as we will need to cut out the clip from the middle of the recording.
app_state={ # All states of the app controlled and intialized from here, the boolean manner maintains easy access and understanding of the app for learners aswell.
    'setup_complete': False,
    'user_name': '', 'user_email': '', 'user_phone': '',
    'face_count': 0,
    'face_count_history': [],
    'stable_face_count': 0,
    'last_recognition': None,
    'current_alert': '',
    'hand_raised': False,
    'strangers': {},
    'last_analysis_time': 0,
    'analysis_interval': 2.0,
    'last_recognition_time': 0,
    'recognition_interval': 3.0,
    'is_processing': False,
    'is_analyzing': False,
    'latest_frame': None,
    'frame_lock': threading.Lock(),

    # Continuous Recording states
    'seg_rec': False,
    'seg_writer': None,
    'seg_start_time': None,
    'seg_path': None,
    'segs': [],

    # Emergency recording states
    'emergency_history': [],
    'emergency_rec': False,
    'emergency_video_writer': None,
    'emergency_video_path': None,
    'emergency_start_time': None,

    # Manual Recording states
    'is_rec': False,
    'current_rec': None,
    'rec_start_time': None,
    'recs': [],
}

pre_event_buffer=deque(maxlen=PRE_EVENT_BUFFER_SIZE)
pre_event_lock=threading.Lock()

vision_helper=VisHelper()
hand_detector=HandDetector()
threat_monitor=ThreatMon()
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml') # Using the Haar Cascade for face detection as a simple method to count faces in the frame, for faster interpretaion as face recognition cant run continuously on a low powered device.
executor=ThreadPoolExecutor(max_workers=8) 

# ---------------------------------------------------------------------------
# Camera stream
# ---------------------------------------------------------------------------
class CameraStream:
    def __init__(self):
        self.camera=None
        self.running=True
        executor.submit(self.update)

    def update(self):
        self.camera=cv2.VideoCapture(0)
        self.camera.set(3, 640)
        self.camera.set(4, 480)
        self.camera.set(5, 30)
        while self.running:
            ret, frame=self.camera.read()
            if ret:
                with app_state['frame_lock']:
                    app_state['latest_frame']=frame.copy()
            time.sleep(0.01)

    def get_frame(self):
        with app_state['frame_lock']:
            return app_state['latest_frame'].copy() if app_state['latest_frame'] is not None else None

cam_stream=CameraStream()

# Face Detection using Haar Cascade to get a quick count of faces present in the frame. This is used to trigger face recognition only when there are faces detected, or when someone new gets added.
def detect_faces(frame):
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return len(face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)))

def get_stable_face_count(current_count):
    app_state['face_count_history'].append(current_count)
    if len(app_state['face_count_history']) > 10:
        app_state['face_count_history'].pop(0)
    if len(app_state['face_count_history']) < 5:
        return app_state['stable_face_count']
    most_common=Counter(app_state['face_count_history']).most_common(1)[0][0]
    if app_state['stable_face_count'] != most_common and \
       sum(1 for c in app_state['face_count_history'][-5:] if c==most_common) >= 3:
        app_state['stable_face_count']=most_common
    return app_state['stable_face_count']

def run_face_rec(frame): # We dont run this all time, because it is resource intensive and takes long time on low-powered devices.
    try:
        rec=vision_helper.recognize_face(frame)
        if rec['success']:
            app_state['last_recognition']=rec
    finally:
        app_state['is_processing']=False

# Scene Analysis with 6 time verification for stranger detection & immediate weapon detection. The main threat monitoring logic, where we analyze each frame for potential threats.
def anly_threats(frame):
    try:
        an=vision_helper.stranger_ver(frame)
        if not an['success']:
            return
        
        if an['has_weapons'] and an['weapons']: # Weapons Check - This runs every few secs and if a weapon is detected, it triggers an emergency recording immediately.
            w  =an['weapons'][0]
            pos=w.get('position', 'unknown')
            alert, msg=threat_monitor.alr_wep(w, pos)
            if alert:
                app_state['current_alert']=msg
                threat_monitor.trig911()
                start_emergency_rec()   # pulls 20-s pre-buffer automatically
                p_name=(app_state['last_recognition'].get('name', 'unknown')
                          if app_state['last_recognition'] else 'unknown')
                app_state['emergency_history'].insert(0, {
                    'time': datetime.now().strftime('%I:%M %p'),
                    'type': 'weapon',
                    'description': f"Weapon: {w.get('item', 'unknown')} on {pos}",
                    'person': p_name,
                    'video_path': None
                })

        elif an['person_count'] > 0: # Stranger check runs evey few secs, trigger along side with Weapon detetction, but requires 6-time verification ofc, we cant just classify and misinterpret a person right?.
            for p in an['persons']:
                pos =p.get('position', 'center')
                dist=p.get('distance', 'far')
                is_stranger=(not app_state['last_recognition'].get('is_known', False)
                               if app_state['last_recognition'] else True)
                if is_stranger:
                    key=f"{pos}_{int(time.time() / 8)}"
                    if key not in app_state['strangers']:
                        app_state['strangers'][key]=True
                        alert, msg=threat_monitor.alr_stg(pos)
                        if alert:
                            app_state['current_alert']=msg
                            app_state['emergency_history'].insert(0, {
                                'time': datetime.now().strftime('%I:%M %p'),
                                'type': 'stranger',
                                'description': f"Stranger on {pos}, {dist} (verified {an.get('_votes',1)}/3)",
                                'person': 'stranger',
                                'video_path': None
                            })
                            break
            if len(app_state['strangers']) > 30:
                app_state['strangers'].clear()

        if len(app_state['emergency_history']) > 10:
            app_state['emergency_history'].pop()
    finally:
        app_state['is_analyzing']=False

def _new_seg_path(): # Helper function for automatic threat segment editing, to generate new file path for each 5 min segment.
    return f"recordings/segment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"

def start_seg_rec(): 
    # We're recording segments continuously in 5-minute intervals, so when emergency happens, we can pull the relevant segment and cut out the clip from it.
    # Also, as an entire emergency recording can be too long for emergency situations, and it only triggers after the danger is detected.
    # This allows us to have knowldege of the past 20 secs context leading up to the end of the event. 
    path=_new_seg_path()
    writer=cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), float(FRAME_RATE), (640, 480))
    app_state.update({
        'seg_rec': True,
        'seg_writer': writer,
        'seg_start_time': time.time(),
        'seg_path': path,
    })
    return path

def rotate_seg_if_due(): # Check if the current segment has reached its duration limit, and if so, close it and start a new one.
    if not app_state['seg_rec']:
        start_seg_rec()
        return
    elapsed=time.time() - app_state['seg_start_time']
    if elapsed >= SEG_DURATION_SECONDS:
        # Close the old segment
        old_writer=app_state['seg_writer']
        old_path  =app_state['seg_path']
        old_start =app_state['seg_start_time']
        if old_writer:
            old_writer.release()
        app_state['segs'].insert(0, {
            'path': old_path,
            'timestamp': datetime.fromtimestamp(old_start).strftime('%I:%M %p'),
            'duration': int(elapsed),
        })
        if len(app_state['segs']) > 20:
            # Optionally delete old segment file to save disk space
            try:
                old_seg=app_state['segs'].pop()
                if old_seg['path'] and os.path.exists(old_seg['path']):
                    os.remove(old_seg['path'])
            except Exception:
                pass
        start_seg_rec() # Execute the next Segment recording immediately after rotating, to ensure continuous coverage without gaps.

def start_emergency_rec(): # Emergency Recording prcoess, triggered by weapon detection.
    if app_state['emergency_rec']: # Checks if Emergency recording is already active, if so it doesnt start a new one.
        return   # already recording an emergency

    filename=f"recordings/emergency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    writer=cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), float(FRAME_RATE), (640, 480))

    if not writer.isOpened():
        print(f"Failed to open emergency writer: {filename}")
        return

    with pre_event_lock:
        for bf in pre_event_buffer:
            writer.write(bf)

    app_state.update({'emergency_rec': True,'emergency_video_writer': writer,'emergency_video_path': filename,'emergency_start_time': datetime.now(),})


def stop_emergency_rec(reason='cancelled'): # Defaults to being cancelled, as inactive.
    # Stop the emergency recording and return (path, duration_seconds).
    # reason= 'cancelled' (hand raised) or when '911' (called by user or countdown being over)
    if not app_state['emergency_rec']:
        return None, 0
    writer=app_state['emergency_video_writer']
    if writer:
        writer.release()
    duration=(datetime.now() - app_state['emergency_start_time']).total_seconds()
    path=app_state['emergency_video_path']
    app_state.update({
        'emergency_rec': False,
        'emergency_video_writer': None,
        'emergency_video_path': None,
        'emergency_start_time': None,
    })
    return path, duration

def main(): # The main loop that runs in the background, handling all continuous tasks like recording, analysis and monitoring etc.
    last_seg_check=0
    while True:
        frame=cam_stream.get_frame()
        if frame is None:
            time.sleep(0.05) # If no frame is available, wait a bit before trying again to avoid busy-waiting and consuming CPU unnecessarily.
            continue
        with pre_event_lock:
            pre_event_buffer.append(frame.copy())

        # Continuous segment recording (rotate every 5 min)
        t=time.time()
        if t - last_seg_check >= 5:   # check every 5s to avoid perframe overhead
            last_seg_check=t
            rotate_seg_if_due()

        if app_state['seg_rec'] and app_state['seg_writer']:
            app_state['seg_writer'].write(frame)

        # Emergency recording
            if app_state['emergency_rec'] and app_state['emergency_video_writer'] is not None:
                app_state['emergency_video_writer'].write(frame)

        # Manual recording button triggered recording
        if app_state['is_rec'] and app_state['current_rec']:
            app_state['current_rec'].write(frame)

        # When Hand raised, cancel the emergency recording if active, and mark the latest emergency event as cancelled in the history.
        # Along with generating an inteligent summary for the incedent.
        palm_detected=hand_detector.hand_raised(frame)
        app_state['hand_raised']=palm_detected

        if palm_detected and threat_monitor.emergency_active:
            threat_monitor.cancel_911()
            app_state['current_alert']=""
            path, dur=stop_emergency_rec(reason='cancelled')
            if path and app_state['emergency_history']:
                app_state['emergency_history'][0].update({
                    'video_path': path,
                    'duration': int(dur),
                    'status': 'cancelled',
                })

        # Scene analysis (uses six times verification for strangers)
        if (app_state['setup_complete']
                and not app_state['is_analyzing']
                and t - app_state['last_analysis_time'] >= app_state['analysis_interval']):
            app_state['last_analysis_time']=t
            app_state['is_analyzing']=True
            executor.submit(anly_threats, frame)

        # Face recognition
        if (app_state['setup_complete']
                and app_state['stable_face_count'] > 0
                and not app_state['is_processing']
                and t - app_state['last_recognition_time'] >= app_state['recognition_interval']):
            app_state['last_recognition_time']=t
            app_state['is_processing']=True
            executor.submit(run_face_rec, frame)

        time.sleep(0.033) # Limit the loop from overflowing the CPU. Very specfic sleep time for 30 FPS.

def gen_frames(): # Pulls the frame from the camera stream, and applies face detetction, then logic to see if triggering facerecognition is required or not.
    while True:
        frame=cam_stream.get_frame()
        if frame is None:
            time.sleep(0.05)
            continue
        app_state['face_count']=get_stable_face_count(detect_faces(frame))
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + cv2.imencode('.jpg', frame)[1].tobytes()
               + b'\r\n')
        time.sleep(0.033) # 30 FPS limit for streaming. Good limit for frames, without disturbance in image quality.

# APPLICATION ROUTES (Web interface ofc)
@app.route('/')
def index():
    return render_template('dashboard.html') if app_state['setup_complete'] else render_template('advisor_setup.html')

@app.route('/advisor_setup', methods=['POST'])
def advisor_setup():
    data=request.json
    app_state.update({
        'user_name': data.get('name', ''),
        'user_email': data.get('email', ''),
        'user_phone': data.get('phone', ''),
    })
    return jsonify({'success': True})

@app.route('/face_capture')
def face_capture():
    return render_template('face_capture.html', user_name=app_state['user_name'])

@app.route('/training_progress')
def training_progress():
    return render_template('training_progress.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/capture_training_frame', methods=['POST'])
def capture_train_frame():
    frame=cam_stream.get_frame()
    return (jsonify({'success': True, 'frame': cv2.imencode('.jpg', frame)[1].tobytes().hex()})
        if frame is not None else jsonify({'success': False}))

@app.route('/upload_training_images', methods=['POST'])
def upl_train_img():
    frames=[
        cv2.imdecode(np.frombuffer(bytes.fromhex(h), np.uint8), cv2.IMREAD_COLOR)
        for h in request.json.get('frames', [])
        if cv2.imdecode(np.frombuffer(bytes.fromhex(h), np.uint8), cv2.IMREAD_COLOR) is not None
    ]
    success, message=vision_helper.upl_train_img(app_state['user_name'], frames)
    return jsonify({'success': success, 'message': message})

@app.route('/train_model', methods=['POST'])
def train_model():
    success, message=vision_helper.train_model()
    if success:
        app_state['setup_complete']=True
    return jsonify({'success': success, 'message': message})

@app.route('/get_state')
def get_state():
    active, cd=threat_monitor.get_991_stats()
    return jsonify({
        'face_count': app_state['stable_face_count'],
        'last_recognition': app_state['last_recognition'],
        'current_alert': app_state['current_alert'],
        'hand_raised': app_state['hand_raised'],
        'emergency_active': active,
        'emergency_countdown': cd,
        'setup_complete': app_state['setup_complete'],
        'is_rec': app_state['is_rec'],
        'seg_rec': app_state['seg_rec'],
        'emergency_history': app_state['emergency_history'][:5],
    })

@app.route('/call_911', methods=['POST'])
def call_911(): # calling 911
    threat_monitor.cancel_911()
    app_state['current_alert']=""
    path, dur=stop_emergency_rec(reason='911')
    if path and app_state['emergency_history']:
        app_state['emergency_history'][0].update({
            'video_path': path,
            'duration': int(dur),
            'status': '911_called',
        })
    return jsonify({'success': True, 'video_path': path, 'duration': int(dur)})

@app.route('/start_recording', methods=['POST'])
def start_rec():
    if app_state['is_rec']:
        return jsonify({'success': False, 'message': 'Already recording'})
    filename=f"recordings/recording_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    app_state.update({
        'current_rec': cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (640, 480)),
        'is_rec': True,
        'rec_start_time': datetime.now(),
    })
    return jsonify({'success': True, 'filename': filename})

@app.route('/stop_recording', methods=['POST'])
def stop_rec():
    if not app_state['is_rec']:
        return jsonify({'success': False, 'message': 'Not recording'})
    if app_state['current_rec']:
        app_state['current_rec'].release()
    app_state['recs'].insert(0, {
        'timestamp': app_state['rec_start_time'].strftime('%I:%M %p'),
        'duration': int((datetime.now() - app_state['rec_start_time']).total_seconds()),
        'summary': 'Processing...',
    })
    if len(app_state['recs']) > 10:
        app_state['recs'].pop()
    app_state.update({'current_rec': None, 'is_rec': False, 'rec_start_time': None})
    return jsonify({'success': True})

@app.route('/get_recordings')
def get_rec():
    return jsonify({'recs': app_state['recs']})

@app.route('/get_segments')
def get_seg(): # Gets the Last 20 segments for the dashboard.
    return jsonify({'seg': app_state['segs'][:20]})

@app.route('/serve_video/<path:filename>')
def serve_vid(filename):
    path=os.path.join('Recordings', filename)
    return (send_file(path, mimetype='video/mp4')
            if os.path.exists(path)
            else (jsonify({'error': 'Video not found'}), 404))

@app.route('/check_servers')
def ping_server():
    f_ok, v_ok=vision_helper.ping_server()
    return jsonify({'face_server': f_ok, 'vision_server': v_ok})

if __name__=='__main__':
    os.makedirs('Recordings', exist_ok=True)
    threading.Thread(target=main, daemon=True).start() # Running the main background worker in a seperate thread.
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True, use_reloader=False)
