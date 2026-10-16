import requests
import base64
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import mediapipe as mp

class VisionHelper:
    def __init__(self, face_server="https://facerec.securehomesolutions.uk", vision_server="https://vision.securehomesolutions.uk"):
        self.face_server = face_server
        self.vision_server = vision_server
        self.session_id = None
        self.known_person_name = None
        
    def encode_image(self, frame) -> str:
        _, buffer = cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')
    
    def upload_training_images(self, name: str, frames: List) -> Tuple[bool, str]:
        images_b64 = [self.encode_image(frame) for frame in frames]
        
        try:
            response = requests.post(
                f"{self.face_server}/upload",
                json={"name": name, "images": images_b64},
                timeout=30
            )
            data = response.json()
            
            if data.get('status') == 'success':
                self.session_id = data.get('session_id')
                self.known_person_name = name
                return True, self.session_id
            return False, data.get('message', 'Upload failed')
        except Exception as e:
            return False, str(e)
    
    def train_model(self) -> Tuple[bool, str]:
        if not self.session_id:
            return False, "No session ID available"
        
        try:
            response = requests.post(
                f"{self.face_server}/train",
                json={"session_id": self.session_id},
                timeout=60
            )
            data = response.json()
            
            if data.get('status') == 'success':
                return True, data.get('message', 'Training complete')
            return False, data.get('message', 'Training failed')
        except Exception as e:
            return False, str(e)
    
    def recognize_face(self, frame) -> Dict:
        img_b64 = self.encode_image(frame)
        
        try:
            response = requests.post(
                f"{self.face_server}/recognize",
                json={"image": img_b64},
                timeout=5
            )
            data = response.json()
            
            if data.get('status') == 'success':
                result = data.get('result', {})
                return {
                    'success': True,
                    'name': result.get('name', 'unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'is_known': result.get('is_known', False)
                }
            return {'success': False, 'name': 'error', 'confidence': 0.0, 'is_known': False}
        except Exception as e:
            return {'success': False, 'name': 'error', 'confidence': 0.0, 'is_known': False}
    
    def analyze_scene(self, frame) -> Dict:
        img_b64 = self.encode_image(frame)
        
        try:
            response = requests.post(
                f"{self.vision_server}/analyze",
                json={"image": img_b64},
                timeout=5
            )
            data = response.json()
            
            if data.get('status') == 'success':
                return {
                    'success': True,
                    'persons': data.get('persons', []),
                    'weapons': data.get('weapons', []),
                    'description': data.get('description', ''),
                    'person_count': data.get('person_count', 0),
                    'has_weapons': data.get('has_weapons', False),
                    'threat_level': data.get('threat_level', 'none')
                }
            return self._empty_analysis()
        except Exception as e:
            return self._empty_analysis()
    
    def _empty_analysis(self) -> Dict:
        return {
            'success': False,
            'persons': [],
            'weapons': [],
            'description': '',
            'person_count': 0,
            'has_weapons': False,
            'threat_level': 'none'
        }
    
    def check_servers(self) -> Tuple[bool, bool]:
        face_ok = False
        vision_ok = False
        
        try:
            response = requests.get(f"{self.face_server}/", timeout=3)
            face_ok = response.status_code == 200
        except:
            pass
        
        try:
            response = requests.get(f"{self.vision_server}/", timeout=3)
            vision_ok = response.status_code == 200
        except:
            pass
        
        return face_ok, vision_ok


class HandDetector:
    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mp_hands_module = mp.solutions.hands
        self.hands = self.mp_hands_module.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )

        self.palm_history = []
        self.detection_threshold = 4  # require strong consistency

    def detect_raised_hand(self, frame) -> bool:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        hand_detected = False

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                label = handedness.classification[0].label

                if self._is_open_palm(hand_landmarks, label):
                    # 🔥 Check that hand is actually raised (above wrist)
                    wrist = hand_landmarks.landmark[self.mp_hands_module.HandLandmark.WRIST]
                    middle_tip = hand_landmarks.landmark[self.mp_hands_module.HandLandmark.MIDDLE_FINGER_TIP]

                    if middle_tip.y < wrist.y:
                        hand_detected = True
                        break

        # Smooth detection
        self.palm_history.append(1 if hand_detected else 0)
        if len(self.palm_history) > 6:
            self.palm_history.pop(0)

        return sum(self.palm_history) >= self.detection_threshold

    def _is_open_palm(self, hand_landmarks, hand_label):
        lm = hand_landmarks.landmark
        H = self.mp_hands_module.HandLandmark

        fingers_extended = 0

        # Thumb logic (left/right safe)
        if hand_label == "Right":
            if lm[H.THUMB_TIP].x < lm[H.THUMB_IP].x:
                fingers_extended += 1
        else:
            if lm[H.THUMB_TIP].x > lm[H.THUMB_IP].x:
                fingers_extended += 1

        # Other fingers
        fingers = [
            (H.INDEX_FINGER_TIP, H.INDEX_FINGER_PIP),
            (H.MIDDLE_FINGER_TIP, H.MIDDLE_FINGER_PIP),
            (H.RING_FINGER_TIP, H.RING_FINGER_PIP),
            (H.PINKY_TIP, H.PINKY_PIP),
        ]

        for tip, pip in fingers:
            if lm[tip].y < lm[pip].y:
                fingers_extended += 1

        return fingers_extended >= 4




class ThreatMonitor:
    def __init__(self):
        self.last_stranger_alert = 0
        self.last_weapon_alert = 0
        self.stranger_alert_cooldown = 4
        self.weapon_alert_cooldown = 2
        self.emergency_active = False
        self.emergency_start_time = 0
        self.emergency_countdown = 10
    
    def should_alert_stranger(self, stranger_position: str) -> Tuple[bool, str]:
        current_time = time.time()
        
        if current_time - self.last_stranger_alert > self.stranger_alert_cooldown:
            self.last_stranger_alert = current_time
            return True, f"Stranger approaching on your {stranger_position}"
        
        return False, ""
    
    def should_alert_weapon(self, weapon_info: Dict, position: str) -> Tuple[bool, str]:
        current_time = time.time()
        
        if current_time - self.last_weapon_alert > self.weapon_alert_cooldown:
            self.last_weapon_alert = current_time
            weapon_name = weapon_info.get('item', 'object')
            return True, f"DANGER: Sharp object detected on {position} side"
        
        return False, ""
    
    def start_emergency(self):
        self.emergency_active = True
        self.emergency_start_time = time.time()
    
    def cancel_emergency(self):
        self.emergency_active = False
        self.emergency_start_time = 0
    
    def get_emergency_status(self) -> Tuple[bool, int]:
        if not self.emergency_active:
            return False, 0
        
        elapsed = time.time() - self.emergency_start_time
        remaining = max(0, self.emergency_countdown - int(elapsed))
        
        if remaining == 0:
            return True, 0
        
        return True, remaining
    
    def reset(self):
        self.last_stranger_alert = 0
        self.last_weapon_alert = 0
        self.emergency_active = False
        self.emergency_start_time = 0