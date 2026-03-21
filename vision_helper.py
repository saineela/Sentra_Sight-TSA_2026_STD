import requests
import base64
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import mediapipe as mp
from concurrent.futures import ThreadPoolExecutor, as_completed

class VisHelper:
    def __init__(self, face_server="https://facerec.securehomesolutions.uk", vision_server="https://vision.securehomesolutions.uk"): 
        # Initialize with server URLs for face recognition and scene analysis. 
        #Session management for training is also handled here, used to diffrentiate between multiple devices and users.
        self.face_server=face_server
        self.vision_server=vision_server
        self.sessionid=None
        self.known_person=None
        self.threads=ThreadPoolExecutor(max_workers=8) # Used during stranger verification to run multiple 
        
    def encode_image(self, frame) -> str: # Turns an OpenCV image frame into a base64 string for transmission to the servers for further analysis.
        _, buffer=cv2.imencode('.jpg', frame)
        return base64.b64encode(buffer).decode('utf-8')
    
    def upl_train_img(self, name: str, frames: List) -> Tuple[bool, str]: # Uploads trainign images to face recognition server and trains the model for that person. Returns success status and session ID or error message.
        images_b64=[self.encode_image(frame) for frame in frames]
        
        try:
            response=requests.post(
                f"{self.face_server}/upload",
                json={"name": name, "images": images_b64},
                timeout=30
            )
            data=response.json()
            
            if data.get('status') == 'success':
                self.sessionid=data.get('sessionid')
                self.known_person=name
                return True, self.sessionid
            return False, data.get('message', 'Upload failed')
        except Exception as e:
            return False, str(e)
    
    def train_model(self) -> Tuple[bool, str]:
        if not self.sessionid:
            return False, "No session ID available"
        
        try:
            response=requests.post(
                f"{self.face_server}/train",
                json={"sessionid": self.sessionid},
                timeout=60
            )
            data=response.json()
            
            if data.get('status') == 'success':
                return True, data.get('message', 'Training complete')
            return False, data.get('message', 'Training failed')
        except Exception as e:
            return False, str(e)
    
    def recognize_face(self, frame) -> Dict:
        img_b64=self.encode_image(frame)
        
        try:
            response=requests.post(
                f"{self.face_server}/recognize",
                json={"image": img_b64},
                timeout=5
            )
            data=response.json()
            
            if data.get('status') == 'success':
                result=data.get('result', {})
                return {
                    'success': True,
                    'name': result.get('name', 'unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'is_known': result.get('is_known', False)
                }
            return {'success': False, 'name': 'error', 'confidence': 0.0, 'is_known': False}
        except Exception as e:
            return {'success': False, 'name': 'error', 'confidence': 0.0, 'is_known': False}

    def _single_analyze(self, img_b64: str) -> Dict: # Internal method to perform a single analysis request to the vision server. Used for both initial analysis and verification requests.
        try:
            response=requests.post(
                f"{self.vision_server}/analyze",
                json={"image": img_b64},
                timeout=5
            )
            data=response.json()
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
        except Exception:
            pass
        return self._empty_analysis()

    def anly_scene(self, frame) -> Dict: # Basic scene analysis without verification. This method can be used for quick checks where we don't need the extra reliability like stranger verification.
        img_b64=self.encode_image(frame) # Base 64 encode the image to send to the vision server.
        return self._single_analyze(img_b64)

    def stranger_ver(self, frame) -> Dict: # 6 Step verification before determining the person is a stranger or the patient themselves. This is used to reduce false positives for stranger detection, which is a critical alert that we want to be as accurate as possible.
        img_b64=self.encode_image(frame)
        first_result=self._single_analyze(img_b64)

        if not first_result['success']:
            return first_result

        # Weapons detection is trusted immediately to ensure rapid alerts for dangerous situations, without the need for additional verification which could delay critical warnings.
        if first_result['has_weapons']:
            return first_result

        # If no persons detected at all, return early.
        if first_result['person_count'] == 0:
            return first_result

        # When a stranger is detected, we want to verify it with 5 additional parallel requests. Each request takes about 0.9 ms.
        futures=[ 
            self.threads.submit(self._single_analyze, img_b64),
            self.threads.submit(self._single_analyze, img_b64),
            self.threads.submit(self._single_analyze, img_b64),
            self.threads.submit(self._single_analyze, img_b64),
            self.threads.submit(self._single_analyze, img_b64),
            self.threads.submit(self._single_analyze, img_b64),
        ]

        results=[first_result]
        for future in as_completed(futures, timeout=6):
            try:
                results.append(future.result())
            except Exception:
                pass

        # Model voting to confirm stranger presence: we require at least 5 out of 6 results to agree on person_count > 0 for a valid stranger alert.
        personver_votes=sum(1 for r in results if r.get('success') and r.get('person_count', 0) > 0)

        if personver_votes >= 5:
            first_result['_verified']=True
            first_result['_votes']=personver_votes
            return first_result
        else:
            # Not enough agreement — suppress the alert by zeroing out person data
            first_result['person_count']=0
            first_result['persons']=[]
            first_result['_verified']=False
            first_result['_votes']=personver_votes
            return first_result

    def anly_scene(self, frame) -> Dict:
        img_b64=self.encode_image(frame)
        try:
            response=requests.post(
                f"{self.vision_server}/analyze",
                json={"image": img_b64},
                timeout=5
            )
            data=response.json()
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
            return self.anly_none()
        except Exception as e:
            return self.anly_none()
    
    def anly_none(self) -> Dict: # When nothing is found or an error occurs, we return a consistent structure with success=False and empty data. This helps the app handle failures without needing to check for missing keys.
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
        face_ok=False
        vision_ok=False
        try:
            response=requests.get(f"{self.face_server}/", timeout=4)
            face_ok=response.status_code == 200
        except:
            pass
        try:
            response=requests.get(f"{self.vision_server}/", timeout=4)
            vision_ok=response.status_code == 200
        except:
            pass
        return face_ok, vision_ok


class HandDetector:
    def __init__(self, min_detection_confidence=0.6, min_tracking_confidence=0.6):
        self.mp_hands_module=mp.solutions.hands
        self.hands=self.mp_hands_module.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.palm_history=[]
        self.detection_threshold=4  # require strong consistency

    def hand_raised(self, frame) -> bool:
        rgb_frame=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results=self.hands.process(rgb_frame)
        hand_detected=False
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks,
                results.multi_handedness
            ):
                label=handedness.classification[0].label
                if self._is_open_palm(hand_landmarks, label):
                    # Check that hand is actually raised (above wrist)
                    wrist=hand_landmarks.landmark[self.mp_hands_module.HandLandmark.WRIST]
                    middle_tip=hand_landmarks.landmark[self.mp_hands_module.HandLandmark.MIDDLE_FINGER_TIP]
                    if middle_tip.y < wrist.y:
                        hand_detected=True
                        break

        # Smoothen detection
        self.palm_history.append(1 if hand_detected else 0)
        if len(self.palm_history) > 6:
            self.palm_history.pop(0)
        return sum(self.palm_history) >= self.detection_threshold

    def _is_open_palm(self, hand_landmarks, hand_label):
        lm=hand_landmarks.landmark
        H=self.mp_hands_module.HandLandmark
        fingers_extended=0

        # Thumb logic (left/right hand have opposite thumb directions). For right hand, Thumb is extended if tip is to the left of IP joint. For left hand, Thumb is extended if tip is to the right of IP joint.
        if hand_label == "Right":
            if lm[H.THUMB_TIP].x < lm[H.THUMB_IP].x:
                fingers_extended += 1
        else:
            if lm[H.THUMB_TIP].x > lm[H.THUMB_IP].x:
                fingers_extended += 1

        # Other fingers configured the same for both hands: if tip is above PIP joint, it's considered extended.
        fingers=[
            (H.INDEX_FINGER_TIP, H.INDEX_FINGER_PIP),
            (H.MIDDLE_FINGER_TIP, H.MIDDLE_FINGER_PIP),
            (H.RING_FINGER_TIP, H.RING_FINGER_PIP),
            (H.PINKY_TIP, H.PINKY_PIP),
        ]

        for tip, pip in fingers:
            if lm[tip].y < lm[pip].y:
                fingers_extended += 1
        return fingers_extended >= 4


class ThreatMon: # This class manages the state and timing of alerts for strangers and weapons, as well as the emergency mode triggered by hand-raise. It ensures that alerts are not spammed and that the emergency mode has a countdown before it can be reset.
    def __init__(self):
        self.last_stranger_alert=0
        self.last_weapon_alert=0
        self.stranger_alert_cooldown=4
        self.weapon_alert_cooldown=2
        self.emergency_active=False
        self.emergency_start_time=0
        self.emergency_countdown=10
    
    def alr_stg(self, stranger_position: str) -> Tuple[bool, str]: # Alerts Stranger presence with cooldown to prevent spamming. Returns with position info, more persnolized.
        current_time=time.time()
        if current_time - self.last_stranger_alert > self.stranger_alert_cooldown:
            self.last_stranger_alert=current_time
            return True, f"Stranger approaching on your {stranger_position}"
        return False, ""
    
    def alr_wep(self, weapon_info: Dict, position: str) -> Tuple[bool, str]: # Similar to stranger alert but for weapons. Alerts with weapon type and position, and has a shorter cooldown since weapons are critical.
        current_time=time.time()
        if current_time - self.last_weapon_alert > self.weapon_alert_cooldown:
            self.last_weapon_alert=current_time
            weapon_name=weapon_info.get('item', 'object')
            return True, f"DANGER: Sharp object detected on {position} side"
        return False, ""
    
    def trig911(self): # Triggers the Red 911 emergency mode, which starts a countdown, and can be cancelled by the user raising their hand.
        self.emergency_active=True
        self.emergency_start_time=time.time()
    
    def cancel_911(self): # Cancels the 911 mode, resetting the emergency state and timers.
        self.emergency_active=False
        self.emergency_start_time=0
    
    def get_991_stats(self) -> Tuple[bool, int]: # Emegency Status check for frontend to display countdown. Returns whether emergency is active and how many seconds are remaining in the countdown.
        if not self.emergency_active:
            return False, 0
        elapsed=time.time() - self.emergency_start_time
        remaining=max(0, self.emergency_countdown - int(elapsed))
        if remaining == 0:
            return True, 0
        return True, remaining
    
    def reset(self): # Resets all alert timers and emergency state. Trigger when the user cancels an alert or when the situation has been resolved, for example when the user raises his hand.
        self.last_stranger_alert=0
        self.last_weapon_alert=0
        self.emergency_active=False
        self.emergency_start_time=0