import os
import sys
import json
import base64
import time
import warnings
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
import cv2
from ultralytics import YOLO
import torch

warnings.filterwarnings("ignore")


class VisAnlServer:  # Main class for the vision analysis server, which loads the YOLO models and handles image analysis requests
    def __init__(self, host="0.0.0.0", port=8081):
        self.host = host
        self.port = port
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Loading YOLOv8 models...")
        self.person_model = YOLO("yolov8m.pt")
        self.weapon_model = YOLO("yolov8m.pt")

        self.person_model.to(self.device)
        self.weapon_model.to(self.device)

        # Configuration
        self.weapon_classes = {
            76: "scissors",
            44: "bottle",
            31: "cell phone",
            24: "backpack",
            26: "handbag",
            "weapon_keywords": [
                "knife",
                "gun",
                "pistol",
                "rifle",
                "sword",
                "blade",
                "machete",
                "axe",
                "bat",
                "club",
                "crowbar",
                "hammer",
                "screwdriver",
                "sharp",
                "weapon",
            ],
        }
        self.confidence_threshold = 0.25
        self.small_object_threshold = 0.05
        self.enhance_small_objects = True

        print(f"Vision Analysis Server initialized on {self.device}")
        print(f" Person detection: Active")
        print(f" Weapon detection: Active")

    def detect_people(
        self, img, frame_width, frame_height
    ):  # Detect People other than the patient in the image and determine their position and distance based on bounding box size and location
        persons = []
        results = self.person_model(img, device=self.device, conf=0.4)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if cls == 0:  # person class
                center_x = (x1 + x2) / 2
                if center_x < frame_width * 0.33:
                    position = "left"
                elif center_x > frame_width * 0.66:
                    position = "right"
                else:
                    position = "center"

                person_height = y2 - y1
                if person_height > frame_height * 0.5:
                    distance = "close"
                elif person_height > frame_height * 0.25:
                    distance = "medium"
                else:
                    distance = "far"

                persons.append(
                    {
                        "position": position,
                        "distance": distance,
                        "confidence": conf,
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    }
                )

        return persons

    def detect_weapons(
        self, img, frame_width, frame_height
    ):  # Detect weapons in the image using the weapon model (YOLOv8m), and determine their position and distance based on bounding box size and location.
        weapons = []
        results = self.weapon_model(img, device=self.device, conf=0.25)[0]

        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = results.names[cls].lower()
            obj_area = ((x2 - x1) * (y2 - y1)) / (frame_width * frame_height)

            # Check if object is a weapon
            is_weapon = False
            if cls in self.weapon_classes and cls not in [24, 26, 31, 44]:
                is_weapon = True
                label = self.weapon_classes[cls]

            for keyword in self.weapon_classes["weapon_keywords"]:
                if keyword in label:
                    is_weapon = True
                    break

            if is_weapon:
                center_x = (x1 + x2) / 2
                if center_x < frame_width * 0.33:
                    position = "left"
                elif center_x > frame_width * 0.66:
                    position = "right"
                else:
                    position = "center"

                weapons.append(
                    {
                        "item": label,
                        "position": position,
                        "confidence": conf,
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "distance": "far"
                        if obj_area < self.small_object_threshold
                        else "close",
                    }
                )

        return weapons

    def anly_img(
        self, img_b64
    ):  # Analyzes the image, which decodes the base64 image, runs person and weapon detection, and generates a description of the scene based on the results.
        # Decode image for processing
        if "," in img_b64:
            img_data = base64.b64decode(img_b64.split(",")[1])
        else:
            img_data = base64.b64decode(img_b64)

        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame_height, frame_width = img.shape[:2]

        # Run detections
        persons = self.detect_people(img, frame_width, frame_height)
        weapons = self.detect_weapons(img, frame_width, frame_height)

        # Create detetection status line
        if not persons:
            description = "No person detected"
        elif len(persons) == 1:
            description = f"Person detected on {persons[0]['position']} side, {persons[0]['distance']}"
        else:
            desc = [f"{p['position']} ({p['distance']})" for p in persons]
            description = f"{len(persons)} people: " + ", ".join(desc)

        if weapons:
            weapon_desc = [f"{w['item']} ({w['position']})" for w in weapons]
            description += f" | Weapons: {', '.join(weapon_desc)}"

        print(f"Analysis DONE: {len(persons)} persons, {len(weapons)} weapons")

        return {
            "status": "success",
            "persons": persons,
            "weapons": weapons,
            "description": description,
            "person_count": len(persons),
            "has_weapons": len(weapons) > 0,
            "threat_level": "confirmed" if weapons else "none",
        }

    def get_status(
        self,
    ):  # Return server status and model info, when running health checks using the HTTP Handler
        return {
            "status": "running",
            "gpu": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
            "far_detection": self.enhance_small_objects,
            "threshold": self.confidence_threshold,
        }


class VisHTTPHandler(
    BaseHTTPRequestHandler
):  # HTTP request handler for the vision analysis server, which processes incoming requests and interacts with the VisAnlServer instance to perform image analysis and return results.
    server_instance = None

    def do_POST(self):
        content_length = int(self.headers["Content-Length"])
        post_data = self.rfile.read(content_length)

        try:
            data = json.loads(post_data)
        except:
            data = {}

        response = {"status": "error", "message": "Invalid request"}

        if self.path == "/analyze":
            img_b64 = data.get("image", "")
            response = self.server_instance.anly_img(img_b64)

        self._send_response(response)

    def do_GET(self):
        response = self.server_instance.get_status()
        self._send_response(response)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_response(self, data):
        self.send_response(200)
        self.send_header("Content-type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


def visanly(
    host="0.0.0.0", port=8081
):  # Start the vision analysis server, Listen to HTTP server for incoming requests.
    server = VisAnlServer(host, port)
    VisHTTPHandler.server_instance = server
    httpd = HTTPServer((host, port), VisHTTPHandler)
    print(f"Vision Analysis Server on http://{host}:{port}")
    print(" Weapon distance detection: Active")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Vision Analysis Server...")
        httpd.shutdown()


if __name__ == "__main__":
    visanly()
