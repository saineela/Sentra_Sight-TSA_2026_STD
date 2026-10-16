import os
import sys
import json
import base64
import hashlib
import time
import warnings
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import face_recognition
import joblib

warnings.filterwarnings("ignore")  # I dontcare


class FaceRecServer:
    def __init__(self, host="0.0.0.0", port=8080):
        self.host = host
        self.port = port
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Create directories, create them if they don't exist
        Path("data/images").mkdir(parents=True, exist_ok=True)
        Path("data/models").mkdir(parents=True, exist_ok=True)

        # Initialize models
        self._init_models()

        # State
        self.known_encodings = {}
        self.known_names = []
        self.person_sessions = {}
        self.face_threshold = (
            0.78  # similarity threshold for recognizing as known person
        )

        # Load existing models
        self._load_existing_models()

        print(f"Face Recognition Server initialized on {self.device}")

    def _init_models(
        self,
    ):  # Initialize the face recognition model (ResNet50 backbone with custom head)
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Identity()
        self.model = self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),  # Standard ImageNet normalization from guides
            ]
        )

    def _load_existing_models(
        self,
    ):  # Load any existing trained models from disk on startup
        models_dir = Path("data/models")
        if models_dir.exists():
            for model_file in models_dir.glob("*.pkl"):
                try:
                    model_data = joblib.load(model_file)
                    name = model_data["name"]
                    embeddings = np.array(model_data["embeddings"])
                    self.known_encodings[name] = embeddings
                    self.known_names.append(name)
                    print(f"Loaded model: {name} ({len(embeddings)} embeddings)")
                except Exception as e:
                    print(f"Failed to load {model_file}: {e}")

    def get_embed(
        self, face_img
    ):  # Get embedding vector for a face image using the model
        img = Image.fromarray(face_img).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.model(img_tensor).cpu().numpy().flatten()

    def gen_syn_data(
        self, face_img, num=200
    ):  # Create synthetic variations of a face image for training, preparing a larger dataset from limited samples
        variations = []
        h, w = face_img.shape[:2]

        # Rotations
        for angle in np.linspace(-20, 20, 10):
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            variations.append(cv2.warpAffine(face_img, M, (w, h)))

        # Brightness variations
        for b in np.linspace(0.7, 1.3, 8):
            variations.append(np.clip(face_img * b, 0, 255).astype(np.uint8))

        # Noise adjustments
        for _ in range(30):
            noise = np.random.normal(0, 8, face_img.shape).astype(np.uint8)
            variations.append(np.clip(face_img + noise, 0, 255).astype(np.uint8))

        # Flips
        variations.append(cv2.flip(face_img, 1))

        while len(variations) < num:
            variations.append(variations[np.random.randint(0, len(variations))])

        return variations[:num]

    def train_model(
        self, person_name, image_paths
    ):  # Train a model for a person given their name and images
        print(f"Training {person_name} with {len(image_paths)} images...")
        all_embeddings = []

        for img_path in image_paths:
            img = cv2.imread(img_path)
            if img is None:
                continue

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = face_recognition.face_locations(rgb)

            if faces:
                t, r, b, l = faces[0]
                margin = 20
                t = max(0, t - margin)
                b = min(img.shape[0], b + margin)
                l = max(0, l - margin)
                r = min(img.shape[1], r + margin)
                face = rgb[t:b, l:r]

                for syn_face in self.gen_syn_data(face, 50):
                    emb = self.get_embed(syn_face)
                    emb = emb / np.linalg.norm(emb)
                    all_embeddings.append(emb)

        if len(all_embeddings) > 100:
            all_embeddings = np.array(all_embeddings)
            self.known_encodings[person_name] = all_embeddings
            self.known_names.append(person_name)

            mean_emb = np.mean(all_embeddings, axis=0)
            mean_emb = mean_emb / np.linalg.norm(mean_emb)
            similarities = [np.dot(emb, mean_emb) for emb in all_embeddings]
            mean_sim = np.mean(similarities)
            std_sim = np.std(similarities)

            model_data = {
                "name": person_name,
                "embeddings": all_embeddings.tolist(),
                "mean_embedding": mean_emb.tolist(),
                "threshold": max(0.60, mean_sim - (1.5 * std_sim)),
                "training_similarity_mean": float(mean_sim),
                "training_similarity_std": float(std_sim),
            }

            joblib.dump(model_data, f"data/models/{person_name}.pkl")
            print(f"Model trained for {person_name}")
            return True

        print(
            f"Training failed: only {len(all_embeddings)} embeddings. Please restart!"
        )
        return False

    def rec_face(self, embedding):  # Use embeddings to recognize a face
        if not self.known_encodings:
            return "stranger", 0.0, False

        best_name = "stranger"
        best_sim = 0.0

        for name, embeddings in self.known_encodings.items():
            similarities = [np.dot(embedding, emb) for emb in embeddings]
            max_sim = max(similarities)
            mean_sim = np.mean(similarities)
            median_sim = np.median(similarities)
            combined_sim = 0.5 * max_sim + 0.3 * mean_sim + 0.2 * median_sim

            if combined_sim > best_sim:
                best_sim = combined_sim
                best_name = name

        if best_sim > self.face_threshold:
            return best_name, best_sim, True
        return "stranger", best_sim, False

    def handle_upload(self, data):  # Handle image uploads for training
        name = data.get("name", "unknown").replace(" ", "_")
        images = data.get("images", [])

        session_id = hashlib.md5(f"{name}{time.time()}".encode()).hexdigest()[:8]
        session_path = f"data/images/{session_id}"
        os.makedirs(session_path, exist_ok=True)

        image_paths = []
        for i, img_b64 in enumerate(images):
            if "," in img_b64:
                img_data = base64.b64decode(img_b64.split(",")[1])
            else:
                img_data = base64.b64decode(img_b64)

            img_path = f"{session_path}/{i}.jpg"
            with open(img_path, "wb") as f:
                f.write(img_data)
            image_paths.append(img_path)

        self.person_sessions[session_id] = {"name": name, "paths": image_paths}
        print(f"Uploaded {len(images)} images for {name} (Session: {session_id})")

        return {
            "status": "success",
            "session_id": session_id,
            "message": f"Uploaded {len(images)} images",
        }

    def handle_train(self, data):  # Handle training request for a session
        session_id = data.get("session_id")

        if session_id not in self.person_sessions:
            return {"status": "error", "message": "Session not found"}

        session = self.person_sessions[session_id]
        success = self.train_model(session["name"], session["paths"])

        if success:
            return {
                "status": "success",
                "message": f"Trained model for {session['name']}",
            }

    def rec_handle(
        self, data
    ):  # Handle recognition request for an uploaded image frame
        img_b64 = data.get("image", "")

        if "," in img_b64:
            img_data = base64.b64decode(img_b64.split(",")[1])
        else:
            img_data = base64.b64decode(img_b64)

        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb)
        result = {"name": "stranger", "confidence": 0.0, "is_known": False}

        if face_locations:
            t, r, b, l = face_locations[0]
            margin = 20
            t = max(0, t - margin)
            b = min(img.shape[0], b + margin)
            l = max(0, l - margin)
            r = min(img.shape[1], r + margin)
            face_img = rgb[t:b, l:r]

            if face_img.size > 0:
                embedding = self.get_embed(face_img)
                embedding = embedding / np.linalg.norm(embedding)
                name, confidence, is_known = self.rec_face(embedding)
                result = {
                    "name": name,
                    "confidence": float(confidence),
                    "is_known": is_known,
                }

                if is_known:
                    print(f"Recognized: {name} ({confidence:.3f})")
                else:
                    print(f"Stranger detected!")
        else:
            print("No face detected")
            result = {"name": "no_face", "confidence": 0.0, "is_known": False}

        return {"status": "success", "result": result}

    def get_status(
        self,
    ):  # Return server status and model info, when running health checks using
        return {
            "status": "running",
            "gpu": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None,
            "models": list(self.known_encodings.keys()),
            "threshold": self.face_threshold,
            "model_count": len(self.known_encodings),
        }


class FaceHTTPHandler(
    BaseHTTPRequestHandler
):  # HTTP request handler for the face recognition server
    server_instance = None

    def do_POST(self):
        content_length = int(self.headers["Content-Length"])
        post_data = self.rfile.read(content_length)

        try:
            data = json.loads(post_data)
        except:
            data = {}

        response = {"status": "error", "message": "Invalid request"}

        if self.path == "/upload":
            response = self.server_instance.handle_upload(data)
        elif self.path == "/train":
            response = self.server_instance.handle_train(data)
        elif self.path == "/recognize":
            response = self.server_instance.rec_handle(data)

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


def facerec_run(host="0.0.0.0", port=8080):  # Start the face recognition server
    server = FaceRecServer(host, port)
    FaceHTTPHandler.server_instance = server

    httpd = HTTPServer((host, port), FaceHTTPHandler)
    print(f"Face Recognition Server on http://{host}:{port}")
    print(f"Models loaded: {len(server.known_encodings)}")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Face Recognition Server...")
        httpd.shutdown()


if __name__ == "__main__":
    facerec_run()
