import asyncio
import cv2
import threading
import time
import numpy as np
from aiohttp import web


class CameraStream:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._cap = None
        self._thread = None
        self._running = False
        self._frame = None
        self._clients = []
        self._frame_lock = threading.Lock()
        self._fps = 30
        self._quality = 85

    @property
    def camera(self):
        return self._cap

    @property
    def camera_active(self):
        return self._running and self._cap is not None and self._cap.isOpened()

    def start(self, camera_index=0, width=640, height=480):
        if self._running:
            return

        self._cap = cv2.VideoCapture(camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera_index}")

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print("[Camera] Camera stream started")

    def _capture_loop(self):
        while self._running:
            if self._cap is not None and self._cap.isOpened():
                ret, frame = self._cap.read()
                if ret:
                    with self._frame_lock:
                        self._frame = frame.copy()
                else:
                    time.sleep(0.01)
            else:
                time.sleep(0.01)

    def get_frame(self):
        with self._frame_lock:
            if self._frame is None:
                return None
            _, jpeg = cv2.imencode(
                ".jpg", self._frame, [cv2.IMWRITE_JPEG_QUALITY, self._quality]
            )
            return jpeg.tobytes()

    def get_latest_frame(self):
        """Get latest frame (no encoding)"""
        with self._frame_lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def stop(self):
        self._running = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        print("[Camera] Camera stream stopped")

    @property
    def is_running(self):
        return self._running

    def get_status(self):
        return {
            "running": self._running,
            "camera_active": self.camera_active,
            "fps": self._fps,
        }


async def mjpeg_handler(request):
    camera = CameraStream()

    async def generate():
        while True:
            frame = camera.get_frame()
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            await asyncio.sleep(0.033)

    return web.Response(
        body=generate(),
        content_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


async def video_frame_handler(request):
    """Return single frame as JPEG"""
    camera = CameraStream()
    frame = camera.get_frame()

    if frame:
        return web.Response(body=frame, content_type="image/jpeg")
    return web.Response(status=404, text="No frame available")


async def status_handler(request):
    camera = CameraStream()
    return web.json_response(camera.get_status())


async def control_handler(request):
    camera = CameraStream()
    data = await request.json()
    action = data.get("action")

    if action == "start":
        camera.start()
        return web.json_response({"status": "started", **camera.get_status()})
    elif action == "stop":
        camera.stop()
        return web.json_response({"status": "stopped", **camera.get_status()})
    elif action == "status":
        return web.json_response(camera.get_status())

    return web.json_response({"error": "Unknown action"}, status=400)


def create_app():
    app = web.Application()
    app.router.add_get("/stream", mjpeg_handler)
    app.router.add_get("/video", mjpeg_handler)
    app.router.add_get("/video_frame", video_frame_handler)
    app.router.add_get("/status", status_handler)
    app.router.add_post("/control", control_handler)
    return app


def get_camera():
    """Get the singleton camera instance"""
    return CameraStream()


def start_camera_server(host="0.0.0.0", port=5001):
    """Start the camera server as a separate process"""
    import subprocess
    import sys

    camera = CameraStream()
    camera.start()

    app = create_app()
    print(f"[Camera Server] Running on http://{host}:{port}")
    print(f"[Camera Server] Stream available at http://{host}:{port}/stream")
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    camera = CameraStream()
    camera.start()

    app = create_app()
    print("=" * 60)
    print("[Camera] Camera Stream Server")
    print("[Camera] Endpoints:")
    print("  - GET /stream   : MJPEG video stream")
    print("  - GET /video    : MJPEG video stream (alias)")
    print("  - GET /video_frame : Single JPEG frame")
    print("  - GET /status   : Camera status")
    print("  - POST /control : Start/stop camera")
    print("=" * 60)
    web.run_app(app, host="0.0.0.0", port=5001)
