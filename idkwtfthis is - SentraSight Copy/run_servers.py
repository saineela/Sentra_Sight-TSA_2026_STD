import threading
import time
from facerec import FaceRecServer, FaceHTTPHandler, facerec_run
from vision import VisAnlServer, VisHTTPHandler, visanly


def start_facerec():
    server = FaceRecServer("0.0.0.0", 8080)
    FaceHTTPHandler.server_instance = server
    from http.server import HTTPServer

    httpd = HTTPServer(("0.0.0.0", 8080), FaceHTTPHandler)
    print("Face Recognition Server running on http://0.0.0.0:8080")
    httpd.serve_forever()


def start_vision():
    server = VisAnlServer("0.0.0.0", 8081)
    VisHTTPHandler.server_instance = server
    from http.server import HTTPServer

    httpd = HTTPServer(("0.0.0.0", 8081), VisHTTPHandler)
    print("Vision Analysis Server running on http://0.0.0.0:8081")
    httpd.serve_forever()


if __name__ == "__main__":
    t1 = threading.Thread(target=start_facerec, daemon=True)
    t2 = threading.Thread(target=start_vision, daemon=True)

    t1.start()
    t2.start()

    print("Both servers started!")
    print("Face Rec: http://localhost:8080")
    print("Vision:   http://localhost:8081")
    print("Press Ctrl+C to stop")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down...")
