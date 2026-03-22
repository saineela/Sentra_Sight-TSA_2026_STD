import os
import sys
import time
import subprocess
import threading
from pathlib import Path

class ServerManager:
    def __init__(self):
        # init default vars
        self.face_process = None
        self.vision_process = None
        self.face_logs = []
        self.vision_logs = []
        self.face_start_time = None
        self.vision_start_time = None
        
        # Locks to keep things from overloading
        self._face_log_lock = threading.Lock()
        self._vision_log_lock = threading.Lock()

    def _manage_server(self, action, server_type): # Start/Stop servers based on type and action, and handle logging and status updates accordingly
        # Setup variables based on which server we are talking to
        if server_type == "face":
            proc_attr = "face_process"
            time_attr = "face_start_time"
            module = "facerec"
            port = "8080"
            label = "Face Recognition"
        else:
            proc_attr = "vision_process"
            time_attr = "vision_start_time"
            module = "vision"
            port = "8081"
            label = "Vision Analysis"

        # Get the current process object, if any
        current_proc = getattr(self, proc_attr)

        # Start the server given
        if action == "start":
            if current_proc is not None and current_proc.poll() is None:
                return False # Alredy running
            
            self._add_log(f"Starting {label} Server...", server_type)
            
            try:
                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                
                proc = subprocess.Popen(
                    [sys.executable, '-m', module],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                    bufsize=1
                )
                
                # Save the process and the time it started
                setattr(self, proc_attr, proc)
                setattr(self, time_attr, time.time())
                
                # Start the background thread to read logs
                t = threading.Thread(target=self._read_pipe, args=(proc.stdout, server_type))
                t.daemon = True
                t.start()
                
                self._add_log(f"{label} Server started on port {port}", server_type)
                return True
            except Exception as e:
                self._add_log(f"ERROR: {e}", server_type)
                return False

        # Stop the server given
        elif action == "stop":
            self._add_log(f"Shutting down {label} Server...", server_type)
            if current_proc is not None:
                try:
                    current_proc.terminate()
                    current_proc.wait(timeout=5)
                except:
                    current_proc.kill()
                
                # Reset the variables to none
                setattr(self, proc_attr, None)
                setattr(self, time_attr, None)
            
            self._add_log(f"{label} Sentra Sight offline", server_type)
            return True

    # Console Log handlers

    def _read_pipe(self, pipe, server_type): # Read output from the server process and add it to the logs
        for line in iter(pipe.readline, ''):
            clean_line = line.strip()
            if clean_line:
                self._add_log(clean_line, server_type)
        pipe.close()

    def _add_log(self, message, server_type): # Add msg to the log
        if server_type == "face":
            lock = self._face_log_lock
            log_list = self.face_logs
            prefix = "[FaceRecognition]"
        else:
            lock = self._vision_log_lock
            log_list = self.vision_logs
            prefix = "[VisionProcessor]"
        
        with lock:
            log_list.append(f"{prefix} {message}")
            # If log is too long, remove the oldest lines
            if len(log_list) > 200:
                del log_list[:-200]

    def get_face_logs(self, count=30):
        with self._face_log_lock:
            return self.face_logs[-count:]
        
    def get_vision_logs(self, count=30):
        with self._vision_log_lock:
            return self.vision_logs[-count:]

    def get_all_logs(self, count=30):
        # Combines half from face and half from vision
        face = self.get_face_logs(count // 2)
        vision = self.get_vision_logs(count // 2)
        combined = face + vision
        return combined[-count:]
    
    # USE THESE APIs for your code. They handle all the logic and logging for starting/stopping services
    def start_face_server(self):
        return self._manage_server("start", "face")

    def start_vision_server(self):
        return self._manage_server("start", "vision")

    def stop_face_server(self):
        return self._manage_server("stop", "face")

    def stop_vision_server(self):
        return self._manage_server("stop", "vision")
    
    def stop_all(self):
        self.stop_face_server()
        self.stop_vision_server()
