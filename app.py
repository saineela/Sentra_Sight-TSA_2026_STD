import os
import sys
import time
import threading
import webbrowser
from pathlib import Path
import shelve
from server_manager import ServerManager
from nicegui import ui
from panel import web_interfacel

# Create necessary directories, if they don't exist, for storing models and images. 
#This ensures the application has the required structure to operate without errors related to missing folders.
Path("data/models").mkdir(parents=True, exist_ok=True)
Path("data/images").mkdir(parents=True, exist_ok=True)
localdb=shelve.open("sentra_sight_db") # Load the shelve database to track server status and other persistent data across sessions

class SentraSightApp:    
    def __init__(self):
        self.server_manager = ServerManager()
        self.running = False
        
    def start(self): # Start the application, print welcome message, and launch the web panel
        print("="*60)
        print("Sentra Sight services are booting up...")
        print("="*60)
        time.sleep(2) # looks cool if you have transition
        print("\nStarting Web Panel, please wait...")
        localdb["server_status"] = "0" # Initialize shelve local db to reflect servers aren't on yet, at the start of the application
        self.start_web_panel() # Start web panel
        
        
    def start_web_panel(self):
        web_interfacel(self.server_manager)
        print("Automatic launch in 2 secsonds...")
        ui.run(title='Sentra Sight Panel',host='0.0.0.0',port=5050,reload=True,show=True)
    
    def stop(self):
        print("\nBye, Sentra Sight is shutting down...")
        self.running = False
        self.server_manager.stop_all()
        localdb["server_status"]="0" # Update shelve local db to reflect servers are stopped
        os._exit(0)

if __name__ in {"__main__", "__mp_main__"}: # This allows multiprocessing according to the way Python handles multiprocessing on different platforms, ensuring compatibility and preventing issues when spawning new processes for the servers.
    try:
        app = SentraSightApp()
        app.start()
        while app.running:
            time.sleep(1)
    except KeyboardInterrupt:
        app.stop()
