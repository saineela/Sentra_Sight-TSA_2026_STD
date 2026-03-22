import time
from nicegui import ui
import shelve

localdb=shelve.open("sentra_sight_db")

def web_interfacel(server_manager):
    
    @ui.page('/')
    def main_page():
        
        # State tracker
        if localdb["server_status"] == "1":
            servers_running = True
        else:
            servers_running = False
        
        # UI Layout
        with ui.column().classes('w-full p-0 m-0'):
            with ui.row().classes('w-full min-h-screen'):
                # Sidebar Design Comp
                with ui.column().classes('w-64 bg-white p-6 border-r border-gray-200 h-screen sticky top-0'):
                    ui.label('SentraSight').classes('text-2xl font-bold text-gray-900 mb-8 tracking-tight')
                    
                    # Live Systems Status
                    with ui.column().classes('space-y-6 w-full'):
                        with ui.column().classes('w-full'):
                            ui.label('Live Systems').classes('text-xs uppercase text-gray-400 font-bold mb-3')
                            
                            with ui.row().classes('w-full justify-between text-sm mb-2'):
                                ui.label('Face Server')
                                face_status = ui.label('● Offline').classes('text-red-400 font-medium')
                            
                            with ui.row().classes('w-full justify-between text-sm'):
                                ui.label('Vision Server')
                                vision_status = ui.label('● Offline').classes('text-red-400 font-medium')
                        
                        # Power Button
                        power_btn = ui.button('Start Servers')
                        power_btn.classes('w-full bg-black text-white py-3 rounded-lg text-sm font-medium hover:bg-gray-800 transition-all')
                        
                        # Quick links to check status
                        with ui.column().classes('border-t pt-4 w-full'):
                            ui.label('Quick Links').classes('text-xs uppercase text-gray-400 font-bold mb-3')
                            
                            with ui.column().classes('space-y-2 w-full'):
                                with ui.link(target='https://facerec.securehomesolutions.uk', new_tab=True).classes('underline'):
                                    with ui.row().classes('w-full justify-between text-xs text-blue-500 hover:text-blue hover:translate-x-1 transition-transform'):
                                        ui.label('Face Recognition API')
                                
                                with ui.link(target='https://vision.securehomesolutions.uk', new_tab=True).classes('underline'):
                                    with ui.row().classes('w-full justify-between text-xs text-blue-500 hover:text-blue hover:translate-x-1 transition-transform'):
                                        ui.label('Vision Processing API')
                    
                # ========== MAIN CONTENT ==========
                with ui.column().classes('flex-1 p-8'):
                    # Terminal Console
                    console = ui.column().classes('w-full bg-gray-900 rounded-xl overflow-hidden shadow-2xl mb-8')
                    with console:
                        with ui.row().classes('bg-gray-800 px-4 py-2 w-full justify-between'):
                            ui.label('Terminal Output').classes('text-[10px] text-gray-500 font-mono')
                            ui.label('LIVE').classes('text-red-500 text-[10px] font-mono')
                        
                        console_log = ui.log(max_lines=150).classes('w-full h-200 font-mono text-xs text-green-400 bg-gray-900 p-4')
                        console_log.push('> System Ready!')
        
        # ========== FUNCTIONS ==========
        
        def toggle_servers():
            nonlocal servers_running
            
            if not servers_running:
                # Start servers
                server_manager.start_face_server()
                server_manager.start_vision_server()
                
                power_btn.text = 'Stop Servers'
                power_btn.classes('bg-red-600 text-white !important')
                
                face_status.text = '● Online'
                face_status.classes(remove='text-red-400 font-medium')
                face_status.classes(add='text-green-500 font-bold')
                vision_status.text = '● Online'
                vision_status.classes(remove='text-red-400 font-medium')
                vision_status.classes(add='text-green-500 font-bold')
                
                servers_running = True
                localdb["server_status"]="1"
                
            else:
                # Stop servers
                time.sleep(1)
                console_log.push("> Systems Shutting Down...")
                server_manager.stop_face_server()
                server_manager.stop_vision_server()
                face_status.text = '● wait'
                face_status.classes(remove='text-green-500 font-bold')
                face_status.classes(add='text-red-400 font-medium')
                vision_status.text = '● wait'
                vision_status.classes(remove='text-green-500 font-bold')
                vision_status.classes(add='text-red-400 font-medium')
                time.sleep(3)

                power_btn.text = 'Start Servers'
                power_btn.classes('bg-black text-white !important')
                
                face_status.text = '● Offline'
                vision_status.text = '● Offline'
                
                servers_running = False
                localdb["server_status"]="0"
                
                time.sleep(3)
                console_log.clear()
                console_log.push("> Systems Stopped. Click 'Start Servers' to go online.")
        
        def update_console():
            if servers_running:
                logs = server_manager.get_all_logs(30)
                if logs:
                    console_log.clear()
                    for log in logs:
                        console_log.push(f'> {log}')
        
        # Set button click handler
        power_btn.on('click', toggle_servers)
        
        # sync console every 2 seconds
        ui.timer(2.0, update_console)
    
    return main_page
