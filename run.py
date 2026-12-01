import os
import subprocess
import sys
import threading
import time

from agente_api import iniciar_api

if __name__ == "__main__":
    api_thread = threading.Thread(target=iniciar_api, kwargs={"host": "0.0.0.0", "port": 5000}, daemon=True)
    api_thread.start()
    time.sleep(2)
    print("API Flask iniciada en http://127.0.0.1:5000")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(base_dir, "app_streamlit.py")

    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", app_path, "--server.port", "8501"]
    )
    try:
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print("\nServicios detenidos.")