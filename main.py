import tkinter as tk
import threading
from threading import Lock

from atm_ui import ATMUI
from security_worker import SecurityWorker   # refactored integrated.py


# -----------------------------
# SECURITY WORKER
# -----------------------------
security = SecurityWorker()
security_thread = threading.Thread(
    target=security.run,
    daemon=True
)
security_thread.start()


# -----------------------------
# UI (MAIN THREAD)
# -----------------------------
root = tk.Tk()

# Dummy lock (kept only to satisfy ATMUI signature)
ui_lock = Lock()

app = ATMUI(root, security, ui_lock)


def on_close():
    security.stop()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()
