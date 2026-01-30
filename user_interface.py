import tkinter as tk
import threading
import time

# ------------------ Security Controller ------------------

class SecuritySystem:
    def __init__(self):
        self.initial_checks_done = False
        self.running = True

    def run_initial_checks(self):
        # Simulate ML processing delay
        time.sleep(3)

        # Assume checks passed
        self.initial_checks_done = True
        print("Initial age & mask check passed")

    def continuous_monitoring(self):
        while self.running:
            # Weapon detection
            # Multi-person detection
            print("Background security monitoring running...")
            time.sleep(2)

# ------------------ ATM UI ------------------

class ATMUI:
    def __init__(self, root, security):
        self.root = root
        self.security = security

        self.root.attributes('-fullscreen', True)
        self.root.configure(bg="black")

        self.label = tk.Label(
            root,
            text="Please stand clearly in front of the camera",
            fg="white",
            bg="black",
            font=("Arial", 28)
        )
        self.label.pack(expand=True)

        self.check_initial_status()

    def check_initial_status(self):
        if self.security.initial_checks_done:
            self.show_card_screen()
        else:
            self.root.after(500, self.check_initial_status)

    def show_card_screen(self):
        self.label.config(text="Please insert your card\n(Press any alphabet key)")
        self.root.bind("<Key>", self.card_inserted)

    def card_inserted(self, event):
        if event.char.isalpha():
            self.root.unbind("<Key>")
            self.show_language_menu()

    def show_language_menu(self):
        self.label.config(
            text="Select Language\n1. English\n2. Hindi\n3. Marathi"
        )
        self.root.bind("<Key>", self.language_selected)

    def language_selected(self, event):
        if event.char in ['1', '2', '3']:
            self.root.unbind("<Key>")
            self.show_pin_screen()

    def show_pin_screen(self):
        self.label.config(text="Enter your 4-digit PIN")
        self.pin = ""
        self.root.bind("<Key>", self.enter_pin)

    def enter_pin(self, event):
        if event.char.isdigit():
            self.pin += event.char
            if len(self.pin) == 4:
                self.root.unbind("<Key>")
                self.end_session()

    def end_session(self):
        self.label.config(text="Thank You\nPlease take your card")
        self.security.running = False
        self.root.after(3000, self.root.destroy)

# ------------------ Main Execution ------------------

security = SecuritySystem()

threading.Thread(target=security.run_initial_checks, daemon=True).start()
threading.Thread(target=security.continuous_monitoring, daemon=True).start()

root = tk.Tk()
app = ATMUI(root, security)
root.mainloop()