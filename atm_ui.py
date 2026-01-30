import tkinter as tk
from PIL import Image, ImageTk
import cv2
from card_db import CARD_USERS


class ATMUI:
    def __init__(self, root, security, lock):
        self.root = root
        self.security = security      # SecurityWorker
        self.lock = lock

        self.current_user = None
        self.entered_pin = ""

        self.root.title("SBU Bank ATM Simulation")
        self.root.geometry("1000x600")
        self.root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=1000, height=600, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.draw_gradient()

        self.cam_label = tk.Label(root, bg="black")
        self.cam_label.place(x=720, y=20, width=250, height=180)

        self.text_id = self.canvas.create_text(
            300, 220,
            text="Welcome to SBU Bank\n\nSecurity check in progress...",
            fill="white",
            font=("Helvetica", 22, "bold"),
            width=520,
            justify="center"
        )

        self.update_camera_feed()
        self.check_security_and_proceed()

    # ---------------- BACKGROUND ----------------
    def draw_gradient(self):
        for i in range(600):
            g = int(70 + (120 - 70) * (i / 600))
            b = int(160 + (255 - 160) * (i / 600))
            self.canvas.create_line(0, i, 1000, i, fill=f"#00{g:02x}{b:02x}")

    # ---------------- CAMERA ----------------
    def update_camera_feed(self):
        with self.lock:
            frame = self.security.latest_frame

        if frame is not None:
            frame = cv2.resize(frame, (250, 180))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(frame))
            self.cam_label.configure(image=img)
            self.cam_label.image = img

        self.root.after(40, self.update_camera_feed)

    # ---------------- SECURITY ----------------
    def check_security_and_proceed(self):
        with self.lock:
            allowed = self.security.security_state.get("session_allowed", False)
            state = self.security.security_state.get("access_state", "unknown")

        if allowed and state == "granted":
            self.show_insert_card()
        else:
            self.root.after(500, self.check_security_and_proceed)

    # ================= ATM FLOW =================

    def show_insert_card(self):
        self.canvas.itemconfig(
            self.text_id,
            text="Access Granted\n\nInsert Card"
        )
        self.root.bind("<Key>", self.handle_card_insert)

    def handle_card_insert(self, event):
        key = event.char.upper()
        if key in CARD_USERS:
            self.current_user = CARD_USERS[key]
            self.entered_pin = ""
            self.root.unbind("<Key>")
            self.show_pin_entry()

    def show_pin_entry(self):
        self.canvas.itemconfig(self.text_id, text="Enter PIN")
        self.root.bind("<Key>", self.handle_pin)

    def handle_pin(self, event):
        if event.char.isdigit():
            self.entered_pin += event.char
            self.canvas.itemconfig(
                self.text_id,
                text="Enter PIN\n" + "*" * len(self.entered_pin)
            )

            if len(self.entered_pin) == 4:
                self.root.unbind("<Key>")
                if self.entered_pin == self.current_user["pin"]:
                    self.show_language_select()
                else:
                    self.canvas.itemconfig(
                        self.text_id,
                        text="Invalid PIN\nSession Ended"
                    )
                    self.root.after(3000, self.show_insert_card)

    def show_language_select(self):
        self.canvas.itemconfig(
            self.text_id,
            text="Select Language\n\n1. English\n2. Hindi"
        )
        self.root.bind("<Key>", self.handle_language)

    def handle_language(self, event):
        if event.char in ["1", "2"]:
            self.root.unbind("<Key>")
            self.show_account_type()

    def show_account_type(self):
        self.canvas.itemconfig(
            self.text_id,
            text="Select Account Type\n\n1. Savings\n2. Current"
        )
        self.root.bind("<Key>", self.handle_account_type)

    def handle_account_type(self, event):
        if event.char in ["1", "2"]:
            self.root.unbind("<Key>")
            self.show_transaction_menu()

    def show_transaction_menu(self):
        self.canvas.itemconfig(
            self.text_id,
            text="Select Transaction\n\n1. Check Balance\n2. Withdraw\n3. Exit"
        )
        self.root.bind("<Key>", self.handle_transaction)

    def handle_transaction(self, event):
        user = self.current_user

        if event.char == "1":
            self.show_message(f"Your balance is ₹{user['balance']}")

        elif event.char == "2":
            withdraw_amount = 5000
            if user["balance"] >= withdraw_amount:
                user["balance"] -= withdraw_amount
                self.show_message(
                    f"₹{withdraw_amount} withdrawn\nRemaining balance: ₹{user['balance']}"
                )
            else:
                self.show_message("Insufficient balance")

        elif event.char == "3":
            self.show_thank_you()

    def show_message(self, msg):
        self.root.unbind("<Key>")
        self.canvas.itemconfig(self.text_id, text=msg)
        self.root.after(3000, self.show_thank_you)

    def show_thank_you(self):
        self.canvas.itemconfig(
            self.text_id,
            text="Thank you for banking with SBU Bank"
        )
        self.root.after(4000, self.show_insert_card)
