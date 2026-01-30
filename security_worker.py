import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
import threading
from tensorflow.keras.preprocessing.image import img_to_array
from time import time


class SecurityWorker:
    def __init__(self):
        # ---------------- CONFIG ----------------
        self.AGE_MODEL_PATH = "AgeClass_best_06_02-16-02.tflite"
        self.MASK_MODEL_PATH = "best_mask_detector_float32.tflite"
        self.FACE_PROTO = "deploy.prototxt"
        self.FACE_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

        self.IMG_SIZE_MASK = (150, 150)
        self.MASK_THRESHOLD = 0.5
        self.AGE_INPUT_SIZE = (224, 224)

        self.AGE_LABELS = [
            '04 - 06 years old', '07 - 08 years old', '09 - 11 years old',
            '12 - 19 years old', '20 - 27 years old', '28 - 35 years old',
            '36 - 45 years old', '46 - 60 years old', '61 - 75 years old'
        ]

        # ---------------- SHARED STATE (UI READS THIS) ----------------
        self.security_state = {
            "session_allowed": False,
            "access_state": "unknown"
        }

        self.latest_frame = None
        self.running = True

        # ---------------- LOAD MODELS ----------------
        self.faceNet = cv2.dnn.readNet(self.FACE_PROTO, self.FACE_MODEL)

        self.interpreter_mask = tf.lite.Interpreter(model_path=self.MASK_MODEL_PATH)
        self.interpreter_mask.allocate_tensors()
        self.mask_in = self.interpreter_mask.get_input_details()
        self.mask_out = self.interpreter_mask.get_output_details()

        self.interpreter_age = tf.lite.Interpreter(model_path=self.AGE_MODEL_PATH)
        self.interpreter_age.allocate_tensors()
        self.age_in = self.interpreter_age.get_input_details()
        self.age_out = self.interpreter_age.get_output_details()

        # ---------------- TTS ----------------
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", 160)

        # ---------------- CAMERA ----------------
        self.cap = cv2.VideoCapture(0)

        self.last_state = None
        self.last_change_time = 0
        self.STATE_COOLDOWN = 2

        # Thread safety
        self.lock = threading.Lock()

    # ---------------- FACE DETECTION ----------------
    def detect_faces(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame, 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.faceNet.setInput(blob)
        detections = self.faceNet.forward()

        faces = []
        for i in range(detections.shape[2]):
            if detections[0, 0, i, 2] > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype("int")
                faces.append((x1, y1, x2 - x1, y2 - y1))
        return faces

    # ---------------- MAIN LOOP ----------------
    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            faces = self.detect_faces(frame)
            state = "unknown"

            if len(faces) > 1:
                state = "denied"

            elif len(faces) == 1:
                x, y, w, h = faces[0]
                face = frame[y:y + h, x:x + w]

                if face.size == 0:
                    continue

                # ---------- MASK CHECK ----------
                fm = cv2.resize(face, self.IMG_SIZE_MASK)
                fm = img_to_array(fm) / 255.0
                fm = np.expand_dims(fm, axis=0)

                self.interpreter_mask.set_tensor(self.mask_in[0]['index'], fm)
                self.interpreter_mask.invoke()
                mask_score = self.interpreter_mask.get_tensor(
                    self.mask_out[0]['index']
                )[0][0]

                if mask_score > self.MASK_THRESHOLD:
                    state = "denied"
                else:
                    # ---------- AGE CHECK ----------
                    fa = cv2.resize(face, self.AGE_INPUT_SIZE) / 255.0
                    fa = np.expand_dims(fa, axis=0)

                    self.interpreter_age.set_tensor(self.age_in[0]['index'], fa)
                    self.interpreter_age.invoke()
                    age_idx = int(
                        np.argmax(
                            self.interpreter_age.get_tensor(self.age_out[0]['index'])
                        )
                    )

                    if age_idx >= self.AGE_LABELS.index('12 - 19 years old'):
                        state = "granted"
                    else:
                        state = "denied"

            # ---------------- UPDATE SHARED STATE ----------------
            with self.lock:
                self.latest_frame = frame
                self.security_state["access_state"] = state
                self.security_state["session_allowed"] = (state == "granted")

            # ---------------- VOICE FEEDBACK ----------------
            if state != self.last_state and (time() - self.last_change_time) > self.STATE_COOLDOWN:
                self.engine.say(
                    "Access granted" if state == "granted" else "Access denied"
                )
                self.engine.runAndWait()
                self.last_state = state
                self.last_change_time = time()

        self.cap.release()

    def stop(self):
        self.running = False
