import cv2
import numpy as np
import tensorflow as tf
import json
import pyttsx3
import threading
from tensorflow.keras.preprocessing.image import img_to_array
from time import time

# ==============================
# CONFIGURATION
# ==============================
AGE_MODEL_PATH = "AgeClass_best_06_02-16-02.tflite"
MASK_MODEL_PATH = "best_mask_detector_float32.tflite"
CLASS_INDEX_PATH = "class_indices.json"
FACE_PROTO = "deploy.prototxt"
FACE_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

IMG_SIZE_MASK = (150, 150)
MASK_THRESHOLD = 0.5
AGE_INPUT_SIZE = (224, 224)

AGE_LABELS = [
    '04 - 06 years old', '07 - 08 years old', '09 - 11 years old',
    '12 - 19 years old', '20 - 27 years old', '28 - 35 years old',
    '36 - 45 years old', '46 - 60 years old', '61 - 75 years old'
]

# ==============================
# LOAD MODELS
# ==============================
interpreter_mask = tf.lite.Interpreter(model_path=MASK_MODEL_PATH)
interpreter_mask.allocate_tensors()
input_details_mask = interpreter_mask.get_input_details()
output_details_mask = interpreter_mask.get_output_details()

try:
    with open(CLASS_INDEX_PATH, "r") as f:
        class_indices = json.load(f)
except FileNotFoundError:
    class_indices = {'with_mask': 0, 'without_mask': 1}
mask_index = class_indices.get('with_mask', 0)

interpreter_age = tf.lite.Interpreter(model_path=AGE_MODEL_PATH)
interpreter_age.allocate_tensors()
input_details_age = interpreter_age.get_input_details()
output_details_age = interpreter_age.get_output_details()

faceNet = cv2.dnn.readNet(FACE_PROTO, FACE_MODEL)

# ==============================
# TEXT TO SPEECH (non-blocking)
# ==============================
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)
voices = engine.getProperty('voices')
for v in voices:
    if "female" in v.name.lower() or "zira" in v.id.lower():
        engine.setProperty('voice', v.id)
        break

def speak_async(text):
    threading.Thread(target=lambda: speak(text), daemon=True).start()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ==============================
# FACE DETECTION
# ==============================
def detect_faces_dnn(frame, confidence_threshold=0.5):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                 (104.0, 177.0, 123.0))
    faceNet.setInput(blob)
    detections = faceNet.forward()
    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            faces.append((x1, y1, x2 - x1, y2 - y1))
    return faces

# ==============================
# CAMERA
# ==============================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("[ERROR] Cannot access camera.")
    exit()

print("[INFO] Starting unified detection system (Press 'q' to quit)")

last_state = None
last_change_time = 0
STATE_COOLDOWN = 2  # seconds

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Frame not captured.")
        break

    faces = detect_faces_dnn(frame)
    access_state = "unknown"

    # Rule 1: More than one person → access denied
    if len(faces) > 1:
        access_state = "denied"
        label_text = "Multiple faces detected"
        color = (0, 0, 255)

    elif len(faces) == 1:
        (x, y, w, h) = faces[0]
        face = frame[y:y+h, x:x+w]
        if face.size == 0:
            continue

        # ----- Mask Detection -----
        face_mask = cv2.resize(face, IMG_SIZE_MASK)
        face_mask = img_to_array(face_mask).astype("float32") / 255.0
        face_mask = np.expand_dims(face_mask, axis=0)

        interpreter_mask.set_tensor(input_details_mask[0]['index'], face_mask)
        interpreter_mask.invoke()
        pred_mask = interpreter_mask.get_tensor(output_details_mask[0]['index'])[0][0]

        is_mask = pred_mask > MASK_THRESHOLD if mask_index == 1 else pred_mask < MASK_THRESHOLD

        if is_mask:
            access_state = "denied"
            label_text = "Face Covered"
            color = (0, 0, 255)
        else:
            # ----- Age Detection -----
            input_im = cv2.resize(face, AGE_INPUT_SIZE)
            input_im = input_im.astype('float32') / 255.0
            input_im = np.expand_dims(input_im, axis=0)
            interpreter_age.set_tensor(input_details_age[0]['index'], input_im)
            interpreter_age.invoke()
            output_data_age = interpreter_age.get_tensor(output_details_age[0]['index'])
            index_pred_age = int(np.argmax(output_data_age))
            age_label = AGE_LABELS[index_pred_age]

            # Adult threshold logic
            adult_index = AGE_LABELS.index('12 - 19 years old')
            if index_pred_age >= adult_index:
                access_state = "granted"
                label_text = age_label
                color = (0, 255, 0)
            else:
                access_state = "denied"
                label_text = age_label
                color = (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, label_text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    else:
        access_state = "unknown"
        label_text = "No face detected"
        color = (255, 255, 0)

    cv2.putText(frame, label_text, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Announce only if access state changes
    if access_state != last_state and (time() - last_change_time) > STATE_COOLDOWN:
        if access_state == "granted":
            speak_async("Access granted")
        elif access_state == "denied":
            speak_async("Access denied")
        last_state = access_state
        last_change_time = time()

    cv2.imshow("Unified Detection System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
