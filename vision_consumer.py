import cv2
import numpy as np
import json

# ---------------- MODEL PATHS ----------------
AGE_MODEL_PATH = "AgeClass_best_06_02-16-02.tflite"
MASK_MODEL_PATH = "best_mask_detector_float32.tflite"
CLASS_INDEX_PATH = "class_indices.json"
FACE_PROTO = "deploy.prototxt"
FACE_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

# ---------------- LOAD FACE MODEL ----------------
face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)

def detect_faces(frame, conf_threshold=0.5):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            faces.append(confidence)

    return faces


def vision_consumer(frame_queue, shared_state, lock, stop_flag, _unused=None):
    while not stop_flag["stop"]:
        if frame_queue.empty():
            continue

        frame = frame_queue.get()

        # ---------- FACE DETECTION ----------
        faces = detect_faces(frame)

        with lock:
            shared_state["latest_frame"] = frame
            shared_state["face_count"] = len(faces)

            state = shared_state["system_state"]

        # ---------- STATE-GATED ML ----------
        if state == "IDENTITY_VERIFIED":
            # TODO: mask & age inference here
            pass

        elif state == "SESSION_ACTIVE":
            # TODO: weapon detection here
            pass
