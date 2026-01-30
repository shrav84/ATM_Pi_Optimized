import tensorflow as tf  # version 1.14
from tensorflow.keras.preprocessing.image import img_to_array
import numpy as np
import cv2
from time import time
import pyttsx3

engine = pyttsx3.init()
voices = engine.getProperty('voices')

# Try selecting a female Indian voice if available
female_voice = None
for v in voices:
    if ("female" in v.name.lower()) or ("zira" in v.name.lower()) or ("heera" in v.name.lower()):
        female_voice = v.id
        break
if female_voice:
    engine.setProperty('voice', female_voice)
engine.setProperty('rate', 165)

def speak(text):
    """Speak a given string aloud."""
    engine.say(text)
    engine.runAndWait()

# ---------------------------------------------
# Model & Camera Setup
# ---------------------------------------------
string_pred_age = [
    '04 - 06 years old', '07 - 08 years old', '09 - 11 years old',
    '12 - 19 years old', '20 - 27 years old', '28 - 35 years old',
    '36 - 45 years old', '46 - 60 years old', '61 - 75 years old'
]

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

interpreter_age = tf.lite.Interpreter(model_path="AgeClass_best_06_02-16-02.tflite")
interpreter_age.allocate_tensors()
input_details_age = interpreter_age.get_input_details()
output_details_age = interpreter_age.get_output_details()

webcam = cv2.VideoCapture(0)
webcam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("System started. Press 'q' to quit.")

last_spoken = None  # to avoid repeating same TTS rapidly

while True:
    font = cv2.FONT_HERSHEY_PLAIN
    time_start = time()
    ret, frame = webcam.read()
    if not ret:
        continue

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.2, minNeighbors=5)

    for x, y, w, h in faces:
        face_crop = frame[y:y+h, x:x+w]
        if face_crop.size == 0:
            continue

        input_im = cv2.resize(face_crop, (224, 224))
        input_im = input_im.astype('float32') / 255.0
        input_im = img_to_array(input_im)
        input_im = np.expand_dims(input_im, axis=0)

        interpreter_age.set_tensor(input_details_age[0]['index'], input_im)
        interpreter_age.invoke()
        output_data_age = interpreter_age.get_tensor(output_details_age[0]['index'])
        index_pred_age = int(np.argmax(output_data_age))
        predicted_age_label = string_pred_age[index_pred_age]

        # Display on frame
        cv2.putText(frame, predicted_age_label, (x, y - 10), font, 1, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)

       
        if index_pred_age <= 2:  # roughly <=19 years old → child
            current_state = "denied"
            message = "Access denied"
        else:
            current_state = "granted"
            message = "Access granted"

        # Speak only if state changed (avoid repeating constantly)
        if current_state != last_spoken:
            print(f"[TTS] {message}")
            speak(message)
            last_spoken = current_state

    fps_text = f"FPS: {round(1.0 / (time() - time_start), 2)}"
    cv2.putText(frame, fps_text, (20, 20), font, 1, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.imshow("Detecting faces...", frame)

    key = cv2.waitKey(1)
    if key == ord('q') or key == ord('Q'):
        webcam.release()
        cv2.destroyAllWindows()
        break
