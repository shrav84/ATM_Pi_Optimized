import cv2

def camera_producer(frame_queue, stop_flag):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible")

    while not stop_flag["stop"]:
        ret, frame = cap.read()
        if ret and not frame_queue.full():
            frame_queue.put(frame)

    cap.release()
