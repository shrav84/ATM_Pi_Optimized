# -*- coding: utf-8 -*-
"""
Minimal weapon detection code based on your folder structure
"""

import os
import tensorflow as tf
import numpy as np
from PIL import Image

# Paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # weapon_model folder path
PATH_TO_CKPT = os.path.join(BASE_DIR, 'frozen_inference_graph.pb')
PATH_TO_LABELS = os.path.join(BASE_DIR, 'data', 'gun.pbtxt')  # Make sure 'data' folder exists here

NUM_CLASSES = 6

# Load the frozen model
detection_graph = tf.Graph()
with detection_graph.as_default():
    od_graph_def = tf.compat.v1.GraphDef()
    with tf.io.gfile.GFile(PATH_TO_CKPT, 'rb') as fid:
        serialized_graph = fid.read()
        od_graph_def.ParseFromString(serialized_graph)
        tf.import_graph_def(od_graph_def, name='')

# Load label map
from object_detection.utils import label_map_util

label_map = label_map_util.load_labelmap(PATH_TO_LABELS)
categories = label_map_util.convert_label_map_to_categories(label_map, max_num_classes=NUM_CLASSES, use_display_name=True)
category_index = label_map_util.create_category_index(categories)

# Helper function to convert image to numpy array
def load_image_into_numpy_array(image):
    (im_width, im_height) = image.size
    return np.array(image.getdata()).reshape((im_height, im_width, 3)).astype(np.uint8)

# Function to detect weapons in a single image
def is_weapon(image_path, threshold=0.5):
    image = Image.open(image_path)
    image_np = load_image_into_numpy_array(image)
    image_np_expanded = np.expand_dims(image_np, axis=0)

    with detection_graph.as_default():
        with tf.compat.v1.Session(graph=detection_graph) as sess:
            image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
            detection_boxes = detection_graph.get_tensor_by_name('detection_boxes:0')
            detection_scores = detection_graph.get_tensor_by_name('detection_scores:0')
            detection_classes = detection_graph.get_tensor_by_name('detection_classes:0')
            num_detections = detection_graph.get_tensor_by_name('num_detections:0')

            boxes, scores, classes, num = sess.run(
                [detection_boxes, detection_scores, detection_classes, num_detections],
                feed_dict={image_tensor: image_np_expanded}
            )

            # Check if any detected class has a score above the threshold and is a weapon
            for i in range(int(num[0])):
                if scores[0][i] >= threshold:
                    class_id = int(classes[0][i])
                    if class_id in category_index:  # Detected weapon class
                        return True
    return False

# Example usage
image_path = os.path.join(BASE_DIR, 'gun.jpg')
if is_weapon(image_path):
    print("Weapon detected!")
else:
    print("No weapon detected.")
