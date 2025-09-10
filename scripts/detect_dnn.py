import cv2
import os
import time
import pandas as pd
import shutil

input_dir = "C:/Users/user/Desktop/facetest/images"
output_dir = "C:/Users/user/Desktop/facetest/outputs/dnn"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir, exist_ok=True)

prototxt = "C:/Users/user/Desktop/facetest/deploy.prototxt"
caffemodel = "C:/Users/user/Desktop/facetest/res10_300x300_ssd_iter_140000.caffemodel"
net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)

results = []
for file in os.listdir(input_dir):
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    path = os.path.join(input_dir, file)
    img = cv2.imread(path)
    if img is None:
        continue
    h, w = img.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    start = time.time()
    detections = net.forward()
    dnn_time = time.time() - start
    dnn_faces = 0
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * [w, h, w, h]
            (x1, y1, x2, y2) = box.astype("int")
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            dnn_faces += 1
    cv2.imwrite(os.path.join(output_dir, file), img)
    results.append([file, dnn_faces, dnn_time])

df = pd.DataFrame(results, columns=["file", "dnn_faces", "dnn_time"])
df.to_csv("C:/Users/user/Desktop/facetest/outputs/dnn_metrics.csv", index=False)
