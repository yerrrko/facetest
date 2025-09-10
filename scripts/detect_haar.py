import cv2
import os
import time
import pandas as pd
import shutil

input_dir = "C:/Users/user/Desktop/facetest/images"
output_dir = "C:/Users/user/Desktop/facetest/outputs/haar"
if os.path.exists(output_dir):
    shutil.rmtree(output_dir)
os.makedirs(output_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

results = []
for file in os.listdir(input_dir):
    if not file.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    path = os.path.join(input_dir, file)
    img = cv2.imread(path)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    start = time.time()
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    haar_time = time.time() - start
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(output_dir, file), img)
    results.append([file, len(faces), haar_time])

df = pd.DataFrame(results, columns=["file", "haar_faces", "haar_time"])
df.to_csv("C:/Users/user/Desktop/facetest/outputs/haar_metrics.csv", index=False)
