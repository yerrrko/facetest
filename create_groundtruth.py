import json
import pandas as pd
import os

with open("C:/Users/user/Desktop/facetest/annos.json", "r") as f:
    annos = json.load(f)

results = []
for item in annos:
    img_path = item.get("img_path")
    bboxes = item.get("annotations", {}).get("bbox", [])
    num_faces = len(bboxes)
    filename = os.path.basename(img_path)
    results.append([filename, num_faces])

df = pd.DataFrame(results, columns=["file", "true_faces"])
df.to_csv("C:/Users/user/Desktop/facetest/outputs/groundtruth.csv", index=False)
