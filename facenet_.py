from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN
import cv2
import os
import numpy as np
import face_recognition
import pandas as pd

import time
import argparse
embedder = FaceNet()
detector = MTCNN()

import json
import csv

t0 =time.time()
known_encodings = {}

print("running facenet", flush=True)

storage = "CS2026_frame_facenet"




batch = "23"

if '23' in batch:
    data_path = "facenet_embed_23.csv"

elif '24' in batch:
    data_path = "facenet_embed_24.csv"

elif '22' in batch:
    data_path = "facenet_embed_22.csv"

db_embeddings = {}

with open(data_path, "r", newline="") as f:
    reader = csv.reader(f)

    for row in reader:
        # Skip empty rows
        if not row:
            continue

        name = row[0]   # key
        if len(row) < 2 or not row[1].strip():
            print("BAD ROW (missing embedding):", row)
            continue

        try:
            emb_list = json.loads(row[1])
        except Exception as e:
            print("BAD JSON ROW:", row)
            raise
        emb_list = json.loads(row[1])     # string → list
        emb = np.array(emb_list, dtype=np.float32)

        db_embeddings[name] = emb


for filename in os.listdir(storage):
    file_path = os.path.join(storage, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)

inference_time_known_enc= {}

count =0



#print("Total faces stored:", len(known_encodings))
#print(known_encodings)

inference_frame = {}
cap_img = '23_b_1.jpeg'
input_img = cv2.imread(cap_img)
rgb_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

tf1 = time.time()
input_faces = detector.detect_faces(rgb_img)
tf2 = time.time()


time_frame_detect = tf2 - tf1

#print("total time for faces dtect: ", time_frame_detect)


attendance = []

count =0

inf_time_frame={}

threshold = 0.9

for face in input_faces:
    x, y, w, h = face['box']

    input_face = rgb_img[y:y + h, x:x + w]

    total_tf = 0

    tf1 = time.time()
    input_embedding = embedder.embeddings([input_face])[0]
    tf2 = time.time()
    compare_faces = {}
    #
    time_frame_detect += tf2 - tf1
    #
    #

    for name,encoding in db_embeddings.items():
        dist = np.linalg.norm(encoding - input_embedding)
        compare_faces[name] = dist
    #
    matched_face= min(compare_faces, key=compare_faces.get)
    attendance.append(matched_face)

    best_distance = compare_faces[matched_face]

    if best_distance < threshold:
        attendance.append(matched_face)


        img_roi_bgr = cv2.cvtColor(input_face, cv2.COLOR_RGB2BGR)

        file_name = f"{matched_face}_{count}.jpg"
        #
        #
        save_path = os.path.join(storage, file_name)
        count += 1
        cv2.imwrite(save_path, img_roi_bgr)





for face in input_faces:
    x, y, w, h = face['box']
    x, y = max(0, x), max(0, y)

    cv2.rectangle(
        rgb_img,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

rgb_img = cv2.resize(rgb_img, (800, 600))


bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
t1 = time.time()
SHOW = True  # set True only when running locally

if SHOW:
    cv2.imshow("Face Attendance", bgr_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

present_facenet =[]

absent = []


if os.path.exists("present_facenet_names.txt"):
    os.remove("present_facenet_names.txt")


if os.path.exists("absent_facenet_names.txt"):
    os.remove("absent_facenet_names.txt")

for present in os.listdir(storage):
    nm = present.split('.')[0].lower()
    present_facenet.append(nm)

with open("present_facenet_names.txt", "w") as f:
    for name in present_facenet:
        f.write(name + "\n")


for actual in db_embeddings.keys():
    nm2 = actual.lower()

    if nm2 not in present_facenet:
        absent.append(nm2)

with open("absent_facenet_names.txt", "w") as f:
    for name in absent:
        f.write(name + "\n")

print(time_frame_detect)





#print(absent)








"""
row1 = []

for name,tm in inference_time_known_enc.items():
    print(name, 'time : ',tm)
    row1.append([name, tm])

df_known = pd.DataFrame(
    row1,
    columns=["Name", "Inference Time (seconds)"]
)

df_known.to_csv("inference_times_known.csv", index=False)

"""

"""
row2=[]

for name,tm in inference_frame.items():
    print(name,tm)
    row2.append([ name, tm])

df_frame = pd.DataFrame(
    row2,
    columns=["Frame","Inference Time (seconds)"]
)

df_frame.to_csv("inference_times_frame_Poster.csv", index=False)

print("time to detect the faces in frame : ", time_frame_detect)
"""