from keras_facenet import FaceNet
from mtcnn.mtcnn import MTCNN
import cv2
import os
import numpy as np
import csv
import json

# Initialize models
embedder = FaceNet()
detector = MTCNN()

db_path = "CS_2023"

def resize_image(img, max_size=640):
    h, w = img.shape[:2]
    scale = max_size / max(h, w)

    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    return img

def extract_face(img, box):
    x, y, w, h = box
    x, y = abs(x), abs(y)
    face = img[y:y+h, x:x+w]
    face = cv2.resize(face, (160, 160))  # FaceNet input size
    return face

db_embeddings = {}

for fname in os.listdir(db_path):
    img_path = os.path.join(db_path, fname)
    img = cv2.imread(img_path)

    if img is None:
        continue

    img = resize_image(img)  # 🔥 important
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Detect faces
    results = detector.detect_faces(img_rgb)

    if len(results) == 0:
        print(f"No face found in {fname}")
        continue

    # Pick largest face
    largest_face = max(results, key=lambda x: x['box'][2] * x['box'][3])
    face_img = extract_face(img_rgb, largest_face['box'])

    # Get embedding
    face_img = np.expand_dims(face_img, axis=0)
    embedding = embedder.embeddings(face_img)[0]

    name = os.path.splitext(fname)[0]
    db_embeddings[name] = embedding

    print(f"Loaded: {name}")
    print(embedding.tolist())

print("Total embeddings:", len(db_embeddings))

csv_file = "facenet_embed_23.csv"

with open(csv_file, "w", newline="") as f:
     writer = csv.writer(f)
     writer.writerow(["name", "embedding"])

     for name, emb in db_embeddings.items():
         writer.writerow([name, json.dumps(emb.tolist())])
