import cv2
import numpy as np
from insightface.app import FaceAnalysis
import csv
import os
import argparse

# ================= ARGUMENT =================
parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True, help="Path to image")
args = parser.parse_args()

IMAGE_PATH = args.image

# ================= CONFIG =================
THRESHOLD = 0.2
DB_FOLDER = "databases"   # folder where year-wise CSVs stored
SAVE_DIR = "CSFrame_2_retina"

os.makedirs(SAVE_DIR, exist_ok=True)

# ================= LOAD MODEL =================
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0)

# ================= FUNCTIONS =================
def cosine_similarity(a, b):
    return np.dot(a, b)

def load_database(year):
    db = {}
    csv_path = f"CS_{year}_emb.csv"

    if not os.path.exists(csv_path):
        print("Database not found:", csv_path)
        return db

    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        next(reader)

        for row in reader:
            name = row[0]
            emb = np.array(row[1:], dtype=np.float32)
            emb = emb / (np.linalg.norm(emb) + 1e-12)
            db[name] = emb

    return db

year = os.path.basename(IMAGE_PATH).split(".")[0]

db_embeddings = load_database(year)

img = cv2.imread(IMAGE_PATH)

if img is None:
    print("Error reading image")
    exit()

faces = app.get(img)

attendance = []

for face in faces:

    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox

    emb = face.embedding
    emb = emb / (np.linalg.norm(emb) + 1e-12)

    best_name = "Unknown"
    best_score = -1

    for name, db_emb in db_embeddings.items():
        score = cosine_similarity(emb, db_emb)

        if score > best_score:
            best_score = score
            best_name = name

    if best_score > THRESHOLD:
        label = f"{best_name})"
        attendance.append(best_name)
    else:
        label = f"Unknown ({best_score:.2f})"

    # Save cropped face
    face_img = img[y1:y2, x1:x2]
    filename = f"{label}.jpg"
    filepath = os.path.join(SAVE_DIR, filename)
    cv2.imwrite(filepath, face_img)

    # Draw box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

cv2.imwrite(os.path.join(SAVE_DIR, "result.jpg"), img)

print("\nAttendance:")
for name in attendance:
    print(name)