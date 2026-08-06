import os
import cv2
import csv
import numpy as np
from insightface.app import FaceAnalysis

# ================= CONFIG =================
DB_FOLDER = "CS_2023"
OUTPUT_CSV = "CS_2023_emb.csv"

# ================= LOAD MODEL =================
app = FaceAnalysis(name="buffalo_l")  # RetinaFace + ArcFace
app.prepare(ctx_id=0)

# ================= BUILD DATABASE =================
db_embeddings = {}

for fname in os.listdir(DB_FOLDER):

    path = os.path.join(DB_FOLDER, fname)
    img = cv2.imread(path)

    if img is None:
        print(f"❌ Skipping: {fname}")
        continue

    faces = app.get(img)

    if len(faces) == 0:
        print(f"❌ No face detected: {fname}")
        continue

    # take first face (assuming 1 face per image)
    face = faces[0]

    emb = face.embedding
    emb = emb / (np.linalg.norm(emb) + 1e-12)

    name = os.path.splitext(fname)[0]
    db_embeddings[name] = emb

    print(f"✅ Loaded: {name}")

# ================= SAVE CSV =================
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)

    header = ["name"] + [f"e{i}" for i in range(512)]
    writer.writerow(header)

    for name, emb in db_embeddings.items():
        writer.writerow([name] + emb.tolist())

print(f"\n🎉 CSV saved: {OUTPUT_CSV}")