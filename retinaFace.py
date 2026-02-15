from retinaface import RetinaFace
import cv2
from insightface.app import FaceAnalysis
import os
import numpy as np
import time

db = "Computer_Batch_2022"



# Image path
img_path = "CSFrame2.jpeg"

# Load image for OpenCV
img = cv2.imread(img_path)
#print(img)
# Detect faces
"""
t1 = time.time()
faces = RetinaFace.detect_faces(img_path)
t2 = time.time()

tm = t2 - t1

print("total time to detect faces : ", tm)
# Loop over detected faces
for face_key in faces:
    identity = faces[face_key]

    facial_area = identity["facial_area"]   # [x1, y1, x2, y2]
    landmarks = identity["landmarks"]

    x1, y1, x2, y2 = facial_area

    # Draw bounding box
    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        5
    )

    # Draw landmarks
    for point in landmarks.values():
        x, y = int(point[0]), int(point[1])
        cv2.circle(img, (x, y), 3, (0, 0, 255), -1)

# Show result
img = cv2.resize(img, (800,600))
cv2.imshow("RetinaFace Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""


def cosine_similarity(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

# Initialize ArcFace (CPU)
app = FaceAnalysis(
    name="buffalo_l",   # ArcFace + RetinaFace model pack
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=0, det_size=(640, 640))

t1 = time.time()
faces = app.get(img)   # detection + embedding
t2 = time.time()

print("Total inference time:", t2 - t1)

inference_known = {}

dir = "CSFrame_retina"

count =0


db_path = "Computer_Batch_2022"
db_embeddings = {}

for img_name in os.listdir(db_path):
    img_path = os.path.join(db_path, img_name)
    img = cv2.imread(img_path)
    if img is None:
        continue

    faces = app.get(img)
    if len(faces) == 0:
        continue

    db_embeddings[img_name] = faces[0].embedding

print("Database loaded:", len(db_embeddings))

img_path = "CS2026_frame.JPG"
img = cv2.imread(img_path)

t1 = time.time()
faces = app.get(img)
t2 = time.time()

print("Frame inference time:", t2 - t1)



def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

save_dir = "CSFrame_2_retina"
os.makedirs(save_dir, exist_ok=True)

attendance = []

for i, face in enumerate(faces):
    emb = face.embedding

    similarities = {
        name: cosine_similarity(emb, db_emb)
        for name, db_emb in db_embeddings.items()
    }

    best_match = max(similarities, key=similarities.get)
    score = similarities[best_match]

    attendance.append((best_match, score))

    x1, y1, x2, y2 = map(int, face.bbox)
    roi = img[y1:y2, x1:x2]

    cv2.imwrite(
        os.path.join(save_dir, f"{best_match}_{i}.jpg"),
        roi
    )



for i, face in enumerate(faces):
    x1, y1, x2, y2 = map(int, face.bbox)

    # Draw bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)

    # Draw landmarks
    for (x, y) in face.kps:
        cv2.circle(img, (int(x), int(y)), 2, (0,0,255), -1)

    embedding = face.embedding
    #print(f"Face {i} embedding shape:", embedding.shape)

img = cv2.resize(img, (800, 600))
cv2.imshow("ArcFace + RetinaFace", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
