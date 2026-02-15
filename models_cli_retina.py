import cv2
import numpy as np
import os
import time
import argparse
from insightface.app import FaceAnalysis

save_dir = "cli_save_Retina"
os.makedirs(save_dir, exist_ok=True)


for filename in os.listdir(save_dir):
    file_path = os.path.join(save_dir, filename)
    if os.path.isfile(file_path):
        os.remove(file_path)

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


parser = argparse.ArgumentParser(description="Face Recognition Attendance System")
parser.add_argument("frame", type=str, help="Frame image containing multiple persons")
parser.add_argument("db",  type=str, help="database person images")
args = parser.parse_args()

frame_path = args.frame
person_images = args.db


app = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=(640, 640))




db_embeddings = {}

names = []

print("\nLoading database images...")
for imgs in os.listdir(person_images):

    img_path = os.path.join(person_images,imgs)
    img = cv2.imread(img_path)
    if img is None:
        print(f" Could not read {img_path}")
        continue

    faces = app.get(img)
    if len(faces) == 0:
        print(f" No face found in {img_path}")
        continue

    name = os.path.splitext(os.path.basename(imgs))[0]

    names.append(name)

    db_embeddings[name] = faces[0].embedding
    print(f" Loaded: {name}")

if not db_embeddings:
    print(" No valid database images. Exiting.")
    exit()


frame = cv2.imread(frame_path)
if frame is None:
    print(" Could not read frame image")
    exit()

t1 = time.time()
faces = app.get(frame)
t2 = time.time()

print(f"\nFrame inference time: {t2 - t1:.3f}s")
print(f"Faces detected: {len(faces)}")

attendance = []
used_face_indexes = []
count = 0

for face in faces:

    similarities = []

    for name, per_emb in db_embeddings.items():

        sim = cosine_similarity(face.embedding, per_emb)
        similarities.append(sim)

    similarities = np.array(similarities)
    best_index = int(np.argmax(similarities))
    best_score = similarities[best_index]

    name = names[best_index]

    attendance.append((name, float(best_score)))

    detect_face = face.bbox
    x1, y1, x2, y2 = map(int, detect_face)

    person_crop = frame[y1:y2, x1:x2]
    save_path = os.path.join(save_dir, f"{name}_{count}.jpg")
    cv2.imwrite(save_path, person_crop)
    count += 1

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(
        frame,
        f"{name} ({best_score:.2f})",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

    for (x, y) in face.kps:
        cv2.circle(frame, (int(x), int(y)), 2, (0, 0, 255), -1)


frame = cv2.resize(frame, (800, 600))
cv2.imshow("Attendance Result", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()


print("\nAttendance:")
for name, score in attendance:
    print(f"{name} → {score:.3f}")
