import cv2
from retinaface import RetinaFace
import matplotlib.pyplot as plt

# Load image
img_path = "indianCricket.jpg"
img = cv2.imread(img_path)

# Convert BGR → RGB (for display)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Detect faces
detections = RetinaFace.detect_faces(img_path)

# Draw bounding boxes
if isinstance(detections, dict):
    for key in detections:
        identity = detections[key]

        # Bounding box
        x1, y1, x2, y2 = identity["facial_area"]
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Landmarks
        landmarks = identity["landmarks"]
        for point in landmarks.values():
            cv2.circle(img_rgb, (int(point[0]), int(point[1])), 2, (255, 0, 0), -1)

# Show image
plt.imshow(img_rgb)
plt.axis("off")
plt.title("RetinaFace Detection")
plt.show()