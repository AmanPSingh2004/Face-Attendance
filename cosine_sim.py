from ultralytics import YOLO
import cv2

# Load face model
model = YOLO("yolov8n-face.pt")

# Read image
img = cv2.imread("image.jpg")

# Run detection
results = model(img)

# Loop through detections
for box in results[0].boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])   # bounding box
    conf = float(box.conf[0])                # confidence

    # Draw rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Put confidence text
    label = f"{conf:.2f}"
    cv2.putText(img, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

# Show result
cv2.imshow("Face Detection (Bounding Boxes)", img)
cv2.waitKey(0)
cv2.destroyAllWindows()