import cv2
from ultralytics import YOLO


model = YOLO("yolov8n-face.pt")

frame = cv2.imread("23_batch6.jpeg")

results = model(frame)

print("\nDetected Faces:")

for r in results:
    boxes = r.boxes
    for i, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])

        print(f"Face {i}: ({x1},{y1}) → ({x2},{y2}) | Conf={conf:.2f}")

        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

# Resize display
small = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)

cv2.imshow("YOLO Face Detection", small)
cv2.waitKey(0)
cv2.destroyAllWindows()