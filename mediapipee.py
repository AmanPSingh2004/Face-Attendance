import cv2
import mediapipe as mp

mp_face = mp.solutions.face_detection
mp_draw = mp.solutions.drawing_utils

# Load image
frame = cv2.imread("23_batch2.jpeg")
h, w, _ = frame.shape

if frame is None:
    print(" Image not loaded. Check file path!")
    exit()

with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.02) as face_detection:

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    print("\nDetected Faces:")

    if results.detections:
        for i, detection in enumerate(results.detections, 1):
            bbox = detection.location_data.relative_bounding_box

            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            print(f"Face {i}:")
            print(f"  Top-left: ({x1}, {y1})")
            print(f"  Bottom-right: ({x2}, {y2})\n")

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    else:
        print("No faces found")

# Resize display
small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

cv2.imshow("Detected Faces", small)
cv2.waitKey(0)
cv2.destroyAllWindows()