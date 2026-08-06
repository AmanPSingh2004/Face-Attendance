from ultralytics import YOLO

model = YOLO("yolov8n-face.pt")  # your face model
model.export(format="tflite")