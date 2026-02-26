from ultralytics import YOLO
import cv2

# Pretrained YOLOv8 model
model = YOLO("yolov8n.pt")  # nano model (tez)

# Rasmni yuklash
img_path = "apple1.jpg"
results = model(img_path)

# Natijani oynada ko‘rsatish
for result in results:
    result.show()