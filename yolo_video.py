from ultralytics import YOLO
import cv2

# YOLOv8 pretrained model
model = YOLO("yolov8n.pt")  # nano model, tez

# Video ochish
cap = cv2.VideoCapture("video_test.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)  # frame ustida predict

    # Resultni frame ustiga chizish
    annotated_frame = results[0].plot()

    # Natijani oynada ko‘rsatish
    cv2.imshow("YOLO Fruit Detection", annotated_frame)

    # 'q' yoki ESC bilan chiqish
    if cv2.waitKey(25) & 0xFF in [ord('q'), 27]:
        break

cap.release()
cv2.destroyAllWindows()