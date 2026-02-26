from ultralytics import YOLO
import cv2

# YOLO model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("video_test.mp4")
total_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    # Meva sonini olish
    frame_count = len(results[0].boxes)  # YOLOv8 boxes
    total_count += frame_count

    # Oynada ko‘rsatish
    cv2.putText(annotated_frame, f"Frame count: {frame_count}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("YOLO Fruit Counting", annotated_frame)

    if cv2.waitKey(25) & 0xFF in [ord('q'), 27]:
        break

cap.release()
cv2.destroyAllWindows()

print(f"Total approximate fruit detections: {total_count}")