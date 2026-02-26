from ultralytics import YOLO
import cv2
from collections import defaultdict
from sort import Sort  # tracker kutubxonasi, keyin o‘rnatamiz

# 1️⃣ YOLOv8 model
model = YOLO("yolov8n.pt")

# 2️⃣ Video ochish
cap = cv2.VideoCapture("test_video.mp4")

# 3️⃣ SORT tracker init
tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)

# 4️⃣ Track ID larini saqlash
unique_ids = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 5️⃣ YOLO detection
    results = model(frame)
    boxes = results[0].boxes.xyxy.cpu().numpy()  # [x1,y1,x2,y2]
    scores = results[0].boxes.conf.cpu().numpy()

    dets = []
    for box, score in zip(boxes, scores):
        dets.append([box[0], box[1], box[2], box[3], score])
    dets = np.array(dets)

    # 6️⃣ Tracker update
    tracks = tracker.update(dets)

    # 7️⃣ Count unique IDs
    for track in tracks:
        track_id = int(track[4])
        unique_ids.add(track_id)

        # Draw box + ID
        x1, y1, x2, y2 = map(int, track[:4])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f'ID:{track_id}', (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # 8️⃣ Frame count
    cv2.putText(frame, f"Total unique fruits: {len(unique_ids)}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("YOLO + Tracking + Counting", frame)
    if cv2.waitKey(25) & 0xFF in [ord('q'), 27]:
        break

cap.release()
cv2.destroyAllWindows()

print(f"✅ Accurate total fruits detected: {len(unique_ids)}")