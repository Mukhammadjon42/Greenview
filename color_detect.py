import cv2
import numpy as np

# Video ochamiz
cap = cv2.VideoCapture("video_test.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # BGR → HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Qizil olma uchun HSV range
    lower_red1 = np.array([0, 120, 70])
    upper_red1 = np.array([10, 255, 255])

    lower_red2 = np.array([170, 120, 70])
    upper_red2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)

    mask = mask1 + mask2

    # Meva faqat rang ko‘rsatilsin
    result = cv2.bitwise_and(frame, frame, mask=mask)

    # Natijalarni ko‘rsatish
    cv2.imshow("Original", frame)
    cv2.imshow("Red Fruit Mask", result)

    # 'q' bosilsa chiqadi
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()