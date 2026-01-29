import cv2
import os
import sys

name = sys.argv[1]

if not os.path.exists("dataset"):
    os.mkdir("dataset")

user_path = f"dataset/{name}"
if not os.path.exists(user_path):
    os.mkdir(user_path)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

count = 0
print("📸 Face registration started for:", name)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.imshow("Register Face (Press C)", frame)
    cv2.setWindowProperty("Register Face (Press C)", cv2.WND_PROP_TOPMOST, 1)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        if len(faces) == 1:
            x, y, w, h = faces[0]
            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (200, 200))
            count += 1
            cv2.imwrite(f"{user_path}/{count}.jpg", face_img)
            print(f"✅ Captured image {count}")

    if key == ord('q') or count >= 20:
        break

cap.release()
cv2.destroyAllWindows()
print("🎉 Face registration completed")
