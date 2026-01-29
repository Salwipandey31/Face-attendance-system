import cv2
import os
import numpy as np
import pandas as pd
from datetime import datetime
import time

# ---------------- TRAIN MODEL ----------------
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces, labels = [], []
label_map = {}
label_id = 0

for user in os.listdir("dataset"):
    label_map[label_id] = user
    for img in os.listdir(f"dataset/{user}"):
        face = cv2.imread(f"dataset/{user}/{img}", cv2.IMREAD_GRAYSCALE)
        faces.append(face)
        labels.append(label_id)
    label_id += 1

recognizer.train(faces, np.array(labels))

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

previous_face = None
motion_counter = 0
attendance_done = False
recognized_name = ""

# ---------------- ATTENDANCE ----------------
def mark_attendance(name):
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time_now = now.strftime("%H:%M:%S")

    if not os.path.exists("attendance.csv"):
        df = pd.DataFrame(columns=["Name", "Date", "Punch In", "Punch Out"])
        df.to_csv("attendance.csv", index=False)

    df = pd.read_csv("attendance.csv")

    for col in ["Punch In", "Punch Out"]:
        if col not in df.columns:
            df[col] = ""

    today = df[(df["Name"] == name) & (df["Date"] == date)]

    if today.empty:
        df.loc[len(df)] = [name, date, time_now, ""]
    else:
        idx = today.index[0]
        if df.loc[idx, "Punch Out"] == "":
            df.loc[idx, "Punch Out"] = time_now

    df.to_csv("attendance.csv", index=False)

print("🎥 Attendance started")

# ---------------- CAMERA LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        face_img = gray[y:y+h, x:x+w]
        face_img = cv2.resize(face_img, (200, 200))

        if previous_face is not None:
            diff = cv2.absdiff(previous_face, face_img)
            if diff.mean() > 2:
                motion_counter += 1
        previous_face = face_img

        label, confidence = recognizer.predict(face_img)

        if motion_counter >= 5 and confidence < 70:
            recognized_name = label_map[label]
            mark_attendance(recognized_name)
            attendance_done = True

            # Show name on camera
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(
                frame,
                f"{recognized_name} - Attendance Marked",
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,0),
                2
            )

            cv2.imshow("Attendance System", frame)
            cv2.setWindowProperty("Attendance System", cv2.WND_PROP_TOPMOST, 1)

            cv2.waitKey(1)

            # ⏱ Pause so user sees name
            time.sleep(1.5)
            break

    cv2.imshow("Attendance System", frame)

    if attendance_done:
        break

cap.release()
cv2.destroyAllWindows()

# Signal Flask
with open("attendance_status.txt", "w") as f:
    f.write("success")
