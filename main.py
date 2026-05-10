from ultralytics import YOLO
import cv2
import easyocr
import pandas as pd
from datetime import datetime
import os

# Load YOLO model
model = YOLO("yolov8n.pt")

# OCR Reader
reader = easyocr.Reader(['en'])

# Webcam
cap = cv2.VideoCapture(0)

# Create screenshots folder
if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

# Load blacklist
blacklist = []

if os.path.exists("blacklist.txt"):
    with open("blacklist.txt", "r") as file:
        blacklist = [line.strip() for line in file]

# Create CSV if not exists
if not os.path.exists("plates.csv"):
    df = pd.DataFrame(columns=["Plate", "Date", "Time", "Status"])
    df.to_csv("plates.csv", index=False)

vehicle_count = 0

print("ANPR System Started...")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    for result in results:

        boxes = result.boxes

        for box in boxes:

            cls = int(box.cls[0])

            # Vehicle classes
            if cls in [2, 3, 5, 7]:

                vehicle_count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                vehicle = frame[y1:y2, x1:x2]

                # OCR
                text = reader.readtext(vehicle)

                plate_number = ""

                for detection in text:
                    plate_number += detection[1] + " "

                plate_number = plate_number.strip()

                if plate_number != "":

                    # Check blacklist
                    status = "NORMAL"

                    if plate_number in blacklist:
                        status = "BLACKLISTED"

                    # Save screenshot
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                    filename = f"screenshots/{plate_number}_{timestamp}.jpg"

                    cv2.imwrite(filename, frame)

                    # Save CSV
                    now = datetime.now()

                    data = {
                        "Plate": [plate_number],
                        "Date": [now.strftime("%Y-%m-%d")],
                        "Time": [now.strftime("%H:%M:%S")],
                        "Status": [status]
                    }

                    df = pd.DataFrame(data)

                    df.to_csv("plates.csv", mode='a', header=False, index=False)

                    # Draw box
                    color = (0,255,0)

                    if status == "BLACKLISTED":
                        color = (0,0,255)

                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

                    cv2.putText(frame,
                                plate_number,
                                (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                color,
                                2)

                    cv2.putText(frame,
                                status,
                                (x1, y2+30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                color,
                                2)

    # Vehicle Count Display
    cv2.putText(frame,
                f"Vehicle Count: {vehicle_count}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,0,0),
                2)

    cv2.imshow("Advanced ANPR System", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindo
