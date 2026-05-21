import cv2
from deepface import DeepFace
from ultralytics import YOLO
from huggingface_hub import hf_hub_download
from utils import draw_dashboard, EMOTION_COLORS
import time

#downlaoder function for yolov8n face via huggingface
modelpath = hf_hub_download(
    repo_id="arnabdhar/YOLOv8-Face-Detection",
    filename="model.pt",
    local_dir="."
)

#loads face detection model (it downloads it once)
model = YOLO(modelpath)

cap = cv2.VideoCapture(0) #opens camera, cap is an object that represent camera index 0
#cap = cv2.VideoCapture("http://192.168.4.22:4747/video")

if not cap.isOpened():
    print("Camera not found")
    exit()

print("Camera found! Starting feed, Press Q to quit.")

frame_count = 0
analyze_every = 10    # only analyze every 30th frame
last_emotions = {}  # store last known emotions
prev_time = time.time()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to grab frame")
        break

    frame_count += 1

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # running face detection
    results = model(frame, verbose=False)

    # loop to draw bounding boxes around faces
    for result in results:
        for i,box in enumerate(result.boxes):
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])

            if frame_count % analyze_every == 0:
                face_crop = frame[y1:y2, x1:x2] #crop face from frame
                if face_crop.shape[0] < 20 or face_crop.shape[1] < 20:
                    continue

                emotion = "unknown"
                try:
                    analysis = DeepFace.analyze(
                        face_crop,
                        actions=["emotion"],
                        enforce_detection=False,
                        silent=True
                    )
                    last_emotions[i] = analysis[0]["dominant_emotion"]
                except :
                    last_emotions[i] = "unknown"

            emotion = last_emotions.get(i, "unknown")
            #draws bounding box around a face
            cv2.rectangle(frame, (x1,y1), (x2, y2), (0,225,0),2)
            color = EMOTION_COLORS.get(emotion, (128, 128, 128))

            #show confidence score
            label = f"{emotion} ({confidence:.0%})"
            cv2.putText(frame, label, (x1,y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    frame = draw_dashboard(frame, last_emotions, fps)
    # frame display
    cv2.imshow("RoomReadr", frame)
    cv2.setWindowProperty("RoomReadr", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()