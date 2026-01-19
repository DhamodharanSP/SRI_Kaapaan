import cv2
import torch
import pygame
import time
from datetime import datetime
from ultralytics import YOLO
from PIL import Image
from facenet_pytorch import MTCNN

# ---------------- Face Recognition ----------------
from face_recognition import load_known_faces, recognize_faces

# ==================================================
# BASIC CONFIG
# ==================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
CAMERA_NO = 0
print(f"[INFO] Device: {device}")

# ==================================================
# SOUND SETUP
# ==================================================
pygame.mixer.init()
alert_playing = False

def start_alert_sound():
    global alert_playing
    if not alert_playing:
        pygame.mixer.music.load("alert.mp3")
        pygame.mixer.music.play(-1)
        alert_playing = True

def stop_alert_sound():
    global alert_playing
    if alert_playing:
        pygame.mixer.music.stop()
        alert_playing = False

# ==================================================
# BLUR FUNCTION
# ==================================================
def blur_region(frame, box):
    x1, y1, x2, y2 = map(int, box)
    face_roi = frame[y1:y2, x1:x2]
    if face_roi.size == 0:
        return frame
    blurred = cv2.GaussianBlur(face_roi, (51, 51), 0)
    frame[y1:y2, x1:x2] = blurred
    return frame

# ==================================================
# DRAW FUNCTIONS
# ==================================================
def draw_face_box(frame, box, name, score, violation_present):
    x1, y1, x2, y2 = map(int, box)

    if name != "Unknown":
        color = (0, 255, 0)       # Green – Known face
    else:
        color = (0, 255, 255) if violation_present else (0, 0, 255)
        # Yellow if violation, Red if blurred

    label = f"{name} ({score:.2f})"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

def draw_violation_box(frame, box, name, conf):
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Color logic for violations
    if name in ["fire", "stunt riding"]:
        color = (255, 0, 255)    # Purple – Severe
    elif name in ["with helmet", "without helmet"]:
        color = (0, 165, 255)    # Orange – Helmet
    else:
        color = (255, 0, 0)      # Blue – Normal violation

    label = f"{name} ({conf:.2f})"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# ==================================================
# MODELS
# ==================================================
mtcnn = MTCNN(keep_all=True, device=device)
known_embeddings, known_names = load_known_faces("knownfaces")

yolo_coco = YOLO("yolov8s.pt")
violation_model = YOLO("best (2).pt")

# ==================================================
# CLASS DEFINITIONS
# ==================================================
class_names = [
    "fire", "no plate", "phone usage", "smoking",
    "stunt riding", "triples", "with helmet", "without helmet"
]

# ==================================================
# CAMERA
# ==================================================
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    exit("[ERROR] Camera not available")

# ==================================================
# MAIN LOOP
# ==================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    alert_required = False
    violation_present = False
    helmet_detected = False

    # ==================================================
    # MOTORCYCLE DETECTION
    # ==================================================
    results_coco = yolo_coco(frame, classes=[3])
    motorcycle_found = any(len(r.boxes) > 0 for r in results_coco)

    # ==================================================
    # VIOLATION DETECTION
    # ==================================================
    if motorcycle_found:
        results = violation_model(frame)[0]

        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = class_names[cls]

            if name == "with helmet":
                helmet_detected = True

            if name in [
                "phone usage", "smoking", "fire",
                "stunt riding", "triples",
                "no plate", "without helmet"
            ]:
                violation_present = True
                alert_required = True
                draw_violation_box(frame, box, name, conf)

    # Helmet inference
    if motorcycle_found and not helmet_detected:
        violation_present = True
        alert_required = True

    # ==================================================
    # FACE DETECTION + RECOGNITION
    # ==================================================
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    face_boxes, _, _ = mtcnn.detect(pil_img, landmarks=True)

    if face_boxes is not None:
        face_results = recognize_faces(
            frame, known_embeddings, known_names, 0.55
        )

        for name, score, box in face_results:
            if box is None:
                continue

            # Blur only if unknown AND no violation
            if name == "Unknown" and not violation_present:
                frame = blur_region(frame, box)

            draw_face_box(frame, box, name, score, violation_present)

            if name != "Unknown":
                alert_required = True

    # ==================================================
    # ALERT SOUND
    # ==================================================
    if alert_required:
        start_alert_sound()
    else:
        stop_alert_sound()

    # ==================================================
    # DISPLAY
    # ==================================================
    cv2.imshow("Smart Traffic Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==================================================
# CLEANUP
# ==================================================
cap.release()
stop_alert_sound()
cv2.destroyAllWindows()
