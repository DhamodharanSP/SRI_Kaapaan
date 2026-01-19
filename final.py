import cv2
import torch
import pygame
import time
import json
from datetime import datetime
from ultralytics import YOLO
from PIL import Image
from facenet_pytorch import MTCNN
from pymongo import MongoClient
from twilio.rest import Client
import cloudinary
import cloudinary.uploader
import websocket
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- Face Recognition ----------------
from face_recognition import load_known_faces, recognize_faces

# ==================================================
# BASIC CONFIG
# ==================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
CAMERA_NO = 0
CRIMINAL_COOLDOWN = 5
UPLOAD_COOLDOWN = 3

print(f"[INFO] Device: {device}")

# ==================================================
# CAMERA (ROBUST)
# ==================================================
def open_camera():
    for idx in [CAMERA_NO, 1, 2]:
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"[INFO] Camera opened at index {idx}")
            return cap
    raise RuntimeError("No working camera found")

cap = open_camera()

# ==================================================
# WEBSOCKET
# ==================================================
WS_URL = "ws://localhost:5001"

def ws_send(data):
    try:
        ws = websocket.create_connection(WS_URL, timeout=1)
        ws.send(json.dumps(data))
        ws.close()
    except Exception as e:
        print(f"[WS ERROR] {e}")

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
# PRIVACY BLUR + DRAW
# ==================================================
def blur_region(frame, box):
    x1, y1, x2, y2 = map(int, box)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return frame
    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (51, 51), 0)
    return frame

def draw_face_box(frame, box, name, score, violation):
    x1, y1, x2, y2 = map(int, box)
    if name != "Unknown":
        color = (0, 255, 0)
    else:
        color = (0, 165, 255) if violation else (0, 0, 255)

    label = f"{name} ({score:.2f})"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame, label, (x1, y1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
    )

# ==================================================
# WEAPON DRAW (NEW – ADDITIVE)
# ==================================================
def draw_weapon_box(frame, box, label, conf):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(
        frame, f"{label} ({conf:.2f})",
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (0, 0, 0), 2
    )

# ==================================================
# TWILIO
# ==================================================
twilio_client = Client(
    "AC938ee29f4b9a2680ae3d75de3c8f2668",
    "68df2e3b52c3b4e5d1ed422e328ce3a6"
)

def send_whatsapp_message_with_image(image_url, text):
    try:
        twilio_client.messages.create(
            body=text,
            from_="whatsapp:+14155238886",
            to="whatsapp:+919597277150",
            media_url=[image_url]
        )
    except Exception as e:
        print(f"[WhatsApp ERROR] {e}")

# ==================================================
# CLOUDINARY
# ==================================================
cloudinary.config(
    cloud_name="ddg5ao8e7",
    api_key="282649857566918",
    api_secret="jpQvjZaCPHhf29KZE2-UM0NTm4U"
)

last_upload_time = 0

def resize_for_upload(img, max_width=640):
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

def safe_cloudinary_upload(image):
    global last_upload_time
    if time.time() - last_upload_time < UPLOAD_COOLDOWN:
        return None

    image = resize_for_upload(image)
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])

    try:
        res = cloudinary.uploader.upload(
            buf.tobytes(), resource_type="image", timeout=20
        )
        last_upload_time = time.time()
        return res["secure_url"]
    except:
        return None

# ==================================================
# MONGODB
# ==================================================
mongo_client = MongoClient(
    "mongodb+srv://nt03625:mzRewbYxcaNBVX3A@clusterdb.ycdxi.mongodb.net/traffic_violation"
)
db = mongo_client["traffic_violation"]
traffic_collection = db["violations"]
criminal_collection = db["crm_detections"]

# ==================================================
# MODELS
# ==================================================
mtcnn = MTCNN(keep_all=True, device=device)
known_embeddings, known_names = load_known_faces("knownfaces")

yolo_coco = YOLO("yolov8s.pt")
violation_model = YOLO("best (2).pt")

# 🔫 WEAPON MODEL (NEW – ADDITIVE)
weapon_model = YOLO("best_weapon.pt")

# ==================================================
# CLASSES & FILTERS
# ==================================================
class_names = [
    "fire", "no plate", "phone usage", "smoking",
    "stunt riding", "triples", "with helmet", "without helmet"
]

violation_map = {
    "phone usage": "phoneUsage",
    "fire": "fire",
    "no plate": "noPlate",
    "smoking": "smoking",
    "stunt riding": "stuntRiding",
    "triples": "triples",
    "without helmet": "withoutHelmet"
}

last_saved_coords = {}
last_criminal_seen = {}
criminal_store_count = {}

# ==================================================
# MAIN LOOP
# ==================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    alert_required = False
    helmet_detected = False
    face_visible = False
    face_results = []

    # ---------------- FACE DETECTION ----------------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    face_boxes, _, landmarks = mtcnn.detect(pil_img, landmarks=True)

    if face_boxes is not None:
        face_visible = True
        face_results = recognize_faces(
            frame, known_embeddings, known_names, 0.55
        )

    # ---------------- CRIMINAL PIPELINE ----------------
    for name, score, box in face_results:
        if name == "Unknown":
            continue

        if criminal_store_count.get(name, 0) >= 4:
            continue
        if current_time - last_criminal_seen.get(name, 0) < CRIMINAL_COOLDOWN:
            continue

        last_criminal_seen[name] = current_time
        criminal_store_count[name] = criminal_store_count.get(name, 0) + 1
        alert_required = True

        image_url = safe_cloudinary_upload(frame)
        if image_url:
            criminal_collection.insert_one({
                "criminal_name": name,
                "camera_no": CAMERA_NO,
                "imageUrl": image_url,
                "timestamp": datetime.utcnow()
            })

            send_whatsapp_message_with_image(
                image_url, f"🚨 CRIMINAL DETECTED: {name}"
            )

            ws_send({
                "type": "CRIMINAL_DETECTED",
                "name": name,
                "imageUrl": image_url,
                "timestamp": datetime.utcnow().isoformat()
            })

    # ---------------- MOTORCYCLE ----------------
    results_coco = yolo_coco(frame, classes=[3])
    motorcycle_found = any(len(r.boxes) > 0 for r in results_coco)

    violation_counts = {k: 0 for k in violation_map.values()}

    if motorcycle_found:
        results = violation_model(frame)[0]
        for box in results.boxes:
            cls = int(box.cls[0])
            name = class_names[cls]

            if name == "with helmet":
                helmet_detected = True
                continue

            if name in violation_map:
                violation_counts[violation_map[name]] += 1

    if motorcycle_found and face_visible and not helmet_detected:
        violation_counts["withoutHelmet"] += 1

    violation_detected = any(v > 0 for v in violation_counts.values())

    # ==================================================
    # 🔫 WEAPON DETECTION (NEW – ADDITIVE, SAFE)
    # ==================================================
    weapon_results = weapon_model(frame)[0]

    # detect persons using existing YOLO
    person_results = yolo_coco(frame, classes=[0])[0]
    person_boxes = [
        b.xyxy[0].cpu().numpy()
        for b in person_results.boxes
    ]

    for wb in weapon_results.boxes:
        wbox = wb.xyxy[0].cpu().numpy()
        wx = (wbox[0] + wbox[2]) / 2
        wy = (wbox[1] + wbox[3]) / 2

        for pbox in person_boxes:
            if pbox[0] < wx < pbox[2] and pbox[1] < wy < pbox[3]:
                alert_required = True
                draw_weapon_box(
                    frame,
                    wbox,
                    weapon_model.names[int(wb.cls[0])],
                    float(wb.conf[0])
                )
                break

    # ---------------- PRIVACY BLUR ----------------
    for name, score, box in face_results:
        if name == "Unknown" and not violation_detected:
            frame = blur_region(frame, box)

    # ---------------- DRAW FACES ----------------
    for name, score, box in face_results:
        draw_face_box(frame, box, name, score, violation_detected)

    # ---------------- SAVE VIOLATION ----------------
    if violation_detected:
        image_url = safe_cloudinary_upload(frame)
        if image_url:
            traffic_collection.insert_one({
                "imageUrl": image_url,
                **violation_counts,
                "verified": False,
                "analyzedAt": datetime.utcnow()
            })

            ws_send({
                "type": "TRAFFIC_VIOLATION",
                "violations": [k for k, v in violation_counts.items() if v > 0],
                "imageUrl": image_url,
                "timestamp": datetime.utcnow().isoformat()
            })

    start_alert_sound() if (violation_detected or alert_required) else stop_alert_sound()

    cv2.imshow("Smart Traffic Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
stop_alert_sound()
cv2.destroyAllWindows()
