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
# TWILIO
# ==================================================
twilio_client = Client(
    "AC938ee29f4b9a2680ae3d75de3c8f2668",
    "68df2e3b52c3b4e5d1ed422e328ce3a6"
)

def send_whatsapp_message_with_image(image_url, message_text):
    try:
        twilio_client.messages.create(
            body=message_text,
            from_="whatsapp:+14155238886",
            to="whatsapp:+919597277150",
            media_url=[image_url]
        )
    except Exception as e:
        print(f"[❌ WhatsApp Error] {e}")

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

def safe_cloudinary_upload(image, retries=3):
    global last_upload_time
    if time.time() - last_upload_time < UPLOAD_COOLDOWN:
        return None

    image = resize_for_upload(image)
    _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])

    for i in range(retries):
        try:
            upload = cloudinary.uploader.upload(
                buf.tobytes(), timeout=20, resource_type="image"
            )
            last_upload_time = time.time()
            return upload["secure_url"]
        except Exception as e:
            print(f"[⚠ Cloudinary Retry {i+1}] {e}")
            time.sleep(1)
    return None

# ==================================================
# MONGODB
# ==================================================
mongo_client = MongoClient(
    "mongodb+srv://nt03625:mzRewbYxcaNBVX3A@clusterdb.ycdxi.mongodb.net/traffic_violation?retryWrites=true&w=majority"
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

# ==================================================
# CLASS DEFINITIONS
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

# ==================================================
# DUPLICATE FILTERS
# ==================================================
last_saved_coords = {}
last_criminal_seen = {}

# 🔴 LIMIT: MAX 4 STORES PER CRIMINAL NAME
criminal_store_count = {}

# ==================================================
# CAMERA
# ==================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit("[ERROR] Camera not available")

# ==================================================
# MAIN LOOP
# ==================================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()
    alert_required = False

    face_visible = False
    helmet_detected = False

    # ==================================================
    # FACE DETECTION + CRIMINAL
    # ==================================================
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    face_boxes, _, landmarks = mtcnn.detect(pil_img, landmarks=True)

    if face_boxes is not None:
        face_visible = True
        face_results = recognize_faces(frame, known_embeddings, known_names, 0.55)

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
            if not image_url:
                continue

            criminal_collection.insert_one({
                "criminal_name": name,
                "camera_no": CAMERA_NO,
                "imageUrl": image_url,
                "timestamp": datetime.utcnow()
            })

            # ✅ TERMINAL LOG (ADDED)
            print(
                f"[✅ CRIMINAL STORED] {name} | "
                f"Count: {criminal_store_count[name]}/4 | "
                f"Camera: {CAMERA_NO}"
            )

            send_whatsapp_message_with_image(
                image_url, f"🚨 CRIMINAL DETECTED: {name}"
            )

            ws_send({
                "type": "CRIMINAL_DETECTED",
                "name": name,
                "imageUrl": image_url,
                "timestamp": datetime.utcnow().isoformat()
            })

    # ==================================================
    # MOTORCYCLE DETECTION
    # ==================================================
    results_coco = yolo_coco(frame, classes=[3])
    motorcycle_found = any(len(r.boxes) > 0 for r in results_coco)

    if not motorcycle_found:
        start_alert_sound() if alert_required else stop_alert_sound()
        cv2.imshow("Smart Traffic Violation Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        continue

    # ==================================================
    # TRAFFIC VIOLATION DETECTION
    # ==================================================
    results = violation_model(frame)[0]
    boxes = results.boxes

    violation_counts = {k: 0 for k in violation_map.values()}
    number_plate_coords = None
    plate_image_url = None

    for box in boxes:
        cls = int(box.cls[0])
        name = class_names[cls]
        coords = box.xyxy[0].cpu().numpy().astype(int)

        if name == "with helmet":
            helmet_detected = True
            continue

        if name == "no plate":
            number_plate_coords = coords
            continue

        if name in ["phone usage", "smoking"]:
            valid = False
            if landmarks is not None:
                for lm in landmarks:
                    ex = int((lm[0][0] + lm[1][0]) / 2)
                    ey = int((lm[0][1] + lm[1][1]) / 2)
                    if coords[0] < ex < coords[2] and coords[1] < ey < coords[3]:
                        valid = True
                        break
            if not valid:
                continue

        cx, cy = (coords[0] + coords[2]) // 2, (coords[1] + coords[3]) // 2
        key = (name, cx // 20, cy // 20)

        if current_time - last_saved_coords.get(key, 0) < 3:
            continue

        last_saved_coords[key] = current_time

        if name in violation_map:
            violation_counts[violation_map[name]] += 1

    # ==================================================
    # HELMET ABSENCE INFERENCE
    # ==================================================
    if motorcycle_found and face_visible and not helmet_detected:
        violation_counts["withoutHelmet"] += 1

    violation_detected = any(v > 0 for v in violation_counts.values())

    # ==================================================
    # NUMBER PLATE UPLOAD
    # ==================================================
    if violation_detected and number_plate_coords is not None:
        x1, y1, x2, y2 = number_plate_coords
        plate_crop = frame[y1:y2, x1:x2]
        plate_image_url = safe_cloudinary_upload(plate_crop)

    # ==================================================
    # SAVE TRAFFIC VIOLATION
    # ==================================================
    if violation_detected:
        image_url = safe_cloudinary_upload(frame)
        if image_url:
            traffic_collection.insert_one({
                "imageUrl": image_url,
                "plateImageUrl": plate_image_url,
                **violation_counts,
                "analyzedAt": datetime.utcnow(),
                "verified": False
            })

            ws_send({
                "type": "TRAFFIC_VIOLATION",
                "violations": [k for k, v in violation_counts.items() if v > 0],
                "imageUrl": image_url,
                "timestamp": datetime.utcnow().isoformat()
            })

    # ==================================================
    # ALERT SOUND
    # ==================================================
    start_alert_sound() if (violation_detected or alert_required) else stop_alert_sound()

    cv2.imshow("Smart Traffic Violation Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
stop_alert_sound()
cv2.destroyAllWindows()
