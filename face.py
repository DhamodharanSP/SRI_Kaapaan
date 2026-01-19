import cv2
from face_recognition import (
    load_known_faces,
    recognize_faces
)

# 1. Load known faces
KNOWN_FACES_DIR = "knownfaces"

print("[INFO] Loading known faces...")
known_embeddings, known_names = load_known_faces(KNOWN_FACES_DIR)
print(f"[INFO] Loaded {len(known_names)} known faces")

# 2. Start camera
cap = cv2.VideoCapture(0)
print("[INFO] Camera started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 3. Recognize faces in frame
    results = recognize_faces(frame, known_embeddings, known_names)

    # 4. Draw results
    for name, score, box in results:
        x1, y1, x2, y2 = map(int, box)

        color = (0, 0, 255) if name != "Unknown" else (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} ({score:.2f})",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
