import cv2, os, csv, time


import numpy as np
from deepface import DeepFace
from datetime import datetime
from pillow_heif import register_heif_opener
from PIL import Image

# ----------------------------
# SETTINGS
# ----------------------------
DB_PATH = "face_db"
ATTENDANCE_FILE = "attendance.csv"
FACE_MODEL = "SFace"
SIMILARITY_THRESHOLD = 0.35
FRAME_SKIP = 1
WINDOW_NAME = "Attendance (Blink Once + DeepFace)"

DISPLAY_WIDTH, DISPLAY_HEIGHT = 1280, 720

# Blink/motion params
DIFF_PEAK_THRESHOLD = 14.0
MIN_ROI_SIZE = 12
BLINK_COOLDOWN_SECS = 1.0
DISPLAY_DURATION = 5.0   # seconds to keep name visible
ANTI_SPOOF_TIMEOUT = 3.0 # seconds without motion -> warning

# ----------------------------
# HEIC conversion
# ----------------------------
register_heif_opener()
for file in os.listdir(DB_PATH):
    if file.lower().endswith(".heic"):
        heic_path = os.path.join(DB_PATH, file)
        jpg_path = os.path.splitext(heic_path)[0] + ".jpg"
        try:
            img = Image.open(heic_path)
            img.save(jpg_path, "JPEG")
            print(f"[+] Converted {file} -> {os.path.basename(jpg_path)}")
        except Exception as e:
            print(f"[!] Failed to convert {file}: {e}")

# ----------------------------
# Haar cascade
# ----------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ----------------------------
# Build DB embeddings
# ----------------------------
print("Building embeddings for database...")
db_embeddings, db_names = [], []
for file in os.listdir(DB_PATH):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(DB_PATH, file)
        try:
            img_bgr = cv2.imread(path)
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            emb = DeepFace.represent(img_path=img_rgb, model_name=FACE_MODEL, enforce_detection=False)[0]["embedding"]
            db_embeddings.append(np.array(emb))
            db_names.append(os.path.splitext(file)[0])
        except Exception as e:
            print(f"[!] Failed on {file}: {e}")

if len(db_names) == 0:
    print("[!] No face images found in face_db.")
    exit()

db_embeddings = np.array(db_embeddings)
print(f"[+] Loaded {len(db_names)} embeddings.")

# ----------------------------
# CSV init
# ----------------------------
if not os.path.exists(ATTENDANCE_FILE):
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Time"])

# Keep track
marked_names = set()
motion_state = {}
display_names = {}   # {name: timestamp}
spoof_warnings = {}  # {name: last_warning_time}

# ----------------------------
# Phone detection helper
# ----------------------------
def is_phone_detected(frame, face_box):
    """
    Detects if a phone screen overlaps with the face region.
    """
    x, y, w, h = face_box
    roi = frame[y:y+h, x:x+w]

    if roi.size == 0:
        return False

    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray_roi, 200, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (0.25 * w * h):  # large bright area inside face box
            x2, y2, ww, hh = cv2.boundingRect(cnt)
            aspect_ratio = ww / float(hh)
            if 0.5 < aspect_ratio < 2.5:  # rectangle-ish
                return True
    return False

# ----------------------------
# Camera
# ----------------------------
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("[!] Camera not found.")
    exit()

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, DISPLAY_WIDTH, DISPLAY_HEIGHT)
frame_count, start_time = 0, time.time()

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

print("Press 'q' to quit...")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        frame_count += 1
        current_time = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
        )

        current_faces = {}

        if frame_count % FRAME_SKIP == 0:
            for (x, y, w, h) in faces:
                pad_w = int(0.08 * w)
                pad_h = int(0.06 * h)
                x1 = max(0, x - pad_w)
                y1 = max(0, y - pad_h)
                x2 = min(frame.shape[1], x + w + pad_w)
                y2 = min(frame.shape[0], y + h + pad_h)
                face_crop = frame[y1:y2, x1:x2]
                if face_crop.size == 0:
                    continue
                try:
                    face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                    emb = DeepFace.represent(img_path=face_rgb, model_name=FACE_MODEL, enforce_detection=False)[0]["embedding"]
                    emb = np.array(emb)
                    sims = [cosine_similarity(emb, db_e) for db_e in db_embeddings]
                    best_idx = int(np.argmax(sims))
                    best_score = sims[best_idx]

                    if best_score >= (1 - SIMILARITY_THRESHOLD):
                        name = db_names[best_idx]
                        current_faces[name] = (x1, y1, x2-x1, y2-y1, best_score)
                    else:
                        current_faces["Unknown"] = (x1, y1, x2-x1, y2-y1, best_score)
                except Exception as e:
                    print("[!] Face embedding error:", e)

        # Blink detection + Anti-Spoof + Phone detection
        for name, data in current_faces.items():
            x, y, w, h, score = data
            face_box = (x, y, w, h)

            if name not in db_names:
                continue

            # Phone check
            if is_phone_detected(frame, face_box):
                spoof_warnings[name] = current_time
                print(f"[!] Phone detected for {name}")
                continue  # skip blink marking

            eye_y1 = y + int(0.12 * h)
            eye_y2 = y + int(0.42 * h)
            eye_x1 = x + int(0.12 * w)
            eye_x2 = x + int(0.88 * w)

            if (eye_x2 - eye_x1) < MIN_ROI_SIZE or (eye_y2 - eye_y1) < MIN_ROI_SIZE:
                continue

            roi_gray = gray[eye_y1:eye_y2, eye_x1:eye_x2]
            try:
                roi_resized = cv2.resize(roi_gray, (64, 24))
            except Exception:
                continue

            state = motion_state.get(
                name,
                {"prev_eye": None, "last_blink_time": 0.0, "status": "open", "last_motion_time": current_time}
            )
            prev = state["prev_eye"]

            if prev is None:
                state["prev_eye"] = roi_resized.copy()
                motion_state[name] = state
                continue

            diff = float(np.mean(np.abs(roi_resized.astype(int) - prev.astype(int))))

            blink_detected = False
            motion_recent = False

            if diff >= DIFF_PEAK_THRESHOLD:
                state["last_motion_time"] = current_time
                motion_recent = True
                if state["status"] == "open":
                    state["status"] = "closed"
                elif state["status"] == "closed":
                    state["status"] = "open"
                    blink_detected = True

            # Anti-spoof: no motion for X seconds
            if (current_time - state["last_motion_time"]) > ANTI_SPOOF_TIMEOUT:
                spoof_warnings[name] = current_time
                print(f"[!] Spoof suspected for {name} (no motion)")
                blink_detected = False
                motion_recent = False

            # Only mark attendance if blink detected and motion was recent
            if blink_detected and motion_recent:
                if (current_time - state.get("last_blink_time", 0.0)) >= BLINK_COOLDOWN_SECS:
                    if name not in marked_names and name not in spoof_warnings:
                        marked_names.add(name)
                        with open(ATTENDANCE_FILE, "a", newline="") as f:
                            csv.writer(f).writerow([name, datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
                        print(f"[+] Attendance Marked (Blink): {name}")
                    display_names[name] = current_time
                    state["last_blink_time"] = current_time

            state["prev_eye"] = roi_resized.copy()
            motion_state[name] = state

        # Draw faces
        for name, data in current_faces.items():
            x, y, w, h, score = data
            face_box = (x, y, w, h)

            if name in db_names:
                if is_phone_detected(frame, face_box):
                    color = (0, 0, 255)
                    label = f"{name} - Phone Detected"
                elif name in spoof_warnings and (current_time - spoof_warnings[name]) < 3:
                    color = (0, 0, 255)
                    label = f"{name} - Spoof Suspected"
                elif name in marked_names:
                    color = (0, 200, 0)
                    label = f"{name} - Marked"
                else:
                    color = (0, 255, 255)
                    label = f"{name} - Blink to Mark"
            else:
                color = (0, 0, 200)
                label = "Unknown"

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Display only names marked in last 5 seconds
        y_offset = 60
        cv2.putText(frame, "Recently Marked:", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        for name, mark_time in list(display_names.items()):
            if current_time - mark_time < DISPLAY_DURATION:
                cv2.putText(frame, name, (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                y_offset += 30
            else:
                del display_names[name]

        # FPS counter
        elapsed = max(1e-6, time.time() - start_time)
        fps = frame_count / elapsed
        cv2.putText(frame, f"FPS: {fps:.1f}", (DISPLAY_WIDTH-150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        display_frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
        cv2.imshow(WINDOW_NAME, display_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()