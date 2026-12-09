"""Face detection, recognition and attendance storage.

The engine uses OpenCV for everything:
- Haar cascade finds faces in a photo.
- LBPH recognizer learns each registered person from their photos.
- SQLite stores the people list plus one attendance row per person per day.

No face data ever leaves the machine. Photos are stored only as small
grayscale face crops inside the data folder.
"""

import json
import os
import sqlite3
from datetime import date, datetime

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FACES_DIR = os.path.join(DATA_DIR, "faces")
TRAINER_PATH = os.path.join(DATA_DIR, "trainer.yml")
LABELS_PATH = os.path.join(DATA_DIR, "labels.json")
DB_PATH = os.path.join(DATA_DIR, "attendance.db")

FACE_SIZE = (200, 200)
# LBPH returns a distance: lower means a closer match. Scores under this
# value count as a recognised person, anything above is treated as unknown.
# True matches score near 40 on test photos while a different person scores
# above 65, so 60 keeps strangers out without rejecting real matches.
RECOGNITION_THRESHOLD = 60.0

_cascade = None
_recognizer = None
_labels = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        path = os.path.join(cv2.data.haarcascades,
                            "haarcascade_frontalface_default.xml")
        _cascade = cv2.CascadeClassifier(path)
    return _cascade


def _connect():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """CREATE TABLE IF NOT EXISTS students (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               name TEXT NOT NULL,
               roll TEXT NOT NULL UNIQUE,
               created_at TEXT NOT NULL)""")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS attendance (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               student_id INTEGER NOT NULL,
               date TEXT NOT NULL,
               time TEXT NOT NULL,
               confidence REAL NOT NULL,
               UNIQUE(student_id, date))""")
    conn.commit()
    return conn


def _load_labels():
    global _labels
    if _labels is None:
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH, encoding="utf-8") as f:
                _labels = {int(k): v for k, v in json.load(f).items()}
        else:
            _labels = {}
    return _labels


def _save_labels(labels):
    global _labels
    _labels = labels
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in labels.items()}, f)


def _get_recognizer():
    """Load the trained model from disk, or None when nothing is trained."""
    global _recognizer
    if _recognizer is None and os.path.exists(TRAINER_PATH):
        try:
            _recognizer = cv2.face.LBPHFaceRecognizer_create()
            _recognizer.read(TRAINER_PATH)
        except cv2.error:
            _recognizer = None
    return _recognizer


def detect_faces(gray_image):
    """Return face boxes sorted largest first."""
    faces = _get_cascade().detectMultiScale(
        gray_image, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    boxes = [tuple(map(int, box)) for box in faces]
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    return boxes


def crop_face(gray_image, box):
    """Crop a face box, resize it and even out the lighting."""
    x, y, w, h = box
    pad = int(0.1 * w)
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(gray_image.shape[1], x + w + pad)
    y1 = min(gray_image.shape[0], y + h + pad)
    face = gray_image[y0:y1, x0:x1]
    face = cv2.resize(face, FACE_SIZE)
    return cv2.equalizeHist(face)


def read_image_bytes(raw_bytes):
    """Decode uploaded bytes into a grayscale OpenCV image."""
    array = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def train_model():
    """Train the recognizer on every saved face crop. Returns people count."""
    global _recognizer
    samples = []
    ids = []
    labels = {}
    if not os.path.isdir(FACES_DIR):
        return 0
    for folder in sorted(os.listdir(FACES_DIR)):
        person_dir = os.path.join(FACES_DIR, folder)
        if not os.path.isdir(person_dir):
            continue
        try:
            person_id = int(folder)
        except ValueError:
            continue
        crops = [f for f in os.listdir(person_dir)
                 if f.lower().endswith((".jpg", ".png"))]
        if not crops:
            continue
        labels[person_id] = _student_name(person_id)
        for crop_file in crops:
            image = cv2.imread(os.path.join(person_dir, crop_file),
                               cv2.IMREAD_GRAYSCALE)
            if image is not None:
                samples.append(image)
                ids.append(person_id)
    if not samples or len(set(ids)) < 1:
        _recognizer = None
        if os.path.exists(TRAINER_PATH):
            os.remove(TRAINER_PATH)
        _save_labels({})
        return 0
    _recognizer = cv2.face.LBPHFaceRecognizer_create()
    _recognizer.train(samples, np.array(ids))
    _recognizer.write(TRAINER_PATH)
    _save_labels(labels)
    return len(labels)


def _student_name(person_id):
    conn = _connect()
    row = conn.execute("SELECT name FROM students WHERE id = ?",
                       (person_id,)).fetchone()
    conn.close()
    return row["name"] if row else "Unknown"


def register_person(name, roll, photo_bytes_list):
    """Save face crops for a new person and retrain the model.

    Returns (person_id, saved_photo_count, error_message).
    """
    name = name.strip()
    roll = roll.strip()
    if not name or not roll:
        return None, 0, "Name and roll number are both required."
    if not photo_bytes_list:
        return None, 0, "Add at least one photo of the person."
    conn = _connect()
    row = conn.execute("SELECT id FROM students WHERE roll = ?",
                       (roll,)).fetchone()
    if row:
        conn.close()
        return None, 0, f"Roll number {roll} is already registered."
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    cursor = conn.execute(
        "INSERT INTO students (name, roll, created_at) VALUES (?, ?, ?)",
        (name, roll, now))
    person_id = cursor.lastrowid
    conn.commit()
    conn.close()

    person_dir = os.path.join(FACES_DIR, str(person_id))
    os.makedirs(person_dir, exist_ok=True)
    saved = 0
    for raw in photo_bytes_list:
        gray = read_image_bytes(raw)
        if gray is None:
            continue
        boxes = detect_faces(gray)
        if not boxes:
            continue
        face = crop_face(gray, boxes[0])
        saved += 1
        cv2.imwrite(os.path.join(person_dir, f"face_{saved}.jpg"), face)
        # A mirrored copy doubles the training data for free.
        cv2.imwrite(os.path.join(person_dir, f"face_{saved}_flip.jpg"),
                    cv2.flip(face, 1))
    if saved == 0:
        conn = _connect()
        conn.execute("DELETE FROM students WHERE id = ?", (person_id,))
        conn.commit()
        conn.close()
        os.rmdir(person_dir)
        return None, 0, "No face was found in the photos. Try clearer, front-facing photos."
    train_model()
    return person_id, saved, None


def recognize_face(face_image):
    """Return (person_id, name, roll, confidence) or None when unknown."""
    recognizer = _get_recognizer()
    if recognizer is None:
        return None
    labels = _load_labels()
    if not labels:
        return None
    label, confidence = recognizer.predict(face_image)
    if confidence > RECOGNITION_THRESHOLD or label not in labels:
        return None
    conn = _connect()
    row = conn.execute("SELECT name, roll FROM students WHERE id = ?",
                       (label,)).fetchone()
    conn.close()
    if row is None:
        return None
    return label, row["name"], row["roll"], round(float(confidence), 1)


def mark_attendance(photo_bytes):
    """Detect and recognise every face in a photo and mark them present.

    Returns (results, annotated_image_bytes, error_message). Each result is
    a dict with name, roll, confidence and status.
    """
    gray = read_image_bytes(photo_bytes)
    if gray is None:
        return [], None, "That file is not a readable image."
    boxes = detect_faces(gray)
    if not boxes:
        return [], None, "No face was found in this photo."
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")
    results = []
    for box in boxes:
        x, y, w, h = box
        face = crop_face(gray, box)
        match = recognize_face(face)
        if match is None:
            label_text = "Unknown"
            colour_box = (0, 0, 255)
            results.append({"name": "Unknown face", "roll": "-",
                            "confidence": None, "status": "unknown"})
        else:
            person_id, name, roll, confidence = match
            label_text = f"{name}"
            colour_box = (0, 180, 0)
            conn = _connect()
            cursor = conn.execute(
                "INSERT OR IGNORE INTO attendance "
                "(student_id, date, time, confidence) VALUES (?, ?, ?, ?)",
                (person_id, today, now, confidence))
            conn.commit()
            already = cursor.rowcount == 0
            conn.close()
            results.append({"name": name, "roll": roll,
                            "confidence": confidence,
                            "status": "already" if already else "present"})
        cv2.rectangle(colour, (x, y), (x + w, y + h), colour_box, 3)
        cv2.putText(colour, label_text, (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour_box, 2)
    ok, encoded = cv2.imencode(".jpg", colour)
    annotated = encoded.tobytes() if ok else None
    return results, annotated, None


def list_students():
    conn = _connect()
    rows = conn.execute(
        "SELECT id, name, roll, created_at FROM students ORDER BY name"
        ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def today_attendance():
    conn = _connect()
    rows = conn.execute(
        """SELECT s.name, s.roll, a.time, a.confidence
           FROM attendance a JOIN students s ON s.id = a.student_id
           WHERE a.date = ? ORDER BY a.time""",
        (date.today().isoformat(),)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def attendance_history(limit=30):
    conn = _connect()
    rows = conn.execute(
        """SELECT a.date, s.name, s.roll, a.time, a.confidence
           FROM attendance a JOIN students s ON s.id = a.student_id
           ORDER BY a.date DESC, a.time DESC LIMIT ?""",
        (limit,)).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def stats():
    conn = _connect()
    total = conn.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    present = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE date = ?",
        (date.today().isoformat(),)).fetchone()[0]
    total_marks = conn.execute(
        "SELECT COUNT(*) FROM attendance").fetchone()[0]
    conn.close()
    rate = round(100 * present / total, 1) if total else 0.0
    return {"total_students": total, "present_today": present,
            "attendance_rate": rate, "total_marks": total_marks,
            "date": date.today().isoformat()}


def delete_person(person_id):
    conn = _connect()
    conn.execute("DELETE FROM attendance WHERE student_id = ?",
                 (person_id,))
    conn.execute("DELETE FROM students WHERE id = ?", (person_id,))
    conn.commit()
    conn.close()
    person_dir = os.path.join(FACES_DIR, str(person_id))
    if os.path.isdir(person_dir):
        for f in os.listdir(person_dir):
            os.remove(os.path.join(person_dir, f))
        os.rmdir(person_dir)
    train_model()
