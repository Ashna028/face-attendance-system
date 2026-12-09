"""Face Attendance System — a Flask web app.

Register people with a few photos, then mark attendance by uploading a
photo or taking one with the webcam. The app detects faces, recognises
registered people with OpenCV, and keeps the daily record in SQLite.
"""

import base64
import csv
import io
import os

from flask import (Flask, jsonify, render_template, request,
                   send_file)

import face_engine

app = Flask(__name__, template_folder=".")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB per upload


@app.route("/")
def home():
    return render_template(
        "index.html",
        students=face_engine.list_students(),
        today=face_engine.today_attendance(),
        history=face_engine.attendance_history(),
        stats=face_engine.stats())


@app.route("/api/register", methods=["POST"])
def register():
    name = request.form.get("name", "")
    roll = request.form.get("roll", "")
    photos = [f.read() for f in request.files.getlist("photos")
              if f and f.filename]
    person_id, saved, error = face_engine.register_person(
        name, roll, photos)
    if error:
        return jsonify({"ok": False, "error": error}), 400
    return jsonify({"ok": True, "person_id": person_id,
                    "photos_used": saved,
                    "message": f"{name} registered with {saved} photo(s). "
                               "The recognizer has been retrained."})


@app.route("/api/attendance", methods=["POST"])
def attendance():
    photo = request.files.get("photo")
    if photo is None or not photo.filename:
        return jsonify({"ok": False,
                        "error": "Add a photo first."}), 400
    results, annotated, error = face_engine.mark_attendance(photo.read())
    if error:
        return jsonify({"ok": False, "error": error}), 400
    payload = {"ok": True, "results": results,
               "stats": face_engine.stats()}
    if annotated:
        payload["image"] = ("data:image/jpeg;base64,"
                            + base64.b64encode(annotated).decode())
    return jsonify(payload)


@app.route("/api/train", methods=["POST"])
def train():
    count = face_engine.train_model()
    return jsonify({"ok": True, "people_trained": count})


@app.route("/api/students/<int:person_id>", methods=["DELETE"])
def delete_student(person_id):
    face_engine.delete_person(person_id)
    return jsonify({"ok": True})


@app.route("/api/export")
def export():
    rows = face_engine.attendance_history(limit=10000)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Date", "Name", "Roll Number", "Time", "Confidence"])
    for row in rows:
        writer.writerow([row["date"], row["name"], row["roll"],
                         row["time"], row["confidence"]])
    data = io.BytesIO(buffer.getvalue().encode("utf-8"))
    return send_file(data, mimetype="text/csv",
                     as_attachment=True,
                     download_name="attendance.csv")


if __name__ == "__main__":
    os.makedirs(face_engine.DATA_DIR, exist_ok=True)
    app.run(host="127.0.0.1", port=5000, debug=True)
