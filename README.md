# Face Attendance System

Mark attendance from a photo instead of calling out names one by one. Register each person once with a few photos. Then upload a group photo or take one with the webcam. The app finds every face, recognises the registered people and marks them present for today.

## What it does

- Registers a person with a name, a roll number and 3 or more photos
- Finds every face in a group photo with OpenCV Haar detection
- Recognises registered people with an LBPH face recognizer trained on their photos
- Marks each recognised person present once per day and skips duplicates
- Flags faces it does not recognise as unknown instead of guessing
- Shows an annotated photo with a green box and name for each recognised face
- Keeps a live dashboard with registered people, present today and an attendance rate ring
- Light clean interface with a face-detection scan-frame design, dark mode toggle and a matching favicon
- Fully responsive layout for desktop and mobile with avatar initials in the records
- Lets you export the full record as a CSV file for a teacher or manager
- Works with an uploaded photo or a live webcam snapshot

## How it works

1. Registration crops each face from the uploaded photos, mirrors it for extra training data and retrains the recognizer
2. Attendance detection runs a Haar cascade over the photo and sorts faces largest first
3. Each face crop is resized to 200 by 200, equalized and passed to the LBPH recognizer
4. A match below the confidence threshold marks that person present in SQLite
5. Faces above the threshold stay unknown, so strangers are never marked present by mistake

## Tech used

- Python
- Flask
- OpenCV (Haar cascade detection plus LBPH recognition)
- NumPy
- SQLite
- HTML, CSS and JavaScript for the front end

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## How to use it

1. Open the **Register a Person** tab and add a name, a roll number and at least 3 clear front-facing photos
2. Repeat for every person in the class or team
3. Open the **Mark Attendance** tab and upload a group photo or take one with the webcam
4. Check the results and the annotated photo, then look at the **Records** tab for today and for history
5. Use **Download CSV** any time you need the record as a spreadsheet

## Project structure

```
app.py                  Flask app with the register, attendance, export and delete routes
face_engine.py          Face detection, LBPH training, recognition and SQLite storage
index.html              The full single-page interface with webcam capture
static/favicon.svg      App icon used as the browser favicon and header logo
requirements.txt        Python dependencies
data/                   Face crops, trained model and attendance database (created on first run)
```

## Privacy note

Face photos and the trained model stay on the machine that runs the app. Nothing is sent to any outside service. Delete a person any time from the Records tab. Their photos and attendance rows go with them.

## Why I built this

Taking attendance by hand wastes class time and paper sheets get lost. A camera plus face recognition does the same job in seconds, keeps a clean digital record and works for classrooms, offices, coaching centres and small teams.
