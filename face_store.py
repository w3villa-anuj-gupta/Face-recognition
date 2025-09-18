from flask import Flask, render_template, Response, request, jsonify
import cv2
import sqlite3
import numpy as np
import insightface
from numpy.linalg import norm

app = Flask(__name__)

# ===============================
# Load InsightFace model
# ===============================
model = insightface.app.FaceAnalysis()
model.prepare(ctx_id=0, det_size=(640, 640))

# ===============================
# Database Setup
# ===============================
def init_db():
    conn = sqlite3.connect("face_db.sqlite")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            embedding BLOB
        )
    """)
    conn.commit()
    conn.close()

init_db()

# ===============================
# Capture Camera Stream
# ===============================
camera = cv2.VideoCapture(2)

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ===============================
# Helper: Get Embedding
# ===============================
def get_embedding(frame):
    faces = model.get(frame)
    if len(faces) == 0:
        return None
    face = faces[0]
    return face.embedding.astype(np.float32)

# ===============================
# Route: Home
# ===============================
@app.route('/')
def index():
    return render_template('index.html')

# ===============================
# Route: Enroll Face
# ===============================
@app.route('/enroll', methods=['POST'])
def enroll():
    name = request.form.get("name")
    success, frame = camera.read()
    if not success:
        return jsonify({"status": "error", "message": "Camera error"})

    embedding = get_embedding(frame)
    if embedding is None:
        return jsonify({"status": "error", "message": "No face detected"})

    # Check if already exists
    conn = sqlite3.connect("face_db.sqlite")
    cur = conn.cursor()
    cur.execute("SELECT name, embedding FROM faces")
    rows = cur.fetchall()

    for row in rows:
        db_name, db_embedding = row
        db_embedding = np.frombuffer(db_embedding, dtype=np.float32)
        sim = np.dot(embedding, db_embedding) / (norm(embedding) * norm(db_embedding))
        if sim > 0.6:  # similarity threshold
            conn.close()
            return jsonify({"status": "exists", "message": f"{db_name} already exists!"})

    # Insert new face
    cur.execute("INSERT OR REPLACE INTO faces (name, embedding) VALUES (?, ?)", 
                (name, embedding.tobytes()))
    conn.commit()
    conn.close()

    return jsonify({"status": "success", "message": f"{name} enrolled successfully!"})

if __name__ == "__main__":
    app.run(debug=True)
