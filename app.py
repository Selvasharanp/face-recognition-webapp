# app.py
from flask import Flask, render_template, Response
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image
import os
import csv
from datetime import datetime

app = Flask(__name__)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load models
yolo = YOLO('yolov8n.pt')
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

preprocess = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

# Load known faces
known_embeddings = []
known_names = []
known_dir = 'known_faces'
if os.path.exists(known_dir):
    for fname in os.listdir(known_dir):
        if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
            img = Image.open(os.path.join(known_dir, fname)).convert('RGB')
            tensor = preprocess(img).unsqueeze(0).to(device)
            embedding = facenet(tensor).detach().cpu().numpy()[0]
            known_embeddings.append(embedding)
            known_names.append(os.path.splitext(fname)[0])
            print(f"[INFO] Loaded known face: {fname}")
else:
    print(f"[WARN] known_faces folder not found at {known_dir}")

def match_face(embedding, threshold=0.9):
    if not known_embeddings:
        return "Unknown", None
    distances = np.linalg.norm(np.array(known_embeddings) - embedding, axis=1)
    idx = np.argmin(distances)
    if distances[idx] < threshold:
        return known_names[idx], float(distances[idx])
    return "Unknown", float(distances[idx])

def log_visitor(name):
    now = datetime.now()
    with open("visitors.csv", mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

def generate_frames():
    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        # speed: process every 2nd frame
        if frame_count % 2 == 0:
            results = yolo(frame, conf=0.4, imgsz=320)
            for r in results:
                for box in r.boxes.xyxy.cpu().numpy():
                    x1,y1,x2,y2 = map(int, box)
                    face = frame[y1:y2, x1:x2]
                    if face.size == 0:
                        continue
                    face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                    tensor = preprocess(face_pil).unsqueeze(0).to(device)
                    embedding = facenet(tensor).detach().cpu().numpy()[0]
                    name, dist = match_face(embedding)
                    # Log only known faces
                    if name != "Unknown":
                        log_visitor(name)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    label = f"{name} ({dist:.2f})" if dist else name
                    cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        frame_count += 1
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    if not os.path.exists("visitors.csv"):
        with open("visitors.csv", mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Name","Date","Time"])
    app.run(host="0.0.0.0", port=5000)
