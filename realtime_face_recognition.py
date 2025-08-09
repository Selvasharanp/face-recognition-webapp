import cv2
import numpy as np
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
from torchvision import transforms
from PIL import Image
import os

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1) Load YOLOv8 small model for speed
yolo = YOLO('yolov8n.pt')

# 2) Load FaceNet
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Preprocessing for FaceNet
preprocess = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# Load known faces
known_embeddings = []
known_names = []
known_dir = 'known_faces'
for fname in os.listdir(known_dir):
    if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
        path = os.path.join(known_dir, fname)
        img = Image.open(path).convert('RGB')
        tensor = preprocess(img).unsqueeze(0).to(device)
        embedding = facenet(tensor).detach().cpu().numpy()[0]
        known_embeddings.append(embedding)
        known_names.append(os.path.splitext(fname)[0])
        print(f"[INFO] Loaded known face: {fname}")

def match_face(embedding, threshold=0.9):
    if not known_embeddings:
        return "Unknown", None
    distances = np.linalg.norm(np.array(known_embeddings) - embedding, axis=1)
    idx = np.argmin(distances)
    if distances[idx] < threshold:
        return known_names[idx], distances[idx]
    return "Unknown", distances[idx]

# Open webcam with lower resolution
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

if not cap.isOpened():
    print("Error: Webcam not found.")
    exit()

print("[INFO] Starting real-time face recognition. Press 'q' to quit.")

frame_count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Process only every 2nd frame for speed
    if frame_count % 2 == 0:
        results = yolo(frame, conf=0.4, imgsz=320)
        for r in results:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue
                face_pil = Image.fromarray(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
                tensor = preprocess(face_pil).unsqueeze(0).to(device)
                embedding = facenet(tensor).detach().cpu().numpy()[0]
                name, dist = match_face(embedding)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{name} ({dist:.2f})" if dist else name
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    frame_count += 1
    cv2.imshow("Face Recognition (CPU Optimized)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
