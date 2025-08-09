import torch
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())

import ultralytics
print("Ultralytics YOLOv8:", ultralytics.__version__)

from facenet_pytorch import InceptionResnetV1
print("FaceNet imported successfully")

import cv2
print("OpenCV:", cv2.__version__)

import flask
print("Flask:", flask.__version__)

try:
    import dlib
    print("dlib:", dlib.__version__)
except ImportError:
    print("dlib not installed (optional)")
