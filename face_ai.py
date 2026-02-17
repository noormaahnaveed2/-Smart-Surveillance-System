# face_ai.py
import cv2
import numpy as np
import insightface

# ArcFace model
model = insightface.app.FaceAnalysis(name="buffalo_l")
model.prepare(ctx_id=0, det_size=(640,640))  # ctx_id=0 means GPU; -1 for CPU

suspect_embeddings = {}

def load_suspect(name, image_path):
    img = cv2.imread(image_path)
    faces = model.get(img)

    if len(faces) == 0:
        raise Exception(f"No face found in {image_path}")

    suspect_embeddings[name] = faces[0].embedding
    print(f"{name} loaded successfully")

def find_match(frame, threshold=0.35):
    faces = model.get(frame)
    results = []

    for face in faces:
        matched = False
        for name, emb in suspect_embeddings.items():
            sim = np.dot(face.embedding, emb) / (np.linalg.norm(face.embedding) * np.linalg.norm(emb))
            if sim > threshold:
                results.append((face.bbox.astype(int), name, sim))
                matched = True
        if not matched:
            results.append((face.bbox.astype(int), "Unknown", 0))
    return results
