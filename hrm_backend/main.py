import os
import warnings
import logging

# Suppress TensorFlow logging and warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import tensorflow as tf
tf.get_logger().setLevel('ERROR')
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
logging.getLogger('absl').setLevel(logging.ERROR)


import io
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from deepface import DeepFace
from typing import Tuple

app = FastAPI()

# Allow CORS for testing purposes
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directory to store embeddings
EMBEDDINGS_DIR = "embeddings"
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

def save_embedding(user_id: str, embedding: np.ndarray):
    """
    Store multiple embeddings per user in a single .npy file:
    - If the file exists, append the new embedding (row-wise).
    - If it doesn't, create it with shape (1, D).
    """
    path = os.path.join(EMBEDDINGS_DIR, f"{user_id}.npy")
    emb = embedding.astype(np.float32).reshape(1, -1)
    if os.path.exists(path):
        existing = np.load(path)
        if existing.ndim == 1:
            existing = existing.reshape(1, -1)
        stacked = np.vstack([existing, emb])
        np.save(path, stacked)
    else:
        np.save(path, emb)

def load_embeddings() -> dict:
    embeddings = {}
    for fname in os.listdir(EMBEDDINGS_DIR):
        if fname.endswith(".npy"):
            user_id = fname[:-4]
            arr = np.load(os.path.join(EMBEDDINGS_DIR, fname))
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            # Only keep ArcFace 512-D vectors
            if arr.shape[1] == 512:
                embeddings[user_id] = arr.astype(np.float32)
    return embeddings


def find_best_match(query_emb: np.ndarray) -> Tuple[str, float]:
    """
    Find the user with the smallest Euclidean (L2) distance.
    Returns (best_user_id, best_distance). If no users, returns (None, inf).
    """
    embeddings = load_embeddings()
    best_user, best_dist = None, float("inf")
    q = query_emb.astype(np.float32).reshape(1, -1)

    for user_id, emb_mat in embeddings.items():
        # Euclidean distances to all stored embeddings of this user
        # dist(x, y) = ||x - y||_2
        dists = np.linalg.norm(emb_mat - q, axis=1)
        user_best = float(np.min(dists))
        if user_best < best_dist:
            best_dist, best_user = user_best, user_id

    return best_user, best_dist

@app.post("/register")
async def register_face(user_id: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    try:
        # Use ArcFace embeddings
        objs = DeepFace.represent(
            img_path=io.BytesIO(contents),
            model_name="ArcFace"
        )
        embedding = np.array(objs[0]["embedding"], dtype=np.float32)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face processing error: {e}")

    save_embedding(user_id, embedding)
    return JSONResponse({"status": "registered", "user_id": user_id})

@app.post("/match")
async def match_face(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        # Use ArcFace embeddings
        objs = DeepFace.represent(
            img_path=io.BytesIO(contents),
            model_name="ArcFace"
        )
        query_emb = np.array(objs[0]["embedding"], dtype=np.float32)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face processing error: {e}")

    best_user, distance = find_best_match(query_emb)

    # Threshold using Euclidean L2 distance (lower is better)
    threshold = 10.0
    if best_user is not None and distance <= threshold:
        # Note: "confidence" now represents L2 distance (smaller = better)
        return JSONResponse({"matched": True, "user_id": best_user, "confidence": float(distance)})
    else:
        return JSONResponse({"matched": False}, status_code=200)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)