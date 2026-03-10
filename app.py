"""
FastAPI Web Application for Sign Language Detection.
Provides real-time camera access, sign language prediction with
bounding boxes, labels, confidence scores, and word building.
"""

import os
import io
import base64
import time
import torch
import cv2
import numpy as np
from fastapi import FastAPI, Request, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn

from dataset_class import NUM_CLASSES, IDX_TO_CLASS, CLASS_TO_IDX
from train import get_model

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CONFIDENCE_THRESHOLD = 0.02
IMG_SIZE = 320

# Initialize FastAPI
app = FastAPI(
    title="Sign Language Detection",
    description="Real-time ASL alphabet detection using Faster R-CNN",
    version="1.0.0"
)

# Static files and templates
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

# Global model
model = None


def load_detection_model():
    """Load the trained Faster R-CNN model."""
    global model
    model_path = os.path.join(MODELS_DIR, "best_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(MODELS_DIR, "final_model.pth")

    if not os.path.exists(model_path):
        print("WARNING: No trained model found! Using pretrained model.")
        model = get_model(NUM_CLASSES, pretrained=True)
    else:
        print(f"Loading model from {model_path}")
        model = get_model(NUM_CLASSES, pretrained=False)
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])

    model.to(DEVICE)
    model.eval()
    print(f"Model loaded on {DEVICE}")


def preprocess_frame(frame, img_size=IMG_SIZE):
    """Preprocess a camera frame for model inference."""
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (img_size, img_size))

    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = (tensor - mean) / std

    return tensor


def run_detection(frame, conf_threshold=CONFIDENCE_THRESHOLD):
    """Run detection on a frame and return results."""
    global model

    h, w = frame.shape[:2]
    tensor = preprocess_frame(frame)

    with torch.inference_mode():
        tensor = tensor.unsqueeze(0).to(DEVICE)
        outputs = model(tensor)

    output = outputs[0]
    boxes = output['boxes'].cpu().numpy()
    scores = output['scores'].cpu().numpy()
    labels = output['labels'].cpu().numpy()

    # Filter by confidence
    mask = scores >= conf_threshold
    boxes = boxes[mask]
    scores = scores[mask]
    labels = labels[mask]

    # If no detections above threshold, take the top prediction anyway
    if len(boxes) == 0 and len(output['scores']) > 0:
        top_idx = output['scores'].cpu().numpy().argmax()
        boxes = output['boxes'].cpu().numpy()[[top_idx]]
        scores = output['scores'].cpu().numpy()[[top_idx]]
        labels = output['labels'].cpu().numpy()[[top_idx]]

    # Scale boxes to original image size
    scale_x = w / IMG_SIZE
    scale_y = h / IMG_SIZE
    if len(boxes) > 0:
        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

    # Limit to top 3 detections to reduce noise
    max_det = min(3, len(boxes))
    results = []
    for i in range(max_det):
        results.append({
            'box': boxes[i].tolist(),
            'score': float(scores[i]),
            'label': IDX_TO_CLASS.get(int(labels[i]), f"cls_{labels[i]}"),
            'label_id': int(labels[i]),
        })

    return results


def draw_detections(frame, detections):
    """Draw bounding boxes, labels, and scores on frame."""
    display = frame.copy()

    # Color palette
    colors = {}
    for det in detections:
        label_id = det['label_id']
        if label_id not in colors:
            hue = (label_id * 15) % 180
            colors[label_id] = cv2.cvtColor(
                np.uint8([[[hue, 255, 200]]]), cv2.COLOR_HSV2BGR
            )[0][0].tolist()

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det['box']]
        label = det['label']
        score = det['score']
        color = colors.get(det['label_id'], (0, 255, 0))

        # Draw box
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        text = f"{label}: {score:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(display, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)

        # Draw text
        cv2.putText(display, text, (x1 + 5, y1 - 5),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return display


# ============ API Routes ============

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    load_detection_model()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Main page with camera access and prediction display."""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "classes": IDX_TO_CLASS,
    })


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict sign language from uploaded image.
    Returns detections with bounding boxes, labels, and scores.
    """
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(
            status_code=400,
            content={"error": "Could not decode image"}
        )

    detections = run_detection(frame)

    # Draw detections and encode result
    annotated = draw_detections(frame, detections)
    _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return JSONResponse(content={
        "detections": detections,
        "annotated_image": f"data:image/jpeg;base64,{img_base64}",
        "predicted_letter": detections[0]['label'] if detections else None,
        "confidence": detections[0]['score'] if detections else 0,
    })


@app.post("/predict_frame")
async def predict_frame(request: Request):
    """
    Predict from a base64-encoded camera frame.
    Used for real-time camera predictions.
    """
    data = await request.json()
    image_data = data.get("image", "")

    if not image_data:
        return JSONResponse(content={"error": "No image data"}, status_code=400)

    # Decode base64 image
    if "base64," in image_data:
        image_data = image_data.split("base64,")[1]

    img_bytes = base64.b64decode(image_data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if frame is None:
        return JSONResponse(content={"error": "Could not decode frame"}, status_code=400)

    detections = run_detection(frame)

    # Draw and encode
    annotated = draw_detections(frame, detections)
    _, buffer = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    return JSONResponse(content={
        "detections": detections,
        "annotated_image": f"data:image/jpeg;base64,{img_base64}",
        "predicted_letter": detections[0]['label'] if detections else None,
        "confidence": detections[0]['score'] if detections else 0,
    })


@app.get("/model_info")
async def model_info():
    """Return model information."""
    return JSONResponse(content={
        "model": "Faster R-CNN ResNet50-FPN",
        "num_classes": NUM_CLASSES,
        "classes": {str(k): v for k, v in IDX_TO_CLASS.items()},
        "device": str(DEVICE),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
    })


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
