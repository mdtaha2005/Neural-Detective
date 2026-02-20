from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import io
import os

app = FastAPI()

# Point to your local 'model' folder
MODEL_PATH = "./model"

# Logic to check if model exists locally before loading
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model folder not found at {MODEL_PATH}. Check your file structure!")

# Load model and processor with safetensors support
# We use use_safetensors=True to be explicit for your 320MB file
processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_PATH, 
    use_safetensors=True 
)
model.eval()

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    return templates.TemplateResponse("about.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image bytes
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    # Process and Predict
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        # Apply softmax to get probabilities
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]

    # Get the top prediction
    labels = model.config.id2label
    top_idx = torch.argmax(probs).item()
    
    prediction = labels[top_idx]
    confidence = float(probs[top_idx])

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4)
    }
