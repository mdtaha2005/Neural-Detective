from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import io
import os
app = FastAPI()
MODEL_PATH = "./model"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model folder not found at {MODEL_PATH}. Check your file structure!")
processor = AutoImageProcessor.from_pretrained(MODEL_PATH)
model = AutoModelForImageClassification.from_pretrained(
    MODEL_PATH, 
    use_safetensors=True 
)
model.eval()

templates = Jinja2Templates(directory="templates")

#API for the frontend website
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/about", response_class=HTMLResponse)
async def about(request: Request):
    return templates.TemplateResponse("about.html", {"request": request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)[0]

    # Getting Predictions here!!
    labels = model.config.id2label
    top_idx = torch.argmax(probs).item()
    
    prediction = labels[top_idx]
    confidence = float(probs[top_idx])

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4)
    }
