"""
FastAPI application for Skin Disease Detection System
Provides REST API endpoints for model inference
"""

import os
import io
import json
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import numpy as np
from PIL import Image

from config import (
    API_HOST, API_PORT, API_DEBUG, MODEL_PATH, 
    STATIC_DIR, TEMPLATES_DIR, CONFIDENCE_THRESHOLD, MODEL_VERSION
)
from predict import SkinDiseasePredictor, GradCAMVisualizer, create_predictor
from logger_utils import api_logger

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Skin Disease Detection API",
    description="REST API for skin disease classification using deep learning",
    version=MODEL_VERSION,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Mount static files and templates
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# Global predictor instance
predictor: Optional[SkinDiseasePredictor] = None
gradcam_visualizer: Optional[GradCAMVisualizer] = None


class PredictionResponse(BaseModel):
    """Response model for single prediction."""
    predicted_class: str
    predicted_index: int
    confidence: float
    confidence_percentage: str
    is_confident: bool
    all_probabilities: Optional[Dict[str, float]] = None
    timestamp: str
    model_version: str


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]
    total_images: int
    successful_predictions: int
    failed_predictions: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_path: str
    version: str
    timestamp: str


def get_predictor() -> SkinDiseasePredictor:
    """Get or initialize the predictor instance."""
    global predictor
    if predictor is None:
        predictor = create_predictor(
            model_path=str(MODEL_PATH),
            confidence_threshold=CONFIDENCE_THRESHOLD
        )
        # Don't load model here - lazy loading on first request
    return predictor


def get_gradcam_visualizer() -> GradCAMVisualizer:
    """Get or initialize the Grad-CAM visualizer."""
    global gradcam_visualizer
    if gradcam_visualizer is None:
        pred = get_predictor()
        if not pred._model_loaded:
            pred.load_model()
        gradcam_visualizer = GradCAMVisualizer(pred)
    return gradcam_visualizer


@app.on_event("startup")
async def startup_event():
    """Initialize predictor on startup if model exists."""
    api_logger.info("Starting Skin Disease Detection API...")
    
    if Path(MODEL_PATH).exists():
        try:
            global predictor
            predictor = create_predictor(
                model_path=str(MODEL_PATH),
                confidence_threshold=CONFIDENCE_THRESHOLD
            )
            predictor.load_model()
            api_logger.info(f"Model loaded successfully from {MODEL_PATH}")
        except Exception as e:
            api_logger.warning(f"Could not load model on startup: {e}")
            api_logger.info("Model will be loaded on first prediction request")
    else:
        api_logger.warning(f"Model file not found at {MODEL_PATH}")
        api_logger.info("Please train a model first or provide a valid model path")
    
    api_logger.info("API startup complete")


@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def root(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "model_version": MODEL_VERSION,
            "model_loaded": Path(MODEL_PATH).exists()
        }
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    model_loaded = False
    if predictor:
        model_loaded = predictor._model_loaded
    
    return HealthResponse(
        status="healthy",
        model_loaded=model_loaded,
        model_path=str(MODEL_PATH),
        version=MODEL_VERSION,
        timestamp=datetime.now().isoformat()
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict skin disease from image"
)
async def predict_single(image: UploadFile = File(..., description="Image file to analyze")):
    """
    Predict skin disease from a single uploaded image.
    
    - **image**: Image file (JPEG, PNG, BMP supported)
    
    Returns prediction with class and confidence score.
    """
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    allowed_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    file_ext = Path(image.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    try:
        # Read and validate image
        contents = await image.read()
        img = Image.open(io.BytesIO(contents))
        img.verify()  # Verify it's a valid image
        
        # Reopen for processing (verify() loads the image)
        img = Image.open(io.BytesIO(contents))
        
        # Make prediction
        if not predictor._model_loaded:
            predictor.load_model()
        
        result = predictor.predict(img, return_all_probs=True)
        
        api_logger.info(
            f"Prediction: {result['predicted_class']} "
            f"(confidence: {result['confidence']:.4f})"
        )
        
        return PredictionResponse(
            predicted_class=result["predicted_class"],
            predicted_index=result["predicted_index"],
            confidence=result["confidence"],
            confidence_percentage=result["confidence_percentage"],
            is_confident=result["is_confident"],
            all_probabilities=result.get("all_probabilities"),
            timestamp=datetime.now().isoformat(),
            model_version=MODEL_VERSION
        )
        
    except Exception as e:
        api_logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Predict skin disease from multiple images"
)
async def predict_batch(images: List[UploadFile] = File(..., description="Image files to analyze")):
    """
    Predict skin disease from multiple uploaded images.
    
    - **images**: List of image files
    
    Returns predictions for all images.
    """
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if not predictor._model_loaded:
        predictor.load_model()
    
    results = []
    successful = 0
    failed = 0
    
    for image in images:
        try:
            contents = await image.read()
            img = Image.open(io.BytesIO(contents))
            img.verify()
            
            img = Image.open(io.BytesIO(contents))
            result = predictor.predict(img, return_all_probs=False)
            
            results.append(PredictionResponse(
                predicted_class=result["predicted_class"],
                predicted_index=result["predicted_index"],
                confidence=result["confidence"],
                confidence_percentage=result["confidence_percentage"],
                is_confident=result["is_confident"],
                timestamp=datetime.now().isoformat(),
                model_version=MODEL_VERSION
            ))
            successful += 1
            
        except Exception as e:
            api_logger.error(f"Batch prediction error: {str(e)}")
            failed += 1
    
    return BatchPredictionResponse(
        predictions=results,
        total_images=len(images),
        successful_predictions=successful,
        failed_predictions=failed
    )


@app.post(
    "/predict/explain",
    tags=["Prediction", "Explainability"],
    summary="Get prediction with Grad-CAM explanation"
)
async def predict_with_explanation(
    image: UploadFile = File(..., description="Image file to analyze"),
    save_visualization: bool = Form(False, description="Whether to save visualization")
):
    """
    Get prediction with Grad-CAM heatmap visualization.
    
    - **image**: Image file to analyze
    - **save_visualization**: Optionally save the visualization
    
    Returns prediction along with Grad-CAM heatmap data.
    """
    if not predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        contents = await image.read()
        img = Image.open(io.BytesIO(contents))
        img.verify()
        img = Image.open(io.BytesIO(contents))
        
        if not predictor._model_loaded:
            predictor.load_model()
        
        visualizer = get_gradcam_visualizer()
        
        # Generate explanation
        img_array = np.array(img)
        result = visualizer.generate_explanation(img_array)
        
        # Convert overlay to base64 for display
        import base64
        overlay_pil = Image.fromarray(cv2.cvtColor(result["overlay"], cv2.COLOR_BGR2RGB))
        buffer = io.BytesIO()
        overlay_pil.save(buffer, format="PNG")
        overlay_base64 = base64.b64encode(buffer.getvalue()).decode()
        
        return {
            "prediction": {
                "predicted_class": result["prediction"]["predicted_class"],
                "confidence": result["prediction"]["confidence"],
                "confidence_percentage": result["prediction"]["confidence_percentage"]
            },
            "heatmap_available": True,
            "visualization_base64": f"data:image/png;base64,{overlay_base64}",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        api_logger.error(f"Explanation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Explanation generation failed: {str(e)}")


@app.get(
    "/classes",
    tags=["Info"],
    summary="Get list of detectable skin disease classes"
)
async def get_classes():
    """Return list of all detectable skin disease classes."""
    if predictor and predictor._model_loaded:
        return {
            "classes": predictor.class_names,
            "num_classes": len(predictor.class_names)
        }
    else:
        # Return default classes
        from config import DEFAULT_CLASSES
        return {
            "classes": DEFAULT_CLASSES,
            "num_classes": len(DEFAULT_CLASSES),
            "note": "Model not loaded, showing default classes"
        }


@app.get(
    "/model/info",
    tags=["Info"],
    summary="Get model information"
)
async def get_model_info():
    """Return information about the loaded model."""
    metadata_path = Path(MODEL_PATH).parent / "training_metadata.json"
    
    info = {
        "model_path": str(MODEL_PATH),
        "model_exists": Path(MODEL_PATH).exists(),
        "version": MODEL_VERSION
    }
    
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            info["metadata"] = json.load(f)
    
    return info


# Import cv2 here to avoid issues if not needed
try:
    import cv2
except ImportError:
    cv2 = None
    api_logger.warning("OpenCV not available, some features may be limited")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=API_HOST,
        port=API_PORT,
        reload=API_DEBUG
    )
