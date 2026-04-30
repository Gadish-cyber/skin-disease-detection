"""
Configuration module for Skin Disease Detection System
Contains all configurable parameters and settings
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base directories
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
DATASET_DIR = BASE_DIR / "dataset"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Ensure directories exist
for directory in [MODEL_DIR, DATASET_DIR, LOGS_DIR, STATIC_DIR, TEMPLATES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model Configuration
MODEL_NAME = os.getenv("MODEL_NAME", "skin_disease_model")
MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}.h5"
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1.0.0")

# Image Configuration
IMG_SIZE = int(os.getenv("IMG_SIZE", "224"))
IMG_CHANNELS = 3
NORMALIZATION_FACTOR = 255.0

# Training Configuration
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "50"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))
EARLY_STOPPING_PATIENCE = int(os.getenv("EARLY_STOPPING_PATIENCE", "10"))

# Data Augmentation
AUGMENTATION_ENABLED = os.getenv("AUGMENTATION_ENABLED", "true").lower() == "true"
ROTATION_RANGE = float(os.getenv("ROTATION_RANGE", "20"))
ZOOM_RANGE = float(os.getenv("ZOOM_RANGE", "0.2"))
WIDTH_SHIFT_RANGE = float(os.getenv("WIDTH_SHIFT_RANGE", "0.2"))
HEIGHT_SHIFT_RANGE = float(os.getenv("HEIGHT_SHIFT_RANGE", "0.2"))
HORIZONTAL_FLIP = os.getenv("HORIZONTAL_FLIP", "true").lower() == "true"

# Base Model Options: 'EfficientNetB0', 'MobileNetV2', 'ResNet50'
BASE_MODEL = os.getenv("BASE_MODEL", "EfficientNetB0")

# API Configuration
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_DEBUG = os.getenv("API_DEBUG", "false").lower() == "true"

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Class labels (will be updated based on dataset)
DEFAULT_CLASSES = [
    "Actinic Keratosis",
    "Basal Cell Carcinoma", 
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevus",
    "Vascular Lesion"
]

# Confidence threshold
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))
