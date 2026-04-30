# Skin Disease Detection System

A production-ready, end-to-end AI system for skin disease classification using deep learning.

## 🌟 Features

- **Transfer Learning**: Uses EfficientNetB0, MobileNetV2, or ResNet50 pretrained on ImageNet
- **Data Augmentation**: Built-in augmentation for better generalization
- **Two-Phase Training**: Head training followed by fine-tuning
- **REST API**: FastAPI-based inference endpoint
- **Web Interface**: Modern, responsive UI for image upload and prediction
- **Grad-CAM Visualization**: Explainable AI with heatmap overlays
- **Docker Support**: Containerized deployment ready
- **Comprehensive Logging**: Training and API logs
- **Model Versioning**: Support for multiple model versions

## 📁 Project Structure

```
project/
├── app.py                 # FastAPI application
├── train.py               # Training script
├── predict.py             # Prediction module
├── config.py              # Configuration settings
├── data_preprocessing.py  # Data loading and augmentation
├── model_builder.py       # Model architecture builder
├── logger_utils.py        # Logging utilities
├── requirements.txt       # Python dependencies
├── Dockerfile             # Docker configuration
├── .env.example           # Environment variables template
├── model/                 # Saved models directory
├── dataset/               # Dataset directory
│   ├── train/
│   └── validation/
├── static/                # Static files
├── templates/             # HTML templates
│   └── index.html
└── logs/                  # Log files
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd /workspace

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Dataset

Organize your dataset in the following structure:

```
dataset/
├── train/
│   ├── class_1/
│   │   ├── image1.jpg
│   │   └── image2.jpg
│   ├── class_2/
│   └── ...
└── validation/
    ├── class_1/
    └── ...
```

Supported classes (example):
- Actinic Keratosis
- Basal Cell Carcinoma
- Benign Keratosis
- Dermatofibroma
- Melanoma
- Melanocytic Nevus
- Vascular Lesion

### 3. Train the Model

```bash
# Basic training with default settings
python train.py

# Custom training parameters
python train.py \
    --dataset ./dataset \
    --model-path ./model/skin_disease_model.h5 \
    --epochs 50 \
    --batch-size 32 \
    --img-size 224 \
    --base-model EfficientNetB0 \
    --patience 10
```

Training options:
- `--dataset`: Path to dataset directory
- `--model-path`: Output path for trained model
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size (default: 32)
- `--img-size`: Input image size (default: 224)
- `--base-model`: Base model [EfficientNetB0, MobileNetV2, ResNet50]
- `--patience`: Early stopping patience (default: 10)
- `--no-fine-tuning`: Skip fine-tuning phase

### 4. Run the API

```bash
# Start the API server
python app.py

# Or with uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- Web Interface: http://localhost:8000
- API Docs: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 📡 API Endpoints

### POST /predict
Upload an image for prediction.

```bash
curl -X POST "http://localhost:8000/predict" \
    -H "accept: application/json" \
    -H "Content-Type: multipart/form-data" \
    -F "image=@path/to/image.jpg"
```

Response:
```json
{
    "predicted_class": "Melanocytic Nevus",
    "predicted_index": 5,
    "confidence": 0.9523,
    "confidence_percentage": "95.23%",
    "is_confident": true,
    "all_probabilities": {
        "Actinic Keratosis": 0.01,
        "Basal Cell Carcinoma": 0.02,
        "Benign Keratosis": 0.01,
        "Dermatofibroma": 0.005,
        "Melanoma": 0.003,
        "Melanocytic Nevus": 0.952,
        "Vascular Lesion": 0.001
    },
    "timestamp": "2024-01-15T10:30:00",
    "model_version": "v1.0.0"
}
```

### POST /predict/batch
Upload multiple images for batch prediction.

```bash
curl -X POST "http://localhost:8000/predict/batch" \
    -F "images=@image1.jpg" \
    -F "images=@image2.jpg"
```

### POST /predict/explain
Get prediction with Grad-CAM visualization.

```bash
curl -X POST "http://localhost:8000/predict/explain" \
    -F "image=@path/to/image.jpg" \
    -F "save_visualization=false"
```

### GET /health
Check API health status.

```bash
curl http://localhost:8000/health
```

### GET /classes
Get list of detectable classes.

```bash
curl http://localhost:8000/classes
```

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t skin-disease-detection:latest .
```

### Run Docker Container

```bash
docker run -d \
    -p 8000:8000 \
    -v $(pwd)/model:/app/model \
    -v $(pwd)/logs:/app/logs \
    --name skin-disease-api \
    skin-disease-detection:latest
```

### Using Docker Compose

```bash
docker-compose up -d
```

## ⚙️ Configuration

Environment variables (create `.env` file):

```env
# Model Configuration
MODEL_NAME=skin_disease_model
MODEL_VERSION=v1.0.0

# Image Configuration
IMG_SIZE=224

# Training Configuration
BATCH_SIZE=32
EPOCHS=50
LEARNING_RATE=0.001
EARLY_STOPPING_PATIENCE=10

# Data Augmentation
AUGMENTATION_ENABLED=true
ROTATION_RANGE=20
ZOOM_RANGE=0.2
HORIZONTAL_FLIP=true

# Base Model: EfficientNetB0, MobileNetV2, ResNet50
BASE_MODEL=EfficientNetB0

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_DEBUG=false

# Logging
LOG_LEVEL=INFO
```

## 📊 Model Architecture

The model uses transfer learning with the following structure:

1. **Base Model**: EfficientNetB0 (pretrained on ImageNet)
   - Frozen initially for feature extraction
   - Top 20 layers unfrozen for fine-tuning

2. **Custom Classification Head**:
   - Batch Normalization
   - Dense(256) + ReLU
   - Batch Normalization
   - Dropout(0.5)
   - Dense(128) + ReLU
   - Batch Normalization
   - Dropout(0.25)
   - Dense(num_classes) + Softmax

3. **Training Strategy**:
   - Phase 1: Train classification head (frozen base)
   - Phase 2: Fine-tune top layers of base model
   - Early stopping with best weight restoration
   - Learning rate reduction on plateau

## 📈 Training Outputs

After training, the following files are generated:

- `model/skin_disease_model.h5` - Trained model
- `model/training_metadata.json` - Training configuration and metrics
- `model/training_history_phase1.png` - Phase 1 training plots
- `model/training_history_phase2.png` - Phase 2 training plots
- `model/confusion_matrix.png` - Confusion matrix visualization
- `model/training_logs/training_history.csv` - Detailed training history
- `logs/training.log` - Training log file

## 🔍 Grad-CAM Explainability

The system includes Grad-CAM visualization to show which regions of the image influenced the prediction most. This helps dermatologists understand the model's decision-making process.

Use the `/predict/explain` endpoint to get predictions with heatmaps.

## 🧪 Testing

### Test with sample image:

```bash
# Using curl
curl -X POST "http://localhost:8000/predict" \
    -H "Content-Type: multipart/form-data" \
    -F "image=@test_image.jpg"

# Using Python
python -c "
from predict import predict_image
result = predict_image('path/to/image.jpg')
print(f'Prediction: {result[\"predicted_class\"]}')
print(f'Confidence: {result[\"confidence_percentage\"]}')
"
```

## 📝 License

This project is for educational and research purposes. Not intended for clinical use without proper validation and regulatory approval.

## ⚠️ Disclaimer

This system is designed for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of qualified healthcare providers with any questions regarding medical conditions.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues and pull requests.

## 📧 Support

For questions and support, please open an issue on the repository.
