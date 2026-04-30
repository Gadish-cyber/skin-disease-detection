"""
Prediction module for Skin Disease Detection System
Handles image preprocessing and model inference
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from PIL import Image
import cv2
import tensorflow as tf
from tensorflow import keras

from config import (
    MODEL_PATH, IMG_SIZE, NORMALIZATION_FACTOR, 
    CONFIDENCE_THRESHOLD, DEFAULT_CLASSES
)
from logger_utils import predict_logger


class SkinDiseasePredictor:
    """
    Handles loading models and making predictions on skin disease images.
    Supports single and batch predictions with confidence scores.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        img_size: int = IMG_SIZE,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        class_names: Optional[List[str]] = None
    ):
        self.model_path = model_path or str(MODEL_PATH)
        self.img_size = img_size
        self.confidence_threshold = confidence_threshold
        self.class_names = class_names
        self.model: Optional[keras.Model] = None
        self._model_loaded = False
        
    def load_model(self, model_path: Optional[str] = None) -> None:
        """
        Load the trained model.
        
        Args:
            model_path: Optional path to model file
        """
        path = model_path or self.model_path
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        
        predict_logger.info(f"Loading model from: {path}")
        self.model = keras.models.load_model(path)
        self._model_loaded = True
        
        # Try to load class names from metadata
        metadata_path = Path(path).parent / "training_metadata.json"
        if metadata_path.exists():
            import json
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                self.class_names = metadata.get("class_names", DEFAULT_CLASSES)
                predict_logger.info(f"Loaded class names from metadata: {self.class_names}")
        else:
            self.class_names = self.class_names or DEFAULT_CLASSES
            predict_logger.warning("No metadata found, using default class names")
        
        predict_logger.info(f"Model loaded successfully. Classes: {len(self.class_names)}")
    
    def _preprocess_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Preprocess a single image for prediction.
        
        Args:
            image: Image path, numpy array, or PIL Image
            
        Returns:
            Preprocessed image tensor
        """
        # Load image based on type
        if isinstance(image, (str, Path)):
            img = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 2:  # Grayscale
                img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
            else:
                img = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            img = image.convert('RGB')
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
        
        # Resize image
        img = img.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
        
        # Convert to numpy array and normalize
        img_array = np.array(img, dtype=np.float32) / NORMALIZATION_FACTOR
        
        # Add batch dimension
        if len(img_array.shape) == 3:
            img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def preprocess_image_for_gradcam(
        self, 
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess image and return both original and preprocessed versions.
        Used for Grad-CAM visualization.
        
        Returns:
            Tuple of (original_image_array, preprocessed_tensor)
        """
        # Load and resize original image for display
        if isinstance(image, (str, Path)):
            img_original = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                img_original = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
            else:
                img_original = Image.fromarray(image)
        else:
            img_original = image.convert('RGB')
        
        # Keep original for visualization
        original_array = np.array(img_original)
        
        # Preprocess for model
        processed = self._preprocess_image(img_original)
        
        return original_array, processed
    
    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        return_all_probs: bool = True
    ) -> Dict:
        """
        Make a prediction on a single image.
        
        Args:
            image: Input image
            return_all_probs: Whether to return all class probabilities
            
        Returns:
            Dictionary containing prediction results
        """
        if not self._model_loaded:
            self.load_model()
        
        try:
            # Preprocess image
            img_tensor = self._preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(img_tensor, verbose=0)
            
            # Get predicted class and confidence
            predicted_idx = np.argmax(predictions[0])
            confidence = float(np.max(predictions[0]))
            predicted_class = self.class_names[predicted_idx]
            
            # Build result
            result = {
                "predicted_class": predicted_class,
                "predicted_index": int(predicted_idx),
                "confidence": confidence,
                "confidence_percentage": f"{confidence * 100:.2f}%",
                "is_confident": confidence >= self.confidence_threshold
            }
            
            if return_all_probs:
                result["all_probabilities"] = {
                    self.class_names[i]: float(prob)
                    for i, prob in enumerate(predictions[0])
                }
            
            predict_logger.info(
                f"Prediction: {predicted_class} (confidence: {confidence:.4f})"
            )
            
            return result
            
        except Exception as e:
            predict_logger.error(f"Prediction error: {str(e)}")
            raise
    
    def predict_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        return_all_probs: bool = False
    ) -> List[Dict]:
        """
        Make predictions on multiple images.
        
        Args:
            images: List of input images
            return_all_probs: Whether to return all class probabilities
            
        Returns:
            List of prediction dictionaries
        """
        if not self._model_loaded:
            self.load_model()
        
        results = []
        
        for i, image in enumerate(images):
            try:
                result = self.predict(image, return_all_probs=return_all_probs)
                result["image_index"] = i
                results.append(result)
            except Exception as e:
                predict_logger.error(f"Error processing image {i}: {str(e)}")
                results.append({
                    "image_index": i,
                    "error": str(e)
                })
        
        return results
    
    def get_top_predictions(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        top_k: int = 3
    ) -> List[Dict]:
        """
        Get top-k predictions for an image.
        
        Args:
            image: Input image
            top_k: Number of top predictions to return
            
        Returns:
            List of top-k predictions with class and confidence
        """
        if not self._model_loaded:
            self.load_model()
        
        img_tensor = self._preprocess_image(image)
        predictions = self.model.predict(img_tensor, verbose=0)[0]
        
        # Get indices of top-k predictions
        top_indices = np.argsort(predictions)[::-1][:top_k]
        
        top_predictions = []
        for idx in top_indices:
            top_predictions.append({
                "class": self.class_names[idx],
                "index": int(idx),
                "confidence": float(predictions[idx]),
                "confidence_percentage": f"{predictions[idx] * 100:.2f}%"
            })
        
        return top_predictions


class GradCAMVisualizer:
    """
    Generate Grad-CAM visualizations for model explainability.
    """
    
    def __init__(self, predictor: SkinDiseasePredictor):
        self.predictor = predictor
        self.model = predictor.model
        
    def make_gradcam_heatmap(
        self,
        image: Union[str, Path, np.ndarray],
        last_conv_layer_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image: Input image
            last_conv_layer_name: Name of last convolutional layer (auto-detected if None)
            
        Returns:
            Heatmap as numpy array
        """
        if not self.predictor._model_loaded:
            self.predictor.load_model()
        
        # Find last conv layer if not specified
        if last_conv_layer_name is None:
            for layer in reversed(self.model.layers):
                if len(layer.output_shape) == 4:  # Conv layer
                    last_conv_layer_name = layer.name
                    break
        
        if last_conv_layer_name is None:
            raise ValueError("Could not find convolutional layer for Grad-CAM")
        
        # Get original and processed images
        original_img, img_tensor = self.predictor.preprocess_image_for_gradcam(image)
        
        # Create model that outputs last conv layer and predictions
        grad_model = keras.models.Model(
            [self.model.inputs],
            [self.model.get_layer(last_conv_layer_name).output, self.model.output]
        )
        
        with tf.GradientTape() as tape:
            inputs = tf.cast(img_tensor, tf.float32)
            tape.watch(inputs)
            conv_outputs, predictions = grad_model(inputs)
            
            # Get loss for predicted class
            predicted_class = tf.argmax(predictions[0])
            loss = predictions[:, predicted_class]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Pool gradients globally
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Multiply and sum
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        
        # Normalize heatmap
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap)
        
        return heatmap, original_img
    
    def overlay_heatmap(
        self,
        heatmap: np.ndarray,
        original_image: np.ndarray,
        alpha: float = 0.4
    ) -> np.ndarray:
        """
        Overlay heatmap on original image.
        
        Args:
            heatmap: Grad-CAM heatmap
            original_image: Original image
            alpha: Transparency factor
            
        Returns:
            Overlaid image
        """
        # Resize heatmap to match image
        heatmap_resized = cv2.resize(
            heatmap,
            (original_image.shape[1], original_image.shape[0])
        )
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        
        # Blend with original
        overlay = cv2.addWeighted(
            heatmap_colored, alpha,
            cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR), 1 - alpha,
            0
        )
        
        return overlay
    
    def generate_explanation(
        self,
        image: Union[str, Path, np.ndarray],
        save_path: Optional[str] = None
    ) -> Dict:
        """
        Generate complete explanation with prediction and Grad-CAM.
        
        Args:
            image: Input image
            save_path: Optional path to save visualization
            
        Returns:
            Dictionary with prediction and visualization info
        """
        # Get prediction
        prediction = self.predictor.predict(image)
        
        # Generate heatmap
        heatmap, original_img = self.make_gradcam_heatmap(image)
        
        # Create overlay
        overlay = self.overlay_heatmap(heatmap, original_img)
        
        result = {
            "prediction": prediction,
            "heatmap": heatmap,
            "overlay": overlay,
            "original_image": original_img
        }
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_path), overlay)
            predict_logger.info(f"Grad-CAM visualization saved to {save_path}")
        
        return result


def create_predictor(
    model_path: Optional[str] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD
) -> SkinDiseasePredictor:
    """
    Factory function to create a predictor instance.
    
    Args:
        model_path: Path to model file
        confidence_threshold: Minimum confidence threshold
        
    Returns:
        Configured SkinDiseasePredictor instance
    """
    predictor = SkinDiseasePredictor(
        model_path=model_path,
        confidence_threshold=confidence_threshold
    )
    return predictor


# Convenience function for quick predictions
def predict_image(
    image_path: str,
    model_path: Optional[str] = None
) -> Dict:
    """
    Quick prediction function for single image.
    
    Args:
        image_path: Path to input image
        model_path: Optional path to model file
        
    Returns:
        Prediction dictionary
    """
    predictor = create_predictor(model_path)
    return predictor.predict(image_path)
