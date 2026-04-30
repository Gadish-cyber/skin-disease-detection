"""
Data preprocessing and augmentation module for Skin Disease Detection System
Handles image loading, preprocessing, and data augmentation
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from config import (
    IMG_SIZE, BATCH_SIZE, AUGMENTATION_ENABLED, ROTATION_RANGE,
    ZOOM_RANGE, WIDTH_SHIFT_RANGE, HEIGHT_SHIFT_RANGE, HORIZONTAL_FLIP,
    NORMALIZATION_FACTOR, DATASET_DIR
)
from logger_utils import train_logger


class DataPreprocessor:
    """
    Handles data loading, preprocessing, and augmentation for skin disease images.
    """
    
    def __init__(
        self,
        img_size: int = IMG_SIZE,
        batch_size: int = BATCH_SIZE,
        augmentation: bool = AUGMENTATION_ENABLED
    ):
        self.img_size = img_size
        self.batch_size = batch_size
        self.augmentation = augmentation
        self.class_names: List[str] = []
        self.num_classes: int = 0
        
    def _get_class_names(self, data_dir: str) -> List[str]:
        """Extract class names from directory structure."""
        data_path = Path(data_dir)
        classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
        return classes
    
    def _create_augmentation_layer(self) -> keras.Sequential:
        """Create data augmentation layers."""
        aug_layers = []
        
        if self.augmentation:
            aug_layers.append(
                layers.RandomFlip("horizontal", input_shape=(self.img_size, self.img_size, 3))
            )
            aug_layers.append(
                layers.RandomRotation(ROTATION_RANGE / 180 * np.pi)
            )
            aug_layers.append(
                layers.RandomZoom(ZOOM_RANGE)
            )
            aug_layers.append(
                layers.RandomTranslation(WIDTH_SHIFT_RANGE, HEIGHT_SHIFT_RANGE)
            )
            aug_layers.append(
                layers.RandomContrast(0.2)
            )
        
        return keras.Sequential(aug_layers, name="augmentation")
    
    def _preprocess_image(self, image: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Preprocess a single image."""
        # Resize image
        image = tf.image.resize(image, [self.img_size, self.img_size])
        # Normalize pixel values
        image = tf.cast(image, tf.float32) / NORMALIZATION_FACTOR
        return image, label
    
    def load_dataset(
        self,
        data_dir: str,
        validation_split: float = 0.2,
        seed: int = 42
    ) -> Tuple[tf.data.Dataset, Optional[tf.data.Dataset]]:
        """
        Load dataset from directory structure.
        
        Args:
            data_dir: Path to dataset directory
            validation_split: Fraction of data to use for validation
            seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dataset, val_dataset) or (train_dataset, None) if no validation
        """
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
        
        # Get class names
        self.class_names = self._get_class_names(data_dir)
        self.num_classes = len(self.class_names)
        
        train_logger.info(f"Found {self.num_classes} classes: {self.class_names}")
        
        # Check for existing train/validation split
        train_dir = data_path / "train"
        val_dir = data_path / "validation"
        
        if train_dir.exists() and val_dir.exists():
            # Use existing split
            train_logger.info("Using existing train/validation split")
            
            train_ds = tf.keras.utils.image_dataset_from_directory(
                str(train_dir),
                image_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                seed=seed,
                shuffle=True,
                label_mode="categorical"
            )
            
            val_ds = tf.keras.utils.image_dataset_from_directory(
                str(val_dir),
                image_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                seed=seed,
                shuffle=False,
                label_mode="categorical"
            )
        else:
            # Create validation split from single directory
            train_logger.info("Creating validation split from dataset")
            
            full_ds = tf.keras.utils.image_dataset_from_directory(
                str(data_dir),
                image_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                seed=seed,
                shuffle=True,
                label_mode="categorical",
                validation_split=validation_split,
                subset="training"
            )
            
            val_ds = tf.keras.utils.image_dataset_from_directory(
                str(data_dir),
                image_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                seed=seed,
                shuffle=False,
                label_mode="categorical",
                validation_split=validation_split,
                subset="validation"
            )
            
            train_ds = full_ds
        
        # Apply preprocessing
        train_ds = train_ds.map(
            lambda x, y: self._preprocess_image(x, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        val_ds = val_ds.map(
            lambda x, y: self._preprocess_image(x, y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Optimize for performance
        train_ds = train_ds.shuffle(buffer_size=1000).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
        
        # Count samples
        train_count = sum(1 for _ in train_ds) * self.batch_size
        val_count = sum(1 for _ in val_ds) * self.batch_size
        
        train_logger.info(f"Training samples: {train_count}, Validation samples: {val_count}")
        
        return train_ds, val_ds
    
    def get_class_names(self) -> List[str]:
        """Return list of class names."""
        return self.class_names
    
    def create_data_augmentation_model(self) -> keras.Model:
        """Create standalone augmentation model for inference."""
        return self._create_augmentation_layer()


def decode_prediction(predictions: np.ndarray, class_names: List[str]) -> Dict:
    """
    Decode model predictions to human-readable format.
    
    Args:
        predictions: Model output probabilities
        class_names: List of class names
        
    Returns:
        Dictionary with predicted class and confidence
    """
    predicted_idx = np.argmax(predictions)
    confidence = float(np.max(predictions))
    
    return {
        "predicted_class": class_names[predicted_idx],
        "predicted_index": int(predicted_idx),
        "confidence": confidence,
        "all_probabilities": {
            class_names[i]: float(prob) 
            for i, prob in enumerate(predictions[0] if len(predictions.shape) > 1 else predictions)
        }
    }
