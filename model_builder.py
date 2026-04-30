"""
Model builder module for Skin Disease Detection System
Creates and configures transfer learning models
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Optional, Dict
from config import (
    IMG_SIZE, BASE_MODEL, LEARNING_RATE, MODEL_PATH
)
from logger_utils import train_logger


class ModelBuilder:
    """
    Builds and configures deep learning models for skin disease classification.
    Supports EfficientNetB0, MobileNetV2, and ResNet50 as base models.
    """
    
    AVAILABLE_MODELS = {
        "EfficientNetB0": keras.applications.EfficientNetB0,
        "MobileNetV2": keras.applications.MobileNetV2,
        "ResNet50": keras.applications.ResNet50
    }
    
    def __init__(
        self,
        img_size: int = IMG_SIZE,
        base_model_name: str = BASE_MODEL,
        learning_rate: float = LEARNING_RATE,
        num_classes: Optional[int] = None,
        dropout_rate: float = 0.5,
        use_batch_norm: bool = True
    ):
        self.img_size = img_size
        self.base_model_name = base_model_name
        self.learning_rate = learning_rate
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        self.model: Optional[keras.Model] = None
        self.base_model: Optional[keras.Model] = None
        
    def _get_base_model(self, include_top: bool = False) -> keras.Model:
        """Get the pretrained base model."""
        if self.base_model_name not in self.AVAILABLE_MODELS:
            raise ValueError(
                f"Unsupported base model: {self.base_model_name}. "
                f"Available models: {list(self.AVAILABLE_MODELS.keys())}"
            )
        
        model_class = self.AVAILABLE_MODELS[self.base_model_name]
        
        # Configure input shape based on model
        if self.base_model_name == "EfficientNetB0":
            input_shape = (self.img_size, self.img_size, 3)
            preprocess_input = keras.applications.efficientnet.preprocess_input
        elif self.base_model_name == "MobileNetV2":
            input_shape = (self.img_size, self.img_size, 3)
            preprocess_input = keras.applications.mobilenet_v2.preprocess_input
        elif self.base_model_name == "ResNet50":
            input_shape = (self.img_size, self.img_size, 3)
            preprocess_input = keras.applications.resnet.preprocess_input
        else:
            input_shape = (self.img_size, self.img_size, 3)
            preprocess_input = None
        
        base = model_class(
            weights="imagenet",
            include_top=include_top,
            input_shape=input_shape,
            pooling="avg"  # Use global average pooling
        )
        
        return base, preprocess_input
    
    def build_model(self, num_classes: Optional[int] = None) -> keras.Model:
        """
        Build the complete classification model with custom head.
        
        Args:
            num_classes: Number of output classes (overrides instance variable)
            
        Returns:
            Compiled Keras model
        """
        num_classes = num_classes or self.num_classes
        if num_classes is None:
            raise ValueError("num_classes must be provided")
        
        train_logger.info(f"Building model with base: {self.base_model_name}")
        train_logger.info(f"Input size: {self.img_size}x{self.img_size}, Classes: {num_classes}")
        
        # Get base model
        self.base_model, self.preprocess_input = self._get_base_model()
        
        # Freeze base model layers initially
        self.base_model.trainable = False
        
        # Build the model
        inputs = keras.Input(shape=(self.img_size, self.img_size, 3))
        
        # Apply preprocessing if available
        if self.preprocess_input:
            x = self.preprocess_input(inputs)
        else:
            x = inputs
        
        # Base model (feature extractor)
        x = self.base_model(x, training=False)
        
        # Custom classification head
        if self.use_batch_norm:
            x = layers.BatchNormalization()(x)
        
        x = layers.Dense(256, activation="relu")(x)
        
        if self.use_batch_norm:
            x = layers.BatchNormalization()(x)
        
        x = layers.Dropout(self.dropout_rate)(x)
        
        x = layers.Dense(128, activation="relu")(x)
        
        if self.use_batch_norm:
            x = layers.BatchNormalization()(x)
        
        x = layers.Dropout(self.dropout_rate / 2)(x)
        
        # Output layer
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        
        self.model = keras.Model(inputs, outputs, name=f"{self.base_model_name}_skin_disease")
        
        # Compile model
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy", keras.metrics.Precision(name="precision"), 
                     keras.metrics.Recall(name="recall")]
        )
        
        train_logger.info(f"Model built successfully with {self.model.count_params():,} parameters")
        train_logger.info(f"Trainable parameters: {sum(w.shape.num_elements() for w in self.model.trainable_weights):,}")
        
        return self.model
    
    def unfreeze_base_model(self, unfreeze_layers: int = 20) -> None:
        """
        Unfreeze top layers of the base model for fine-tuning.
        
        Args:
            unfreeze_layers: Number of layers to unfreeze from the top
        """
        if self.base_model is None or self.model is None:
            raise ValueError("Model not built yet. Call build_model() first.")
        
        # Unfreeze the top layers
        self.base_model.trainable = True
        
        # Freeze all layers except the last N
        for layer in self.base_model.layers[:-unfreeze_layers]:
            layer.trainable = False
        
        # Recompile with lower learning rate for fine-tuning
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate * 0.1),
            loss="categorical_crossentropy",
            metrics=["accuracy", keras.metrics.Precision(name="precision"), 
                     keras.metrics.Recall(name="recall")]
        )
        
        train_logger.info(f"Unfroze {unfreeze_layers} layers for fine-tuning")
        train_logger.info(f"Total trainable parameters after unfreezing: {sum(w.shape.num_elements() for w in self.model.trainable_weights):,}")
    
    def save_model(self, path: Optional[str] = None) -> str:
        """Save the trained model."""
        save_path = path or str(MODEL_PATH)
        if self.model is None:
            raise ValueError("No model to save. Build or load a model first.")
        
        self.model.save(save_path)
        train_logger.info(f"Model saved to {save_path}")
        return save_path
    
    def load_model(self, path: Optional[str] = None) -> keras.Model:
        """Load a saved model."""
        load_path = path or str(MODEL_PATH)
        self.model = keras.models.load_model(load_path)
        train_logger.info(f"Model loaded from {load_path}")
        return self.model
    
    def get_model_summary(self) -> str:
        """Get model summary as string."""
        if self.model is None:
            return "No model built yet."
        
        summary_list = []
        self.model.summary(print_fn=lambda x: summary_list.append(x))
        return "\n".join(summary_list)


def create_callbacks(
    model_path: str,
    patience: int = 10,
    monitor: str = "val_loss",
    mode: str = "min"
) -> list:
    """
    Create training callbacks.
    
    Args:
        model_path: Path to save best model
        patience: Early stopping patience
        monitor: Metric to monitor
        mode: 'min', 'max', or 'auto'
        
    Returns:
        List of Keras callbacks
    """
    from tensorflow.keras.callbacks import (
        EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, CSVLogger, TensorBoard
    )
    from pathlib import Path
    
    callbacks = []
    
    # Early Stopping
    callbacks.append(
        EarlyStopping(
            monitor=monitor,
            patience=patience,
            verbose=1,
            mode=mode,
            restore_best_weights=True
        )
    )
    
    # Model Checkpoint
    checkpoint_path = Path(model_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    callbacks.append(
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=monitor,
            verbose=1,
            save_best_only=True,
            mode=mode,
            save_weights_only=False
        )
    )
    
    # Reduce Learning Rate on Plateau
    callbacks.append(
        ReduceLROnPlateau(
            monitor=monitor,
            factor=0.5,
            patience=patience // 2,
            min_lr=1e-7,
            verbose=1,
            mode=mode
        )
    )
    
    # CSV Logger
    log_dir = Path(model_path).parent / "training_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks.append(
        CSVLogger(
            filename=str(log_dir / "training_history.csv"),
            separator=",",
            append=False
        )
    )
    
    # TensorBoard
    tensorboard_dir = Path(model_path).parent / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks.append(
        TensorBoard(
            log_dir=str(tensorboard_dir),
            histogram_freq=1,
            write_graph=True,
            write_images=True
        )
    )
    
    return callbacks
