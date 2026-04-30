"""
Training script for Skin Disease Detection System
Handles the complete training pipeline including data loading, model training, and evaluation
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras

# Import local modules
from config import (
    DATASET_DIR, MODEL_PATH, EPOCHS, BATCH_SIZE, 
    EARLY_STOPPING_PATIENCE, BASE_MODEL, IMG_SIZE, LOGS_DIR
)
from data_preprocessing import DataPreprocessor
from model_builder import ModelBuilder, create_callbacks
from logger_utils import train_logger


class SkinDiseaseTrainer:
    """
    Complete training pipeline for skin disease detection.
    """
    
    def __init__(
        self,
        dataset_dir: str = str(DATASET_DIR),
        model_path: str = str(MODEL_PATH),
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        img_size: int = IMG_SIZE,
        base_model: str = BASE_MODEL,
        patience: int = EARLY_STOPPING_PATIENCE,
        use_fine_tuning: bool = True
    ):
        self.dataset_dir = dataset_dir
        self.model_path = model_path
        self.epochs = epochs
        self.batch_size = batch_size
        self.img_size = img_size
        self.base_model = base_model
        self.patience = patience
        self.use_fine_tuning = use_fine_tuning
        
        # Initialize components
        self.preprocessor = DataPreprocessor(
            img_size=img_size,
            batch_size=batch_size
        )
        self.model_builder = ModelBuilder(
            img_size=img_size,
            base_model_name=base_model
        )
        
        # Training history
        self.history: Optional[keras.callbacks.History] = None
        self.class_names: list = []
        
    def prepare_data(self) -> tuple:
        """Load and prepare the dataset."""
        train_logger.info("=" * 50)
        train_logger.info("Preparing Dataset")
        train_logger.info("=" * 50)
        
        train_ds, val_ds = self.preprocessor.load_dataset(self.dataset_dir)
        self.class_names = self.preprocessor.get_class_names()
        
        # Cache datasets for better performance
        train_ds = train_ds.cache().shuffle(1000).prefetch(tf.data.AUTOTUNE)
        val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
        
        return train_ds, val_ds
    
    def build_model(self, num_classes: int) -> keras.Model:
        """Build the classification model."""
        train_logger.info("=" * 50)
        train_logger.info("Building Model")
        train_logger.info("=" * 50)
        
        model = self.model_builder.build_model(num_classes=num_classes)
        train_logger.info(f"\n{self.model_builder.get_model_summary()}")
        
        return model
    
    def train_phase_1(
        self,
        model: keras.Model,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        epochs: int = 10
    ) -> keras.callbacks.History:
        """
        Phase 1: Train with frozen base model.
        Only trains the custom classification head.
        """
        train_logger.info("=" * 50)
        train_logger.info("Phase 1: Training with Frozen Base Model")
        train_logger.info("=" * 50)
        
        callbacks = create_callbacks(
            model_path=self.model_path,
            patience=self.patience,
            monitor="val_loss",
            mode="min"
        )
        
        # Calculate steps per epoch
        train_steps = len(list(train_ds.as_numpy_iterator()))
        val_steps = len(list(val_ds.as_numpy_iterator()))
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def train_phase_2(
        self,
        model: keras.Model,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        epochs: int = 20
    ) -> keras.callbacks.History:
        """
        Phase 2: Fine-tune by unfreezing top layers of base model.
        """
        if not self.use_fine_tuning:
            train_logger.info("Skipping fine-tuning phase")
            return None
        
        train_logger.info("=" * 50)
        train_logger.info("Phase 2: Fine-tuning Base Model")
        train_logger.info("=" * 50)
        
        # Unfreeze top layers
        self.model_builder.unfreeze_base_model(unfreeze_layers=20)
        
        callbacks = create_callbacks(
            model_path=self.model_path.replace(".h5", "_fine_tuned.h5"),
            patience=self.patience,
            monitor="val_loss",
            mode="min"
        )
        
        train_steps = len(list(train_ds.as_numpy_iterator()))
        val_steps = len(list(val_ds.as_numpy_iterator()))
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(
        self,
        model: keras.Model,
        val_ds: tf.data.Dataset
    ) -> Dict[str, Any]:
        """Evaluate the model on validation data."""
        train_logger.info("=" * 50)
        train_logger.info("Model Evaluation")
        train_logger.info("=" * 50)
        
        # Get predictions
        y_true = []
        y_pred = []
        y_pred_probs = []
        
        for images, labels in val_ds:
            predictions = model.predict(images, verbose=0)
            y_true.extend(np.argmax(labels.numpy(), axis=1))
            y_pred.extend(np.argmax(predictions, axis=1))
            y_pred_probs.extend(predictions)
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_pred_probs = np.array(y_pred_probs)
        
        # Calculate metrics
        report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Overall accuracy
        accuracy = np.mean(y_true == y_pred)
        
        evaluation_results = {
            "accuracy": float(accuracy),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "class_names": self.class_names
        }
        
        # Log results
        train_logger.info(f"Overall Accuracy: {accuracy:.4f}")
        train_logger.info("\nClassification Report:")
        train_logger.info(classification_report(y_true, y_pred, target_names=self.class_names))
        
        return evaluation_results
    
    def plot_training_history(
        self,
        history: keras.callbacks.History,
        save_path: Optional[str] = None
    ) -> None:
        """Plot and save training history."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Train Acc')
        axes[0, 0].plot(history.history['val_accuracy'], label='Val Acc')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Train Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
        axes[0, 1].set_title('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision
        if 'precision' in history.history:
            axes[1, 0].plot(history.history['precision'], label='Train Prec')
            axes[1, 0].plot(history.history['val_precision'], label='Val Prec')
            axes[1, 0].set_title('Precision')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Recall
        if 'recall' in history.history:
            axes[1, 1].plot(history.history['recall'], label='Train Rec')
            axes[1, 1].plot(history.history['val_recall'], label='Val Rec')
            axes[1, 1].set_title('Recall')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            train_logger.info(f"Training history plot saved to {save_path}")
        
        plt.close()
    
    def plot_confusion_matrix(
        self,
        cm: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """Plot and save confusion matrix."""
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            train_logger.info(f"Confusion matrix saved to {save_path}")
        
        plt.close()
    
    def save_training_metadata(self, evaluation_results: Dict) -> None:
        """Save training metadata and configuration."""
        metadata = {
            "training_timestamp": datetime.now().isoformat(),
            "model_config": {
                "base_model": self.base_model,
                "img_size": self.img_size,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "patience": self.patience
            },
            "class_names": self.class_names,
            "num_classes": len(self.class_names),
            "evaluation_metrics": {
                "accuracy": evaluation_results["accuracy"],
                "per_class_metrics": {
                    class_name: {
                        "precision": evaluation_results["classification_report"][class_name]["precision"],
                        "recall": evaluation_results["classification_report"][class_name]["recall"],
                        "f1-score": evaluation_results["classification_report"][class_name]["f1-score"]
                    }
                    for class_name in self.class_names
                }
            }
        }
        
        metadata_path = Path(self.model_path).parent / "training_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        train_logger.info(f"Training metadata saved to {metadata_path}")
    
    def train(self) -> Dict[str, Any]:
        """Execute the complete training pipeline."""
        train_logger.info("=" * 60)
        train_logger.info("SKIN DISEASE DETECTION - TRAINING PIPELINE")
        train_logger.info("=" * 60)
        train_logger.info(f"Dataset: {self.dataset_dir}")
        train_logger.info(f"Model: {self.base_model}")
        train_logger.info(f"Image Size: {self.img_size}x{self.img_size}")
        train_logger.info(f"Batch Size: {self.batch_size}")
        train_logger.info(f"Epochs: {self.epochs}")
        train_logger.info(f"Output Model: {self.model_path}")
        train_logger.info("=" * 60)
        
        # Prepare data
        train_ds, val_ds = self.prepare_data()
        num_classes = len(self.class_names)
        
        # Build model
        model = self.build_model(num_classes)
        
        # Phase 1: Train head
        phase1_epochs = min(10, self.epochs // 3)
        history_phase1 = self.train_phase_1(model, train_ds, val_ds, epochs=phase1_epochs)
        
        # Plot phase 1 history
        self.plot_training_history(
            history_phase1,
            save_path=str(Path(self.model_path).parent / "training_history_phase1.png")
        )
        
        # Phase 2: Fine-tune
        if self.use_fine_tuning and phase1_epochs < self.epochs:
            phase2_epochs = self.epochs - phase1_epochs
            history_phase2 = self.train_phase_2(model, train_ds, val_ds, epochs=phase2_epochs)
            
            # Plot phase 2 history
            if history_phase2:
                self.plot_training_history(
                    history_phase2,
                    save_path=str(Path(self.model_path).parent / "training_history_phase2.png")
                )
        
        # Evaluate model
        evaluation_results = self.evaluate_model(model, val_ds)
        
        # Plot confusion matrix
        cm = np.array(evaluation_results["confusion_matrix"])
        self.plot_confusion_matrix(
            cm,
            save_path=str(Path(self.model_path).parent / "confusion_matrix.png")
        )
        
        # Save metadata
        self.save_training_metadata(evaluation_results)
        
        # Final model save
        final_model_path = self.model_builder.save_model(self.model_path)
        
        train_logger.info("=" * 60)
        train_logger.info("TRAINING COMPLETED SUCCESSFULLY")
        train_logger.info(f"Best model saved to: {final_model_path}")
        train_logger.info(f"Validation Accuracy: {evaluation_results['accuracy']:.4f}")
        train_logger.info("=" * 60)
        
        return evaluation_results


def main():
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train Skin Disease Detection Model")
    parser.add_argument(
        "--dataset", type=str, default=str(DATASET_DIR),
        help="Path to dataset directory"
    )
    parser.add_argument(
        "--model-path", type=str, default=str(MODEL_PATH),
        help="Path to save the trained model"
    )
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help="Batch size for training"
    )
    parser.add_argument(
        "--img-size", type=int, default=IMG_SIZE,
        help="Input image size"
    )
    parser.add_argument(
        "--base-model", type=str, default=BASE_MODEL,
        choices=["EfficientNetB0", "MobileNetV2", "ResNet50"],
        help="Base model for transfer learning"
    )
    parser.add_argument(
        "--patience", type=int, default=EARLY_STOPPING_PATIENCE,
        help="Early stopping patience"
    )
    parser.add_argument(
        "--no-fine-tuning", action="store_true",
        help="Skip fine-tuning phase"
    )
    
    args = parser.parse_args()
    
    # Set GPU memory growth
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            train_logger.info(f"Using GPU(s): {[str(g) for g in gpus]}")
        except RuntimeError as e:
            train_logger.warning(f"GPU memory growth error: {e}")
    else:
        train_logger.info("No GPU available, using CPU")
    
    # Create trainer and run training
    trainer = SkinDiseaseTrainer(
        dataset_dir=args.dataset,
        model_path=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        img_size=args.img_size,
        base_model=args.base_model,
        patience=args.patience,
        use_fine_tuning=not args.no_fine_tuning
    )
    
    results = trainer.train()
    
    # Print final summary
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    print(f"Final Accuracy: {results['accuracy']:.4f}")
    print(f"Classes: {trainer.class_names}")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    main()
