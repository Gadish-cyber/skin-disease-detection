"""
Streamlit frontend for Skin Disease Detection System
Provides an interactive UI for image upload and prediction
"""

import streamlit as st
from PIL import Image
import numpy as np
import io
import os
from pathlib import Path

# Import local modules
from predict import SkinDiseasePredictor, GradCAMVisualizer, create_predictor
from config import MODEL_PATH, CONFIDENCE_THRESHOLD

# Page configuration
st.set_page_config(
    page_title="Skin Disease Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #4A90E2;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    .confidence-bar {
        background: #e0e0e0;
        border-radius: 10px;
        height: 20px;
        overflow: hidden;
    }
    .confidence-fill {
        background: linear-gradient(90deg, #667eea, #764ba2);
        height: 100%;
        transition: width 0.5s ease;
    }
    .warning-box {
        background: #FFF3CD;
        border-left: 5px solid #FFC107;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    """Load the model (cached)."""
    if not Path(MODEL_PATH).exists():
        return None
    
    predictor = create_predictor(
        model_path=str(MODEL_PATH),
        confidence_threshold=CONFIDENCE_THRESHOLD
    )
    predictor.load_model()
    return predictor


def main():
    # Header
    st.markdown('<h1 class="main-header">🔬 Skin Disease Detection System</h1>', unsafe_allow_html=True)
    st.markdown("### AI-Powered Medical Image Analysis")
    
    # Disclaimer
    st.markdown("""
    <div class="warning-box">
        ⚠️ <strong>Disclaimer:</strong> This system is for educational and research purposes only. 
        It should not be used as a substitute for professional medical advice, diagnosis, or treatment.
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Model info
        st.subheader("Model Information")
        if Path(MODEL_PATH).exists():
            st.success("✓ Model loaded")
            st.info(f"Model path: {MODEL_PATH}")
        else:
            st.error("✗ Model not found")
            st.warning("Please train a model first using `python train.py`")
        
        st.divider()
        
        # Info section
        st.subheader("ℹ️ About")
        st.markdown("""
        - **Base Model**: EfficientNetB0
        - **Input Size**: 224×224 pixels
        - **Classes**: 7 skin conditions
        """)
        
        st.divider()
        
        # Supported classes
        st.subheader("📋 Detectable Conditions")
        default_classes = [
            "Actinic Keratosis",
            "Basal Cell Carcinoma",
            "Benign Keratosis",
            "Dermatofibroma",
            "Melanoma",
            "Melanocytic Nevus",
            "Vascular Lesion"
        ]
        for cls in default_classes:
            st.markdown(f"• {cls}")
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📷 Upload Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            help="Upload a skin lesion image for analysis"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Analyze button
            analyze_btn = st.button("🔍 Analyze Image", type="primary", use_container_width=True)
            
            if analyze_btn:
                if Path(MODEL_PATH).exists():
                    with st.spinner("Analyzing image..."):
                        try:
                            # Load predictor
                            predictor = load_model()
                            
                            if predictor is None:
                                st.error("Failed to load model. Please check the model path.")
                            else:
                                # Make prediction
                                result = predictor.predict(image, return_all_probs=True)
                                
                                # Store result in session state
                                st.session_state['result'] = result
                                st.session_state['image'] = image
                                
                        except Exception as e:
                            st.error(f"Error during analysis: {str(e)}")
                else:
                    st.error("Model not found. Please train a model first.")
    
    with col2:
        if 'result' in st.session_state:
            result = st.session_state['result']
            image = st.session_state.get('image')
            
            st.subheader("📊 Analysis Result")
            
            # Prediction box
            st.markdown(f"""
            <div class="prediction-box">
                <h2>{result['predicted_class']}</h2>
                <p style="font-size: 1.5rem;">Confidence: {result['confidence_percentage']}</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Confidence indicator
            confidence = result['confidence']
            if confidence >= 0.8:
                st.success("High confidence prediction")
            elif confidence >= 0.6:
                st.info("Moderate confidence prediction")
            else:
                st.warning("Low confidence - consider consulting a specialist")
            
            # All probabilities
            st.subheader("📈 Class Probabilities")
            
            probs = result.get('all_probabilities', {})
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            
            for class_name, prob in sorted_probs:
                percentage = prob * 100
                st.markdown(f"**{class_name}**")
                st.markdown(f"""
                <div class="confidence-bar">
                    <div class="confidence-fill" style="width: {percentage}%"></div>
                </div>
                """, unsafe_allow_html=True)
                st.caption(f"{percentage:.2f}%")
            
            # Grad-CAM option
            st.divider()
            st.subheader("🔥 Explainability (Grad-CAM)")
            
            if st.button("Generate Heatmap", use_container_width=True):
                if image is not None:
                    with st.spinner("Generating heatmap..."):
                        try:
                            visualizer = GradCAMVisualizer(predictor)
                            img_array = np.array(image)
                            explanation = visualizer.generate_explanation(img_array)
                            
                            # Display overlay
                            overlay_rgb = cv2.cvtColor(explanation['overlay'], cv2.COLOR_BGR2RGB)
                            st.image(overlay_rgb, caption="Grad-CAM Heatmap", use_column_width=True)
                            
                            st.success("Heatmap shows areas that influenced the prediction most")
                            
                        except Exception as e:
                            st.error(f"Error generating heatmap: {str(e)}")
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style="text-align: center; color: #666;">
            <p>Skin Disease Detection System | Powered by Deep Learning</p>
            <p style="font-size: 0.8rem;">For educational and research purposes only</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# Import cv2 for Grad-CAM
try:
    import cv2
except ImportError:
    cv2 = None

if __name__ == "__main__":
    main()
