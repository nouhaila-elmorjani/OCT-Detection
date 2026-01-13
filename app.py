import tempfile

import numpy as np
import streamlit as st

from recommendation import cnv, dme, drusen, normal
from src.inference.predictor import CLASS_NAMES, OCTPredictor


st.set_page_config(page_title="OCT Retinal Disease Detection", page_icon="👁️", layout="wide")

predictor = OCTPredictor()

with st.sidebar:
    st.title("OCT Dashboard")
    st.caption("Retinal OCT analysis and decision support")
    app_mode = st.radio("Navigation", ["Home", "About", "Disease identification"], index=0)

if app_mode == "Home":
    st.title("OCT Retinal Analysis Platform")
    st.subheader("Upload an OCT scan and obtain an AI-based classification")
    col_overview_1, col_overview_2, col_overview_3 = st.columns(3)
    with col_overview_1:
        st.markdown("**Automated analysis**")
        st.markdown("- Classification into CNV, DME, Drusen, or Normal")
    with col_overview_2:
        st.markdown("**Clinical context**")
        st.markdown("- Structured recommendations for each predicted class")
    with col_overview_3:
        st.markdown("**Visual feedback**")
        st.markdown("- Image preview and predicted probabilities")

elif app_mode == "About":
    st.title("Project and dataset overview")
    st.markdown("Retinal optical coherence tomography (OCT) provides cross-sectional images of the macula and retina with micrometer resolution.")
    st.markdown("""
- More than 30 million OCT examinations are performed each year.
- The dataset contains 84,495 images across four classes (Normal, CNV, DME, Drusen).
- Images originate from multiple clinical centers and a heterogeneous patient population.
""")
    st.markdown("""
Labeling and quality control were performed by ophthalmology trainees, board-certified ophthalmologists, and senior retina specialists on dedicated validation subsets.
""")

    st.subheader("Model performance")
    st.markdown("On a held-out test set, the model achieved approximately **91.6%** accuracy across the four classes (CNV, DME, DRUSEN, NORMAL).")

elif app_mode == "Disease identification":
    st.title("Disease identification")
    st.markdown("Upload a single retinal OCT B-scan to obtain a predicted class and supporting information.")
    col1, col2 = st.columns([1, 2])
    with col1:
        test_image = st.file_uploader("Upload OCT image", type=["jpg", "jpeg", "png"])
        if test_image is not None:
            st.image(test_image, caption="Uploaded image", use_container_width=True)
    with col2:
        if test_image is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=test_image.name) as tmp_file:
                tmp_file.write(test_image.read())
                temp_file_path = tmp_file.name
            if st.button("Run analysis"):
                with st.spinner("Running analysis..."):
                    label, confidence, probabilities = predictor.predict(temp_file_path)
                    result_index = int(np.argmax(probabilities))
                    st.success(f"Diagnosis: {label} (confidence {confidence:.1%})")

                    st.subheader("Prediction probabilities")
                    prob_chart_data = {name: float(probabilities[i]) for i, name in enumerate(CLASS_NAMES)}
                    st.bar_chart(prob_chart_data)

                    with st.expander("Clinical interpretation and recommendations", expanded=True):
                        if result_index == 0:
                            st.markdown("**OCT pattern consistent with CNV and associated subretinal fluid.**")
                            st.image(test_image, use_container_width=True)
                            st.markdown(cnv)
                        elif result_index == 1:
                            st.markdown("**OCT pattern consistent with diabetic macular edema.**")
                            st.image(test_image, use_container_width=True)
                            st.markdown(dme)
                        elif result_index == 2:
                            st.markdown("**OCT pattern consistent with drusen in age-related macular degeneration.**")
                            st.image(test_image, use_container_width=True)
                            st.markdown(drusen)
                        elif result_index == 3:
                            st.markdown("**OCT pattern consistent with a structurally normal macula.**")
                            st.image(test_image, use_container_width=True)
                            st.markdown(normal)

