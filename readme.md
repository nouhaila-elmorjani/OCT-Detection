# **OCT Retinal Disease Detection**

**AI model for detecting retinal diseases from OCT (Optical Coherence Tomography) B-scan images**

This project classifies OCT images into four categories and provides structured clinical recommendations for each diagnosis.

---

## **Predicted Classes**

* **CNV** – Choroidal neovascularization
* **DME** – Diabetic macular edema
* **DRUSEN** – Early age-related macular degeneration
* **NORMAL** – Structurally normal macula

---

## **Model & Dataset**

* **Backbone:** MobileNetV3Large, pretrained on ImageNet
* **Input size:** 224 × 224 RGB OCT B-scans
* **Training:** Fine-tuned on 84,495 images from the publicly available **Kermany OCT dataset**, using data augmentation, early stopping, and learning-rate scheduling
* **Performance:** ~91.6% multiclass accuracy on held-out test data

---

## **Functionality**

* Accepts a single OCT B-scan image as input
* Outputs the predicted class and confidence score
* Provides structured, actionable clinical recommendations

**Sample recommendations:**

* **CNV:** Refer to retina specialist, consider anti-VEGF therapy, monitor regularly
* **DME:** Coordinate with endocrinologist, consider anti-VEGF/steroid/laser, control blood sugar and pressure
* **DRUSEN:** Improve diet, stop smoking, protect eyes, schedule regular imaging
* **NORMAL:** Maintain routine eye care and healthy habits

---

## **Usage**

1. (Optional) Create a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

---

## **Project Structure**

```
OCT_disease_detection/
├── app.py
├── recommendation.py
├── requirements.txt
├── Trained_Model.keras
├── src/
│   └── inference/
│       └── predictor.py
```

---

## **Tech Stack**

Python, TensorFlow/Keras, Streamlit, NumPy

---

**Author:** Nouhaila

---
