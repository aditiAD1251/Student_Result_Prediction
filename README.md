# Student Result Prediction using ANN

**Department:** Artificial Intelligence and Data Science (AIDS)  
**Academic Year:** 2026–27 | Third Year (TY-B)  
**Project Type:** Artificial Neural Network (ANN) Project  
**Topic:** Student Result Prediction using ANN 

**Project Link:** https://studentresultprediction-fbwzr9gsczpqlw7rfhr5bu.streamlit.app/

An Artificial Neural Network (TensorFlow/Keras) model that predicts whether a student will **Pass** or **Fail** from three streamlined academic inputs, deployed as an interactive **Streamlit** web application.

---

## Team Members & Contributions

| Member | Roll Number | Contribution |
| :--- | :---: | :--- |
| **Aditi Pawar** | AD3270 | Dataset preprocessing, ANN model development using Python, model training and testing, and performance evaluation. |
| **Gunjan Patle** | AD3269 | PowerPoint presentation preparation, project report writing, project documentation, and result presentation. |

---

## Features

- **Streamlined 3-feature ANN model:** Uses `study_hours`, `attendance_pct`, and `internal_marks` with `StandardScaler` preprocessing.
- **Model architecture & training:** Dense layers (`16` → `8` → `1` sigmoid) with `Dropout(0.1)` regularization and `EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True)`.
- **Comprehensive evaluation:** Tracks Test Accuracy, Test Loss, ROC-AUC, Confusion Matrix, and Classification Report.
- **Interactive Streamlit web app (`app.py`):**
  - Single-student live prediction with an adjustable decision-threshold slider.
  - Batch prediction via CSV upload (`study_hours`, `attendance_pct`, `internal_marks`).
- **Reusable saved artifacts:** Persists the trained model (`student_ann_model.keras`) and scaler (`student_scaler.joblib`) for instant inference without retraining.

---

## Project Structure

```text
student-result-ann/
├── ANN_CIE_2_ACT-v3.ipynb     # Training, evaluation, and artifact-export notebook
├── app.py                     # Streamlit web interface
├── requirements.txt           # Python dependencies
├── student_ann_model.keras    # Saved Keras ANN model
└── student_scaler.joblib      # Saved StandardScaler
