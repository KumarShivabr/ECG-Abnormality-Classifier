 - # ECG Abnormality Classifier

A professional AI-powered ECG analysis system inspired by Sunfox Technologies' portable ECG devices. This application demonstrates machine learning applications in healthcare for detecting heart rhythm abnormalities.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch Application
```bash
streamlit run ecg_professional_app.py
```

### 3. Access Application
- Open browser and navigate to: `http://localhost:8501`

## 📁 Project Files

- **`ecg_professional_app.py`** - Main Streamlit application with professional UI
- **`ecg_abnormality_classifier.py`** - Model training script
- **`ecg_abnormality_model.joblib`** - Pre-trained ML model (96.38% accuracy)
- **`requirements.txt`** - Python dependencies
- **`train-model.ipynb`** - Jupyter notebook for model development
- **`README.md`** - This documentation

## 🎯 Features

### Professional Interface
- **Pitch Black Theme** with Magenta/Cyan accents
- **No Sidebar Design** - Clean, full-width layout
- **Three Main Sections**: ECG Analysis | Documentation | Performance Metrics

### ECG Analysis
- **Upload CSV Data** - Analyze your own ECG files
- **Load Sample Data** - Use pre-processed MIT-BIH dataset
- **Generate Demo Data** - Create synthetic ECG signals for testing
- **Real-time AI Predictions** with confidence scores
- **Interactive Visualizations** using Plotly

### Technical Specifications
- **Algorithm**: Random Forest Classifier (100 trees)
- **Accuracy**: 96.38% on test data
- **Dataset**: MIT-BIH Arrhythmia Database (109K+ samples)
- **Features**: 187 ECG signal points per sample
- **Classification**: Binary (Normal vs Abnormal)

## 📊 Model Performance

- **Test Accuracy**: 96.38%
- **Normal Class**: 96% Precision, 100% Recall
- **Abnormal Class**: 99% Precision, 79% Recall
- **Response Time**: < 1 second

## 🔧 Data Format

Upload CSV files with:
- **187+ columns** representing ECG signal amplitudes
- **Numerical values** (no headers required)
- **One sample per row**

## 🏥 Applications

- Portable ECG device integration
- Telemedicine platforms
- Clinical decision support systems
- Medical education and training
- Healthcare technology demonstrations

## ⚠️ Disclaimer

This is an educational AI model for demonstration purposes only. Not intended for actual medical diagnosis. Always consult qualified healthcare professionals for medical advice.

## 🎓 Educational Value

Perfect for:
- College placement portfolios
- Machine learning demonstrations
- Healthcare AI understanding
- Technical interviews
- Medical technology showcases

---

**Inspired by Sunfox Technologies' innovative portable ECG solutions**