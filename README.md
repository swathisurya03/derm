# Dermatology AI Dashboard 🧬

An advanced AI-powered dashboard for dermatology diagnostics and analytics. This application uses a Random Forest classifier to predict skin diseases based on clinical and histological features, providing real-time inference and model explainability using SHAP.

## Features
- **Interactive EDA**: Visualize disease breakdown, feature correlations, and PCA analytics.
- **Real-Time Inference**: Predict skin diseases with confidence scores.
- **Model Explainability**: Understand model decisions through SHAP values and feature importance.
- **Modern UI**: Neon-themed, responsive dashboard built with Streamlit and Plotly.

## Getting Started

### Local Setup
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

### Docker Deployment
Build the image:
```bash
docker build -t derm-ai-dashboard .
```
Run the container:
```bash
docker run -p 8501:8501 derm-ai-dashboard
```

## Dataset
The application uses the `dermatology_database_1.csv` file for training data and EDA.

## Model
The model is a Random Forest classifier saved in `model/saved_models/rf_dermatology_model.joblib`.

## License
MIT
