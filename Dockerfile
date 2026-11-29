# API Flask del proyecto final (solo la API; la interfaz Streamlit va aparte en Streamlit Community Cloud).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

COPY requirements-deploy.txt ./
RUN pip install -r requirements-deploy.txt

# Codigo de la API y sus dependencias locales (sin dataset, sin entrenamiento, sin resultados extra).
COPY config.py agente.py api.py chatbot.py chatbot_hibrido.py chatbot_multimodal.py ./
COPY nlp/preprocesamiento.py nlp/
COPY vision/predecir_imagen.py vision/

# Pesos (los unicos archivos binarios que necesita la API).
COPY nlp/resultados/modelo_intenciones_svm.joblib nlp/resultados/
COPY vision/resultados/cnn/mejor_modelo_cnn.pth vision/resultados/cnn/

# Un solo proceso: las sesiones viven en memoria del proceso; con varios workers se perderian.
CMD ["sh", "-c", "exec gunicorn -w 1 -k gthread --threads 8 --timeout 120 -b 0.0.0.0:${PORT} 'api:create_app()'"]
