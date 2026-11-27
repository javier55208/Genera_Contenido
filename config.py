"""Parametros del proyecto final (fase 1, local).

UMBRAL_CNN es PROVISIONAL: 0.0 significa que la politica de confianza esta desactivada.
Se fijara con el conjunto de VALIDACION, nunca con el de prueba. Se puede sobrescribir
con la variable de entorno GENERA_UMBRAL_CNN.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
LOGS_DIR = Path(os.environ.get('GENERA_LOGS_DIR', RAIZ / 'logs'))

UMBRAL_CNN = float(os.environ.get('GENERA_UMBRAL_CNN', '0.0'))  # PROVISIONAL, ver docstring

LIMITE_IMAGEN_BYTES = 5 * 1024 * 1024  # 5 MB, limite de la API (413)

# API Flask (paso 3). Local: 127.0.0.1 solamente, debug desactivado.
API_HOST = '127.0.0.1'
API_PORT = int(os.environ.get('GENERA_API_PORT', '5000'))
VERSION_API = '0.1.0-fase1'
TIEMPO_SESION_SEG = 30 * 60   # expiracion por inactividad
MAX_SESIONES = int(os.environ.get('GENERA_MAX_SESIONES', '100'))
