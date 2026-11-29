"""API REST Flask (fase 1, local).

- Carga los modelos una sola vez al crear la aplicacion.
- Un AgenteCoordinador por sesion, en memoria, con expiracion por inactividad y limite de sesiones.
- Las imagenes se procesan solo en memoria; nunca se guardan ni se registran en logs.
- Errores con el formato {"error": {"codigo", "mensaje"}}; el detalle de fallos internos solo va al log del servidor.

Ejecutar (PowerShell, raiz del proyecto):  .\\.venv\\Scripts\\python.exe api.py
Escucha en 127.0.0.1:5000 con debug desactivado. Clave opcional: variable GENERA_API_KEY (cabecera X-API-Key).
"""
import hmac
import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from flask import Flask, g, jsonify, request
from werkzeug.exceptions import HTTPException

from agente import AgenteCoordinador
from chatbot_hibrido import ChatbotHibrido
from chatbot_multimodal import CLASE_VISUAL_A_CHAT, ChatbotMultimodal
from config import (API_HOST, API_PORT, LIMITE_IMAGEN_BYTES, LOGS_DIR, MAX_SESIONES,
                    TIEMPO_SESION_SEG, VERSION_API)
from vision.predecir_imagen import ClasificadorPortadas

log = logging.getLogger('api')

# Codigo de error del agente -> estado HTTP
HTTP_POR_CODIGO = {
    'entrada_vacia': 400, 'imagen_vacia': 400,
    'categoria_registrada': 400, 'propuesta_pendiente': 400,
    'imagen_grande': 413, 'imagen_invalida': 415, 'modelo_no_disponible': 503,
}


class CapacidadAgotada(Exception):
    pass


class AlmacenSesiones:
    """Sesiones en memoria con expiracion por inactividad y limite de cantidad."""

    def __init__(self, crear_agente, tiempo, maximo, reloj):
        self._crear_agente = crear_agente
        self._tiempo = tiempo
        self._maximo = maximo
        self._reloj = reloj
        self._datos = {}  # sesion_id -> {'agente', 'ultima'}
        self._lock = threading.Lock()

    def _purgar(self):
        ahora = self._reloj()
        vencidas = [sid for sid, d in self._datos.items() if ahora - d['ultima'] > self._tiempo]
        for sid in vencidas:
            del self._datos[sid]

    def crear(self):
        with self._lock:
            self._purgar()
            if len(self._datos) >= self._maximo:
                raise CapacidadAgotada()
            sid = uuid.uuid4().hex
            self._datos[sid] = {'agente': self._crear_agente(sid), 'ultima': self._reloj()}
            return sid

    def obtener(self, sid):
        with self._lock:
            self._purgar()
            d = self._datos.get(sid)
            if d is None:
                return None
            d['ultima'] = self._reloj()
            return d['agente']

    def eliminar(self, sid):
        with self._lock:
            return self._datos.pop(sid, None) is not None


def _error(status, codigo, mensaje):
    return jsonify({'error': {'codigo': codigo, 'mensaje': mensaje}}), status


def _cargar_svm():
    try:
        return ChatbotHibrido().modelo_nlp
    except Exception:
        log.exception('No se pudo cargar el modelo NLP (SVM).')
        return None


def _cargar_cnn():
    clasificador = ClasificadorPortadas()
    try:
        clasificador.cargar()
        return clasificador
    except Exception:
        log.exception('No se pudo cargar la CNN de portadas.')
        return None


def create_app(modelo_nlp=None, clasificador=None, cargar_por_defecto=True, logs_dir=None,
               api_key=None, tiempo_sesion=TIEMPO_SESION_SEG, max_sesiones=MAX_SESIONES,
               reloj=time.monotonic):
    """Crea la aplicacion. Con cargar_por_defecto=False, un modelo None queda 'no disponible' (pruebas).

    Si api_key no se pasa, se toma de la variable GENERA_API_KEY (necesario en el servidor, donde
    gunicorn llama a create_app() sin argumentos).
    """
    if api_key is None:
        api_key = os.environ.get('GENERA_API_KEY') or None
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = LIMITE_IMAGEN_BYTES

    if cargar_por_defecto:
        if modelo_nlp is None:
            modelo_nlp = _cargar_svm()
        if clasificador is None:
            clasificador = _cargar_cnn()

    svm_ok = modelo_nlp is not None
    cnn_ok = clasificador is not None
    carpeta_logs = Path(logs_dir) if logs_dir else LOGS_DIR

    def crear_agente(sid):
        bot = ChatbotMultimodal(modelo=modelo_nlp, clasificador=clasificador)
        return AgenteCoordinador(bot, clasificador, sesion_id=sid)

    almacen = AlmacenSesiones(crear_agente, tiempo_sesion, max_sesiones, reloj)
    proceso = threading.Lock()  # una inferencia a la vez en esta instancia local
    metricas = {}
    metricas_lock = threading.Lock()

    def _registrar_metricas(endpoint, status, latencia):
        with metricas_lock:
            m = metricas.setdefault(endpoint, {'peticiones': 0, 'errores': 0, 'suma': 0.0, 'max': 0.0})
            m['peticiones'] += 1
            m['errores'] += int(status >= 400)
            m['suma'] += latencia
            m['max'] = max(m['max'], latencia)

    def _escribir_log(registro):
        try:
            carpeta_logs.mkdir(parents=True, exist_ok=True)
            with (carpeta_logs / 'api.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(registro, ensure_ascii=False) + '\n')
        except OSError:
            log.warning('No se pudo escribir en el log de la API.')

    def _respuesta_agente(resultado):
        g.componentes = resultado['componentes']
        g.estado = resultado.get('estado')
        pv = resultado.get('prediccion_visual')
        if pv:
            g.clase, g.probabilidad = pv['clase'], pv['probabilidad']
        err = resultado.get('error')
        if err:
            return _error(HTTP_POR_CODIGO.get(err['codigo'], 400), err['codigo'], err['mensaje'])
        return jsonify({k: v for k, v in resultado.items() if k != 'error'}), 200

    # ---------- cabeceras, clave opcional, metricas y log ----------
    @app.before_request
    def _antes():
        g.inicio = time.perf_counter()
        g.componentes = []
        if api_key and request.endpoint != 'health':
            enviada = request.headers.get('X-API-Key', '')
            if not hmac.compare_digest(enviada, api_key):
                return _error(401, 'no_autorizado', 'Falta o es incorrecta la clave X-API-Key.')

    @app.after_request
    def _despues(resp):
        latencia = round((time.perf_counter() - g.get('inicio', time.perf_counter())) * 1000, 2)
        endpoint = request.url_rule.rule if request.url_rule else 'sin_ruta'
        _registrar_metricas(endpoint, resp.status_code, latencia)
        sesion = g.get('sesion')
        _escribir_log({
            'fecha': datetime.now().isoformat(timespec='seconds'),
            'endpoint': endpoint,
            'codigo': resp.status_code,
            'latencia_ms': latencia,
            'componentes': g.get('componentes', []),
            'estado': g.get('estado'),
            'clase': g.get('clase'),
            'probabilidad': g.get('probabilidad'),
            'sesion': sesion[:8] if sesion else None,
        })
        return resp

    @app.errorhandler(HTTPException)
    def _http(e):
        codigos = {404: ('no_encontrado', 'La ruta no existe.'),
                   405: ('metodo_no_permitido', 'El metodo no esta permitido en esta ruta.'),
                   413: ('archivo_grande', 'La solicitud supera el limite de 5 MB.')}
        codigo, mensaje = codigos.get(e.code, ('error_http', 'Solicitud no valida.'))
        return _error(e.code or 500, codigo, mensaje)

    @app.errorhandler(Exception)
    def _inesperado(e):
        log.exception('Error no controlado en la API.')  # detalle solo en el log del servidor
        return _error(500, 'error_interno', 'Ocurrio un error interno. Intenta de nuevo.')

    # ---------- endpoints ----------
    @app.get('/health')
    def health():
        modelos = {'nlp': 'cargado' if svm_ok else 'no_disponible',
                   'cnn': 'cargado' if cnn_ok else 'no_disponible'}
        estado = 'ok' if svm_ok and cnn_ok else 'degradado'
        return jsonify({'estado': estado, 'modelos': modelos, 'version': VERSION_API})

    @app.post('/sesiones')
    def crear_sesion():
        if not svm_ok:
            return _error(503, 'modelo_no_disponible', 'El modelo de texto no esta disponible.')
        try:
            sid = almacen.crear()
        except CapacidadAgotada:
            return _error(503, 'capacidad_agotada', 'Se alcanzo el limite de sesiones activas. Intenta mas tarde.')
        return jsonify({'sesion_id': sid}), 201

    @app.post('/sesiones/<sid>/mensajes')
    def mensaje(sid):
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            return _error(400, 'json_invalido', 'Envia un cuerpo JSON valido.')
        texto = datos.get('mensaje')
        if not isinstance(texto, str):
            return _error(400, 'campo_invalido', 'El campo "mensaje" debe ser texto.')
        if not svm_ok:
            return _error(503, 'modelo_no_disponible', 'El modelo de texto no esta disponible.')
        agente = almacen.obtener(sid)
        if agente is None:
            return _error(404, 'sesion_no_encontrada', 'La sesion no existe o expiro. Crea una nueva.')
        g.sesion = sid
        with proceso:
            resultado = agente.procesar({'tipo': 'texto', 'mensaje': texto})
        return _respuesta_agente(resultado)

    @app.post('/sesiones/<sid>/imagen')
    def imagen_sesion(sid):
        if not cnn_ok:
            return _error(503, 'modelo_no_disponible', 'El clasificador de portadas no esta disponible.')
        agente = almacen.obtener(sid)
        if agente is None:
            return _error(404, 'sesion_no_encontrada', 'La sesion no existe o expiro. Crea una nueva.')
        archivo = request.files.get('imagen')
        if archivo is None:
            return _error(400, 'imagen_requerida', 'Envia la imagen en el campo multipart "imagen".')
        g.sesion = sid
        with proceso:
            resultado = agente.procesar({'tipo': 'imagen', 'datos': archivo.read()})
        return _respuesta_agente(resultado)

    @app.delete('/sesiones/<sid>')
    def eliminar_sesion(sid):
        if not almacen.eliminar(sid):
            return _error(404, 'sesion_no_encontrada', 'La sesion no existe o ya fue eliminada.')
        g.sesion = sid
        return jsonify({'eliminada': True})

    @app.post('/clasificar')
    def clasificar():
        if not cnn_ok:
            return _error(503, 'modelo_no_disponible', 'El clasificador de portadas no esta disponible.')
        archivo = request.files.get('imagen')
        if archivo is None:
            return _error(400, 'imagen_requerida', 'Envia la imagen en el campo multipart "imagen".')
        datos = archivo.read()
        if not datos:
            return _error(400, 'imagen_vacia', 'La imagen esta vacia.')
        inicio = time.perf_counter()
        try:
            with proceso:
                deteccion = clasificador.predecir_detalle(datos)
        except ValueError:
            return _error(415, 'imagen_invalida', 'No se pudo leer la imagen; usa JPG, PNG, WEBP o BMP.')
        except (FileNotFoundError, OSError, RuntimeError):
            return _error(503, 'modelo_no_disponible', 'El clasificador de portadas no esta disponible.')
        clase = deteccion['clase']
        probabilidades = {k: round(v, 4) for k, v in deteccion['probabilidades'].items()}
        g.clase, g.probabilidad, g.componentes = clase, probabilidades[clase], ['cnn']
        return jsonify({
            'clase': clase,
            'categoria': CLASE_VISUAL_A_CHAT.get(clase),
            'probabilidades': probabilidades,
            'latencia_ms': round((time.perf_counter() - inicio) * 1000, 2),
        }), 200

    @app.post('/intencion')
    def intencion_texto():
        if not svm_ok:
            return _error(503, 'modelo_no_disponible', 'El modelo de texto no esta disponible.')
        datos = request.get_json(silent=True)
        if not isinstance(datos, dict):
            return _error(400, 'json_invalido', 'Envia un cuerpo JSON valido.')
        texto = datos.get('texto')
        if not isinstance(texto, str) or not texto.strip():
            return _error(400, 'campo_invalido', 'El campo "texto" debe ser texto no vacio.')
        bot = ChatbotHibrido(modelo=modelo_nlp)
        with proceso:
            intent = bot.detectar_intencion(texto)
        origen = 'svm' if bot.ultima_prediccion_svm is not None else 'regla'
        g.componentes = ['svm'] if origen == 'svm' else ['reglas']
        return jsonify({'intencion': intent, 'origen': origen})

    @app.get('/metricas')
    def metricas_endpoint():
        with metricas_lock:
            resumen = {
                ep: {
                    'peticiones': m['peticiones'],
                    'errores': m['errores'],
                    'latencia_media_ms': round(m['suma'] / m['peticiones'], 2),
                    'latencia_maxima_ms': round(m['max'], 2),
                }
                for ep, m in metricas.items()
            }
        return jsonify({'version': VERSION_API, 'endpoints': resumen})

    return app


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    aplicacion = create_app(api_key=os.environ.get('GENERA_API_KEY') or None)
    aplicacion.run(host=API_HOST, port=API_PORT, debug=False)
