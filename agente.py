"""Agente coordinador hibrido (fase 1).

Capa reactiva: validaciones que responden sin cambiar el estado y cancelacion en cualquier paso.
Capa deliberativa: plan explicito de cuatro pasos, derivado del estado real del chatbot:
    obtener_categoria -> confirmar_categoria -> obtener_precio -> confirmacion_final
Envuelve ChatbotMultimodal (v0.3) sin reescribirlo. La CNN solo sugiere; el usuario confirma.
"""
import json
import time
from datetime import datetime
from pathlib import Path

from chatbot_multimodal import CLASE_VISUAL_A_CHAT
from config import LIMITE_IMAGEN_BYTES, LOGS_DIR, UMBRAL_CNN

PASOS = ('obtener_categoria', 'confirmar_categoria', 'obtener_precio', 'confirmacion_final')

MENSAJE_CATEGORIA_REGISTRADA = ('Ya hay una categoria registrada. Para evitar reemplazarla sin permiso, '
                                'escribe cancelar y comienza una nueva solicitud antes de analizar otra imagen.')


class AgenteCoordinador:
    def __init__(self, bot, clasificador, sesion_id='', umbral=None, ruta_discrepancias=None):
        self.bot = bot                      # ChatbotMultimodal
        self.clasificador = clasificador    # ClasificadorPortadas (o doble con predecir_detalle)
        self.sesion_id = sesion_id or ''
        self.umbral = UMBRAL_CNN if umbral is None else umbral
        self.ruta_discrepancias = (Path(ruta_discrepancias) if ruta_discrepancias
                                   else LOGS_DIR / 'discrepancias.jsonl')
        self._sugerencia = None             # ultima propuesta de la CNN pendiente de confirmar

    # ---------- entrada principal ----------
    def procesar(self, observacion):
        """observacion: {'tipo': 'texto', 'mensaje': str} o {'tipo': 'imagen', 'datos': bytes}."""
        inicio = time.perf_counter()
        if observacion.get('tipo') == 'imagen':
            resultado = self._procesar_imagen(observacion.get('datos'))
        else:
            resultado = self._procesar_texto(observacion.get('mensaje'))
        resultado.update({
            'sesion_id': self.sesion_id,
            'estado': self.bot.estado,
            'plan': self.plan(),
            'solicitud': {
                'categoria': self.bot.categoria,
                'precio': float(self.bot.precio) if self.bot.precio is not None else None,
            },
            'latencia_ms': round((time.perf_counter() - inicio) * 1000, 2),
        })
        return resultado

    # ---------- capa reactiva ----------
    def _procesar_texto(self, mensaje):
        if not isinstance(mensaje, str) or not mensaje.strip():
            return self._error('entrada_vacia', 'Escribe un mensaje o envia una imagen.')
        self.bot.ultima_prediccion_svm = None
        respuesta = self.bot.responder(mensaje)
        componentes = ['reglas']
        if self.bot.ultima_prediccion_svm is not None:
            componentes.append('svm')
        self._cerrar_sugerencia()
        return {'respuesta': respuesta, 'error': None, 'componentes': componentes, 'prediccion_visual': None}

    def _procesar_imagen(self, datos):
        if not isinstance(datos, (bytes, bytearray)) or len(datos) == 0:
            return self._error('imagen_vacia', 'La imagen esta vacia.')
        if len(datos) > LIMITE_IMAGEN_BYTES:
            return self._error('imagen_grande', 'La imagen supera el limite de 5 MB.')
        if self.bot.estado != 'finalizado' and self.bot.categoria is not None:
            return self._error('categoria_registrada', MENSAJE_CATEGORIA_REGISTRADA)
        if self.bot.categoria_visual_pendiente is not None or self.bot.esperando_correccion_visual:
            return self._error('propuesta_pendiente',
                               'Primero confirma o corrige la categoria visual pendiente.')
        try:
            deteccion = self.clasificador.predecir_detalle(bytes(datos))
        except ValueError:
            return self._error('imagen_invalida', 'No se pudo leer la imagen; usa JPG, PNG, WEBP o BMP.')
        except (FileNotFoundError, OSError, RuntimeError):
            return self._error('modelo_no_disponible', 'El modelo de imagen no esta disponible.')

        # Solo despues de una prediccion valida se toca el estado (no reciclar datos de la solicitud anterior).
        if self.bot.estado == 'finalizado':
            self.bot._reiniciar_solicitud()

        clase = deteccion['clase']
        probabilidad = float(deteccion['probabilidades'][clase])
        visual = {'clase': clase, 'probabilidad': round(probabilidad, 4),
                  'probabilidades': {k: round(v, 4) for k, v in deteccion['probabilidades'].items()}}

        if probabilidad < self.umbral:
            self._sugerencia = None
            respuesta = (f'La CNN tiene poca confianza ({probabilidad:.0%}), asi que no propongo categoria. '
                         + self.bot.pedir_categoria_manual())
        else:
            respuesta = self.bot.proponer_categoria_visual(clase)
            if self.bot.categoria_visual_pendiente is not None:
                self._sugerencia = {'clase': clase, 'probabilidad': probabilidad,
                                    'categoria': CLASE_VISUAL_A_CHAT[clase]}
            else:
                self._sugerencia = None
        return {'respuesta': respuesta, 'error': None, 'componentes': ['cnn'], 'prediccion_visual': visual}

    @staticmethod
    def _error(codigo, mensaje):
        return {'respuesta': mensaje, 'error': {'codigo': codigo, 'mensaje': mensaje},
                'componentes': [], 'prediccion_visual': None}

    # ---------- deteccion de discrepancias CNN/usuario ----------
    def _cerrar_sugerencia(self):
        if self._sugerencia is None:
            return
        if not self.bot.activo:
            self._sugerencia = None  # cancelada o finalizada
            return
        if self.bot.categoria is None:
            return  # el usuario aun no responde a la sugerencia
        if self.bot.categoria != self._sugerencia['categoria']:
            self._registrar_discrepancia(self.bot.categoria)
        self._sugerencia = None

    def _registrar_discrepancia(self, categoria_corregida):
        """Registra la correccion del usuario. Nunca guarda la imagen."""
        registro = {
            'fecha': datetime.now().isoformat(timespec='seconds'),
            'clase_cnn': self._sugerencia['clase'],
            'probabilidad': round(self._sugerencia['probabilidad'], 4),
            'categoria_corregida': categoria_corregida,
            'sesion': self.sesion_id[:8],
        }
        self.ruta_discrepancias.parent.mkdir(parents=True, exist_ok=True)
        with self.ruta_discrepancias.open('a', encoding='utf-8') as f:
            f.write(json.dumps(registro, ensure_ascii=False) + '\n')

    # ---------- capa deliberativa ----------
    def plan(self):
        """Estado de cada paso, derivado del chatbot (no se guarda por separado)."""
        b = self.bot
        if b.estado == 'finalizado':
            return [{'paso': p, 'estado': 'hecho'} for p in PASOS]
        sugerencia_pendiente = b.categoria_visual_pendiente is not None or b.esperando_correccion_visual
        cat = b.categoria is not None
        prec = b.precio is not None

        if cat or b.categoria_visual_pendiente is not None:
            obtener = 'hecho'
        elif b.activo:
            obtener = 'en_curso'
        else:
            obtener = 'pendiente'

        if sugerencia_pendiente:
            confirmar = 'en_curso'
        elif cat:
            confirmar = 'hecho'
        else:
            confirmar = 'pendiente'

        if prec:
            precio = 'hecho'
        elif cat and b.activo and not sugerencia_pendiente:
            precio = 'en_curso'
        else:
            precio = 'pendiente'

        final = 'en_curso' if b.estado == 'confirmar' else 'pendiente'
        estados = (obtener, confirmar, precio, final)
        return [{'paso': p, 'estado': e} for p, e in zip(PASOS, estados)]
