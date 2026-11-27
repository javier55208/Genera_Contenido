"""Pruebas del agente coordinador SIN modelos reales: dobles de CNN y SVM, logs en carpeta temporal."""
import json
import tempfile
import unittest
from pathlib import Path

from agente import AgenteCoordinador
from chatbot_multimodal import ChatbotMultimodal
from config import LIMITE_IMAGEN_BYTES
from vision.predecir_imagen import CLASES_ESPERADAS

IMAGEN = b'imagen-falsa-para-pruebas'


class SVMFalso:
    def predict(self, textos):
        return ['cancelar']  # nunca debe autorizar acciones sensibles


class CNNDoble:
    """Devuelve probabilidades fijas: la clase indicada tiene 'probabilidad' y las otras se reparten."""

    def __init__(self, clase='DC_COMICS', probabilidad=0.9, error=None):
        self.clase = clase
        self.probabilidad = probabilidad
        self.error = error
        self.llamadas = 0

    def predecir_detalle(self, datos):
        self.llamadas += 1
        if self.error is not None:
            raise self.error
        resto = (1.0 - self.probabilidad) / 2
        probs = {c: (self.probabilidad if c == self.clase else resto) for c in CLASES_ESPERADAS}
        return {'clase': self.clase, 'probabilidades': probs}


class PruebasAgente(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = self.dir / 'discrepancias.jsonl'

    def agente(self, cnn=None, umbral=0.0, sesion='abcdef1234567890'):
        cnn = cnn or CNNDoble()
        bot = ChatbotMultimodal(modelo=SVMFalso(), clasificador=cnn)
        return AgenteCoordinador(bot, cnn, sesion_id=sesion, umbral=umbral,
                                 ruta_discrepancias=self.log), cnn

    @staticmethod
    def texto(msg):
        return {'tipo': 'texto', 'mensaje': msg}

    @staticmethod
    def imagen(datos=IMAGEN):
        return {'tipo': 'imagen', 'datos': datos}

    @staticmethod
    def estados(r):
        return [p['estado'] for p in r['plan']]

    # ---------- capa deliberativa: plan completo ----------
    def test_plan_completo_de_imagen_a_confirmacion_final(self):
        ag, _ = self.agente()
        r = ag.procesar(self.imagen())
        self.assertEqual(self.estados(r), ['hecho', 'en_curso', 'pendiente', 'pendiente'])
        self.assertIn('DC', r['respuesta'])
        self.assertIsNone(r['solicitud']['categoria'])

        r = ag.procesar(self.texto('si'))
        self.assertEqual(self.estados(r), ['hecho', 'hecho', 'en_curso', 'pendiente'])
        self.assertEqual(r['solicitud']['categoria'], 'DC')

        r = ag.procesar(self.texto('precio $199'))
        self.assertEqual(self.estados(r), ['hecho', 'hecho', 'hecho', 'en_curso'])
        self.assertEqual(r['solicitud']['precio'], 199.0)

        r = ag.procesar(self.texto('si'))
        self.assertEqual(r['estado'], 'finalizado')
        self.assertEqual(self.estados(r), ['hecho'] * 4)
        self.assertIsNone(r['error'])

    def test_no_en_confirmacion_final_vuelve_a_corregir(self):
        ag, _ = self.agente()
        ag.procesar(self.imagen())
        ag.procesar(self.texto('si'))
        ag.procesar(self.texto('precio $199'))
        r = ag.procesar(self.texto('no'))
        self.assertIn('corregir', r['respuesta'].lower())
        r = ag.procesar(self.texto('precio'))
        self.assertEqual(self.estados(r), ['hecho', 'hecho', 'en_curso', 'pendiente'])
        self.assertIsNone(r['solicitud']['precio'])

    def test_nueva_imagen_tras_finalizar_inicia_otra_solicitud(self):
        ag, cnn = self.agente()
        ag.procesar(self.imagen())
        ag.procesar(self.texto('si'))
        ag.procesar(self.texto('precio $199'))
        ag.procesar(self.texto('si'))
        r = ag.procesar(self.imagen())
        self.assertIsNone(r['error'])
        self.assertIsNone(r['solicitud']['categoria'])
        self.assertIsNone(r['solicitud']['precio'])
        self.assertEqual(cnn.llamadas, 2)

    # ---------- cancelar desde cada paso ----------
    def test_cancelar_desde_cada_paso(self):
        escenarios = {
            'inicio': [],
            'propuesta_visual': [self.imagen()],
            'categoria_confirmada': [self.imagen(), self.texto('si')],
            'confirmacion_final': [self.imagen(), self.texto('si'), self.texto('precio $199')],
        }
        for nombre, pasos in escenarios.items():
            with self.subTest(paso=nombre):
                ag, _ = self.agente()
                for p in pasos:
                    ag.procesar(p)
                r = ag.procesar(self.texto('cancelar'))
                self.assertEqual(self.estados(r), ['pendiente'] * 4)
                self.assertEqual(r['estado'], 'inicio')
                self.assertIsNone(r['solicitud']['categoria'])
                self.assertIsNone(r['solicitud']['precio'])

    # ---------- politica de confianza ----------
    def test_baja_confianza_no_propone_categoria(self):
        ag, _ = self.agente(cnn=CNNDoble(probabilidad=0.4), umbral=0.6)
        r = ag.procesar(self.imagen())
        self.assertIn('poca confianza', r['respuesta'])
        self.assertIsNone(ag.bot.categoria_visual_pendiente)
        self.assertIsNone(ag.bot.categoria)
        self.assertEqual(self.estados(r)[0], 'en_curso')

        r = ag.procesar(self.texto('MANGAS'))
        self.assertEqual(r['solicitud']['categoria'], 'MANGAS')
        self.assertFalse(self.log.exists())  # no hubo sugerencia que contrastar

    def test_confianza_suficiente_propone(self):
        ag, _ = self.agente(cnn=CNNDoble(probabilidad=0.9), umbral=0.6)
        r = ag.procesar(self.imagen())
        self.assertIn('sugiere', r['respuesta'])
        self.assertEqual(ag.bot.categoria_visual_pendiente, 'DC')

    # ---------- discrepancias CNN/usuario ----------
    def test_coincidencia_no_registra_discrepancia(self):
        ag, _ = self.agente()
        ag.procesar(self.imagen())
        ag.procesar(self.texto('si'))
        self.assertFalse(self.log.exists())

    def test_discrepancia_se_registra_sin_imagen(self):
        ag, _ = self.agente(sesion='abcdef1234567890')
        ag.procesar(self.imagen(b'BYTES-DE-IMAGEN-SECRETOS'))
        ag.procesar(self.texto('no'))
        ag.procesar(self.texto('MANGAS'))
        lineas = self.log.read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lineas), 1)
        registro = json.loads(lineas[0])
        self.assertEqual(set(registro), {'fecha', 'clase_cnn', 'probabilidad', 'categoria_corregida', 'sesion'})
        self.assertEqual(registro['clase_cnn'], 'DC_COMICS')
        self.assertEqual(registro['probabilidad'], 0.9)
        self.assertEqual(registro['categoria_corregida'], 'MANGAS')
        self.assertEqual(registro['sesion'], 'abcdef12')
        self.assertNotIn('BYTES', lineas[0])

    # ---------- capa reactiva ----------
    def test_entrada_vacia_no_cambia_estado(self):
        ag, _ = self.agente()
        ag.procesar(self.imagen())
        antes = ag.bot.categoria_visual_pendiente
        r = ag.procesar(self.texto('   '))
        self.assertEqual(r['error']['codigo'], 'entrada_vacia')
        self.assertEqual(ag.bot.categoria_visual_pendiente, antes)

    def test_imagenes_invalidas_no_cambian_estado(self):
        casos = {
            'imagen_vacia': (b'', None),
            'imagen_grande': (b'x' * (LIMITE_IMAGEN_BYTES + 1), None),
            'imagen_invalida': (IMAGEN, ValueError('dañada')),
            'modelo_no_disponible': (IMAGEN, FileNotFoundError('sin modelo')),
        }
        for codigo, (datos, error) in casos.items():
            with self.subTest(codigo=codigo):
                ag, cnn = self.agente(cnn=CNNDoble(error=error))
                r = ag.procesar(self.imagen(datos))
                self.assertEqual(r['error']['codigo'], codigo)
                self.assertEqual(r['estado'], 'inicio')
                self.assertIsNone(ag.bot.categoria_visual_pendiente)
                self.assertEqual(self.estados(r), ['pendiente'] * 4)

    def test_no_reemplaza_categoria_registrada(self):
        ag, cnn = self.agente()
        ag.procesar(self.imagen())
        ag.procesar(self.texto('si'))
        r = ag.procesar(self.imagen())
        self.assertEqual(r['error']['codigo'], 'categoria_registrada')
        self.assertEqual(r['solicitud']['categoria'], 'DC')
        self.assertEqual(cnn.llamadas, 1)

    def test_propuesta_pendiente_bloquea_otra_imagen(self):
        ag, cnn = self.agente()
        ag.procesar(self.imagen())
        r = ag.procesar(self.imagen())
        self.assertEqual(r['error']['codigo'], 'propuesta_pendiente')
        self.assertEqual(cnn.llamadas, 1)

    def test_precio_no_positivo_no_cambia_precio(self):
        ag, _ = self.agente()
        ag.procesar(self.imagen())
        ag.procesar(self.texto('si'))
        r = ag.procesar(self.texto('-5'))
        self.assertIsNone(r['solicitud']['precio'])
        self.assertEqual(r['solicitud']['categoria'], 'DC')
        self.assertIsNone(r['error'])

    # ---------- formato de respuesta ----------
    def test_formato_de_respuesta(self):
        ag, _ = self.agente()
        r = ag.procesar(self.imagen())
        self.assertEqual(
            set(r),
            {'respuesta', 'error', 'componentes', 'prediccion_visual', 'sesion_id',
             'estado', 'plan', 'solicitud', 'latencia_ms'})
        self.assertEqual(r['componentes'], ['cnn'])
        self.assertEqual(r['prediccion_visual']['clase'], 'DC_COMICS')
        self.assertEqual(r['sesion_id'], 'abcdef1234567890')


if __name__ == '__main__':
    unittest.main(verbosity=2)
