"""Pruebas de la interfaz Streamlit con AppTest, contra una API real en un hilo local (dobles, sin modelos)."""
import os
import threading
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from werkzeug.serving import make_server

from api import create_app
from test_api import CNNDoble, SVMFalso

APP = str(Path(__file__).resolve().parent / 'app.py')


class Reloj:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class PruebasApp(unittest.TestCase):
    def setUp(self):
        self.reloj = Reloj()
        self.app = create_app(modelo_nlp=SVMFalso(), clasificador=CNNDoble(), cargar_por_defecto=False,
                              logs_dir=Path(os.environ.get('TEMP', '.')) / 'genera_test_logs_app',
                              tiempo_sesion=60, reloj=self.reloj)
        self.servidor = make_server('127.0.0.1', 0, self.app)
        hilo = threading.Thread(target=self.servidor.serve_forever, daemon=True)
        hilo.start()
        self.addCleanup(self._parar_servidor)
        self._antes = os.environ.get('GENERA_API_URL')
        os.environ['GENERA_API_URL'] = f'http://127.0.0.1:{self.servidor.server_port}'
        self.addCleanup(self._restaurar_url)

    def _parar_servidor(self):
        self.servidor.shutdown()        # primero detener el bucle del hilo
        self.servidor.server_close()    # despues cerrar el socket

    def _restaurar_url(self):
        if self._antes is None:
            os.environ.pop('GENERA_API_URL', None)
        else:
            os.environ['GENERA_API_URL'] = self._antes

    def abrir(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertEqual(list(at.exception), [])
        return at

    def test_api_en_linea_en_barra_lateral(self):
        at = self.abrir()
        self.assertIn('API en línea', at.sidebar.success[0].value)

    def test_flujo_de_texto_y_solicitud(self):
        at = self.abrir()
        at.chat_input[0].set_value('quiero generar publicidad').run()
        at.chat_input[0].set_value('MANGAS').run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.session_state['ultima']['solicitud']['categoria'], 'MANGAS')
        self.assertIsNotNone(at.session_state['sesion_id'])

    def test_botones_segun_estado_y_confirmacion(self):
        at = self.abrir()
        for msg in ['quiero generar publicidad', 'MANGAS', 'precio $199']:
            at.chat_input[0].set_value(msg).run()
        claves = {b.key for b in at.button}
        self.assertIn('btn_si', claves)
        self.assertIn('btn_no', claves)
        self.assertIn('btn_cancelar', claves)
        at.button(key='btn_si').click().run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.session_state['ultima']['estado'], 'finalizado')
        self.assertIn('btn_nueva', {b.key for b in at.button})

    def test_nueva_solicitud_empieza_de_cero(self):
        at = self.abrir()
        for msg in ['quiero generar publicidad', 'MANGAS', 'precio $199', 'si']:
            at.chat_input[0].set_value(msg).run()
        self.assertGreater(len(at.session_state['historial']), 0)
        at.button(key='btn_nueva').click().run()
        self.assertEqual(list(at.exception), [])
        self.assertEqual(at.session_state['historial'], [])
        self.assertIsNone(at.session_state['ultima'])
        self.assertIsNone(at.session_state['sesion_id'])
        self.assertEqual(len(at.chat_message), 0)
        at.chat_input[0].set_value('quiero generar publicidad').run()
        self.assertEqual(len(at.session_state['historial']), 2)  # solo la conversacion nueva

    def test_cancelar_limpia_la_solicitud(self):
        at = self.abrir()
        at.chat_input[0].set_value('quiero generar publicidad').run()
        at.chat_input[0].set_value('MANGAS').run()
        at.button(key='btn_cancelar').click().run()
        self.assertEqual(at.session_state['ultima']['estado'], 'inicio')
        self.assertIsNone(at.session_state['ultima']['solicitud']['categoria'])
        self.assertIn('btn_nueva', {b.key for b in at.button})  # tras cancelar se puede empezar de nuevo

    def test_api_caida_muestra_error_sin_romper(self):
        os.environ['GENERA_API_URL'] = 'http://127.0.0.1:9'  # puerto cerrado
        at = self.abrir()
        self.assertIn('No se pudo conectar', at.sidebar.error[0].value)

    def test_sesion_expirada_abre_nueva_y_avisa(self):
        at = self.abrir()
        at.chat_input[0].set_value('quiero generar publicidad').run()
        sid_anterior = at.session_state['sesion_id']
        self.reloj.t += 61  # supera el tiempo de inactividad de 60 s
        at.chat_input[0].set_value('MANGAS').run()
        self.assertEqual(list(at.exception), [])
        self.assertIsNone(at.session_state['sesion_id'])
        self.assertTrue(any('expiró' in w.value for w in at.warning))
        at.chat_input[0].set_value('quiero generar publicidad').run()
        self.assertIsNotNone(at.session_state['sesion_id'])
        self.assertNotEqual(at.session_state['sesion_id'], sid_anterior)


if __name__ == '__main__':
    unittest.main(verbosity=2)
