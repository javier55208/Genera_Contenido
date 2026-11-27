"""Pruebas de la API Flask con app.test_client(), SIN modelos reales: dobles de SVM y CNN, logs temporales."""
import io
import json
import tempfile
import unittest
from pathlib import Path

from api import create_app
from config import LIMITE_IMAGEN_BYTES
from vision.predecir_imagen import CLASES_ESPERADAS

IMAGEN = b'imagen-de-prueba-secreta'


class SVMFalso:
    def predict(self, textos):
        return ['solicitar_ayuda']  # solo intenciones de la lista blanca del SVM


class SVMRoto:
    def predict(self, textos):
        raise RuntimeError('detalle-interno-secreto')


class CNNDoble:
    def __init__(self, clase='DC_COMICS', probabilidad=0.9, corrupta=b'corrupta'):
        self.clase = clase
        self.probabilidad = probabilidad
        self.corrupta = corrupta
        self.llamadas = 0

    def predecir_detalle(self, datos):
        self.llamadas += 1
        if datos == self.corrupta:
            raise ValueError('imagen danada')
        resto = (1.0 - self.probabilidad) / 2
        probs = {c: (self.probabilidad if c == self.clase else resto) for c in CLASES_ESPERADAS}
        return {'clase': self.clase, 'probabilidades': probs}


def _archivo(datos=IMAGEN):
    return {'imagen': (io.BytesIO(datos), 'portada.png')}


class PruebasAPI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.logs = Path(tmp.name) / 'logs'
        self.reloj_t = 0.0
        self.cnn = CNNDoble()
        self.app = self._app()
        self.client = self.app.test_client()

    def _app(self, **kwargs):
        opciones = dict(modelo_nlp=SVMFalso(), clasificador=self.cnn, cargar_por_defecto=False,
                        logs_dir=self.logs, reloj=lambda: self.reloj_t)
        opciones.update(kwargs)
        return create_app(**opciones)

    def reloj_t_avanza(self, segundos):
        self.reloj_t += segundos

    def crear_sesion(self, client=None):
        r = (client or self.client).post('/sesiones')
        self.assertEqual(r.status_code, 201)
        return r.get_json()['sesion_id']

    def mensaje(self, sid, texto, client=None):
        return (client or self.client).post(f'/sesiones/{sid}/mensajes', json={'mensaje': texto})

    # ---------- /health ----------
    def test_health_con_modelos_cargados(self):
        r = self.client.get('/health')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['estado'], 'ok')
        self.assertEqual(r.get_json()['modelos'], {'nlp': 'cargado', 'cnn': 'cargado'})

    def test_health_sin_cnn_sigue_respondiendo(self):
        app = self._app(clasificador=None)
        r = app.test_client().get('/health')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['estado'], 'degradado')
        self.assertEqual(r.get_json()['modelos']['cnn'], 'no_disponible')

    # ---------- sesiones y mensajes ----------
    def test_crear_sesion(self):
        sid = self.crear_sesion()
        self.assertEqual(len(sid), 32)

    def test_flujo_de_texto_completo(self):
        sid = self.crear_sesion()
        r = self.mensaje(sid, 'quiero generar publicidad')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()['componentes'], ['reglas'])
        self.assertEqual(self.mensaje(sid, 'MANGAS').get_json()['solicitud']['categoria'], 'MANGAS')
        datos = self.mensaje(sid, 'precio $199').get_json()
        self.assertEqual(datos['solicitud']['precio'], 199.0)
        self.assertEqual(datos['estado'], 'confirmar')
        r = self.mensaje(sid, 'si')
        self.assertEqual(r.get_json()['estado'], 'finalizado')
        self.assertNotIn('error', r.get_json())

    def test_mensaje_vacio_400(self):
        sid = self.crear_sesion()
        r = self.mensaje(sid, '   ')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['error']['codigo'], 'entrada_vacia')

    def test_mensaje_campo_invalido_400(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/mensajes', json={'mensaje': 5})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['error']['codigo'], 'campo_invalido')

    def test_cuerpo_no_json_400(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/mensajes', data='no es json', content_type='text/plain')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['error']['codigo'], 'json_invalido')

    def test_sesion_inexistente_404(self):
        r = self.mensaje('0' * 32, 'hola')
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json()['error']['codigo'], 'sesion_no_encontrada')

    # ---------- imagenes en sesion ----------
    def test_imagen_en_sesion_devuelve_propuesta(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/imagen', data=_archivo(), content_type='multipart/form-data')
        self.assertEqual(r.status_code, 200)
        cuerpo = r.get_json()
        self.assertEqual(cuerpo['componentes'], ['cnn'])
        self.assertEqual(cuerpo['prediccion_visual']['clase'], 'DC_COMICS')
        self.assertIn('DC', cuerpo['respuesta'])
        self.assertIsNone(cuerpo['solicitud']['categoria'])

    def test_imagen_requerida_400(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/imagen', data={}, content_type='multipart/form-data')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['error']['codigo'], 'imagen_requerida')

    def test_imagen_vacia_400(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/imagen', data=_archivo(b''), content_type='multipart/form-data')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()['error']['codigo'], 'imagen_vacia')

    def test_imagen_danada_415(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/imagen', data=_archivo(b'corrupta'),
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 415)
        self.assertEqual(r.get_json()['error']['codigo'], 'imagen_invalida')

    def test_imagen_mayor_a_5mb_413(self):
        sid = self.crear_sesion()
        r = self.client.post(f'/sesiones/{sid}/imagen', data=_archivo(b'x' * (LIMITE_IMAGEN_BYTES + 10)),
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()['error']['codigo'], 'archivo_grande')

    def test_imagen_sin_cnn_503(self):
        app = self._app(clasificador=None)
        cliente = app.test_client()
        sid = self.crear_sesion(cliente)
        r = cliente.post(f'/sesiones/{sid}/imagen', data=_archivo(), content_type='multipart/form-data')
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.get_json()['error']['codigo'], 'modelo_no_disponible')

    def test_imagen_sesion_inexistente_404(self):
        r = self.client.post('/sesiones/' + '1' * 32 + '/imagen', data=_archivo(),
                             content_type='multipart/form-data')
        self.assertEqual(r.status_code, 404)

    # ---------- eliminar y aislamiento ----------
    def test_eliminar_sesion(self):
        sid = self.crear_sesion()
        r = self.client.delete(f'/sesiones/{sid}')
        self.assertEqual(r.get_json(), {'eliminada': True})
        self.assertEqual(self.client.delete(f'/sesiones/{sid}').status_code, 404)
        self.assertEqual(self.mensaje(sid, 'hola').status_code, 404)

    def test_sesiones_aisladas(self):
        a = self.crear_sesion()
        b = self.crear_sesion()
        self.client.post(f'/sesiones/{a}/imagen', data=_archivo(), content_type='multipart/form-data')
        plan_b = self.mensaje(b, 'hola').get_json()['plan']
        self.assertTrue(all(p['estado'] == 'pendiente' for p in plan_b))

    # ---------- expiracion y limite ----------
    def test_sesion_expirada_404(self):
        app = self._app(tiempo_sesion=60)
        cliente = app.test_client()
        sid = self.crear_sesion(cliente)
        self.reloj_t_avanza(61)
        self.assertEqual(self.mensaje(sid, 'hola', cliente).status_code, 404)

    def test_limite_de_sesiones_503(self):
        app = self._app(max_sesiones=1)
        cliente = app.test_client()
        self.crear_sesion(cliente)
        r = cliente.post('/sesiones')
        self.assertEqual(r.status_code, 503)
        self.assertEqual(r.get_json()['error']['codigo'], 'capacidad_agotada')

    # ---------- /clasificar ----------
    def test_clasificar_ok(self):
        r = self.client.post('/clasificar', data=_archivo(), content_type='multipart/form-data')
        self.assertEqual(r.status_code, 200)
        cuerpo = r.get_json()
        self.assertEqual(cuerpo['clase'], 'DC_COMICS')
        self.assertEqual(cuerpo['categoria'], 'DC')
        self.assertAlmostEqual(sum(cuerpo['probabilidades'].values()), 1.0, places=3)
        self.assertIn('latencia_ms', cuerpo)

    def test_clasificar_imagen_danada_415(self):
        r = self.client.post('/clasificar', data=_archivo(b'corrupta'), content_type='multipart/form-data')
        self.assertEqual(r.status_code, 415)

    def test_clasificar_sin_imagen_400(self):
        r = self.client.post('/clasificar', data={}, content_type='multipart/form-data')
        self.assertEqual(r.status_code, 400)

    # ---------- /intencion ----------
    def test_intencion_por_regla(self):
        r = self.client.post('/intencion', json={'texto': 'quiero generar publicidad'})
        self.assertEqual(r.get_json(), {'intencion': 'generar_publicidad', 'origen': 'regla'})

    def test_intencion_por_svm(self):
        r = self.client.post('/intencion', json={'texto': 'xyz abc sin reglas'})
        self.assertEqual(r.get_json(), {'intencion': 'solicitar_ayuda', 'origen': 'svm'})

    def test_intencion_campo_invalido_400(self):
        r = self.client.post('/intencion', json={'texto': ''})
        self.assertEqual(r.status_code, 400)

    # ---------- metricas, log, seguridad y errores ----------
    def test_metricas_por_endpoint(self):
        self.client.get('/health')
        self.client.post('/sesiones/' + '2' * 32 + '/mensajes', json={'mensaje': 'hola'})
        r = self.client.get('/metricas').get_json()
        self.assertEqual(r['endpoints']['/health']['peticiones'], 1)
        self.assertEqual(r['endpoints']['/sesiones/<sid>/mensajes']['errores'], 1)
        self.assertGreaterEqual(r['endpoints']['/health']['latencia_maxima_ms'], 0)

    def test_log_sin_imagen_ni_mensaje_completo(self):
        sid = self.crear_sesion()
        self.client.post(f'/sesiones/{sid}/imagen', data=_archivo(), content_type='multipart/form-data')
        contenido = (self.logs / 'api.jsonl').read_text(encoding='utf-8')
        self.assertIn('/sesiones/<sid>/imagen', contenido)
        self.assertNotIn('imagen-de-prueba-secreta', contenido)
        registro = json.loads(contenido.splitlines()[-1])
        self.assertEqual(registro['sesion'], sid[:8])
        self.assertEqual(registro['clase'], 'DC_COMICS')

    def test_clave_api_opcional(self):
        app = self._app(api_key='clave-local')
        cliente = app.test_client()
        self.assertEqual(cliente.get('/health').status_code, 200)
        self.assertEqual(cliente.post('/sesiones').status_code, 401)
        r = cliente.post('/sesiones', headers={'X-API-Key': 'clave-local'})
        self.assertEqual(r.status_code, 201)

    def test_error_interno_no_expone_detalle(self):
        app = self._app(modelo_nlp=SVMRoto())
        r = app.test_client().post('/intencion', json={'texto': 'texto sin regla'})
        self.assertEqual(r.status_code, 500)
        cuerpo = r.get_json()
        self.assertEqual(cuerpo['error']['codigo'], 'error_interno')
        self.assertNotIn('detalle-interno-secreto', json.dumps(cuerpo))

    def test_ruta_inexistente_404(self):
        r = self.client.get('/no-existe')
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.get_json()['error']['codigo'], 'no_encontrado')


if __name__ == '__main__':
    unittest.main(verbosity=2)
