"""Interfaz Streamlit (fase 1, local): cliente de la API Flask. No carga modelos.

Ejecutar (PowerShell, raiz del proyecto, con api.py ya en marcha):
    .\\.venv\\Scripts\\streamlit.exe run app.py
URL de la API: st.secrets["API_URL"] o variable GENERA_API_URL (por defecto http://127.0.0.1:5000).
Clave opcional: variable GENERA_API_KEY (se envia como X-API-Key).
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st
from PIL import UnidentifiedImageError

API_URL_DEFECTO = 'http://127.0.0.1:5000'
TIMEOUT_SEG = 15
TIPOS_IMAGEN = ['jpg', 'jpeg', 'png', 'webp', 'bmp']
RAIZ = Path(__file__).resolve().parent
METRICAS_NLP = RAIZ / 'nlp' / 'resultados' / 'metricas_nlp.json'
METRICAS_CNN = RAIZ / 'vision' / 'resultados' / 'cnn' / 'metricas_cnn.json'
ICONO_PASO = {'hecho': '✅', 'en_curso': '⏳', 'pendiente': '⬜'}
NOMBRE_PASO = {
    'obtener_categoria': 'Obtener categoría',
    'confirmar_categoria': 'Confirmar categoría',
    'obtener_precio': 'Indicar precio',
    'confirmacion_final': 'Confirmación final',
}

st.set_page_config(page_title='Asistente de portadas', page_icon='💥', layout='wide')


class ErrorAPI(Exception):
    def __init__(self, mensaje, status=None):
        super().__init__(mensaje)
        self.status = status


def url_api():
    try:
        if 'API_URL' in st.secrets:
            return str(st.secrets['API_URL'])
    except Exception:
        pass
    return os.environ.get('GENERA_API_URL', API_URL_DEFECTO)


def clave_api():
    """Clave de la API: primero st.secrets (Streamlit Cloud), luego la variable GENERA_API_KEY (local)."""
    try:
        if 'GENERA_API_KEY' in st.secrets:
            return str(st.secrets['GENERA_API_KEY'])
    except Exception:
        pass
    return os.environ.get('GENERA_API_KEY')


def llamar(metodo, ruta, **kwargs):
    """Una llamada a la API con timeout. Convierte cualquier fallo en ErrorAPI con mensaje para el usuario."""
    base = url_api().rstrip('/')
    cabeceras = {}
    clave = clave_api()
    if clave:
        cabeceras['X-API-Key'] = clave
    try:
        r = requests.request(metodo, base + ruta, headers=cabeceras, timeout=TIMEOUT_SEG, **kwargs)
    except requests.Timeout:
        raise ErrorAPI('La API tardó más de 15 segundos. Intenta de nuevo.')
    except requests.RequestException:
        raise ErrorAPI(f'No se pudo conectar con la API en {base}. Verifica que api.py esté en ejecución.')
    try:
        datos = r.json()
    except ValueError:
        datos = {}
    if r.status_code >= 400:
        error = datos.get('error', {}) if isinstance(datos, dict) else {}
        raise ErrorAPI(error.get('mensaje', 'La API devolvió un error inesperado.'), r.status_code)
    return datos


def sesion_activa():
    if not st.session_state.get('sesion_id'):
        st.session_state['sesion_id'] = llamar('POST', '/sesiones')['sesion_id']
    return st.session_state['sesion_id']


def enviar(tipo, **datos):
    """Envia un mensaje o una imagen a la sesion activa.

    Si la sesion expiro (404) se abre una nueva y se avisa; no se reenvia el mensaje,
    para no repetir una confirmacion sin que el usuario la vuelva a pedir.
    """
    sid = sesion_activa()
    try:
        if tipo == 'texto':
            return llamar('POST', f'/sesiones/{sid}/mensajes', json={'mensaje': datos['mensaje']})
        return llamar('POST', f'/sesiones/{sid}/imagen',
                      files={'imagen': (datos['nombre'], datos['contenido'])})
    except ErrorAPI as e:
        if e.status == 404:
            st.session_state['sesion_id'] = None
            st.session_state['ultima'] = None
            st.session_state['aviso'] = ('La sesión expiró o ya no existe. Abrí una nueva sesión; '
                                         'vuelve a enviar tu mensaje o tu imagen.')
        raise


def enviar_texto(texto):
    st.session_state['historial'].append(('user', texto))
    try:
        r = enviar('texto', mensaje=texto)
    except ErrorAPI as e:
        st.session_state['historial'].append(('error', str(e)))
        return
    st.session_state['ultima'] = r
    st.session_state['historial'].append(('assistant', r['respuesta']))


def nueva_solicitud():
    """Empieza de cero: borra la conversacion, la respuesta anterior y la portada; la proxima accion abre sesion nueva."""
    st.session_state['historial'] = []
    st.session_state['ultima'] = None
    st.session_state['sesion_id'] = None
    st.session_state['aviso'] = None
    st.session_state['version_subida'] += 1  # cambia la clave del cargador y lo vacia


def botones_del_estado(ultima):
    """Botones segun el plan del agente; el chat sigue disponible para escribir.

    Un mensaje None indica el boton 'Nueva solicitud' (reinicia la interfaz, no envia texto).
    """
    if not ultima:
        return []
    if ultima['estado'] == 'finalizado':
        return [('Otra portada, por favor', None)]
    plan = {p['paso']: p['estado'] for p in ultima['plan']}
    botones = []
    if plan.get('confirmar_categoria') == 'en_curso' or plan.get('confirmacion_final') == 'en_curso':
        botones += [('Sí', 'si'), ('No', 'no')]
    if any(e in ('en_curso', 'hecho') for e in plan.values()):
        botones.append(('Cancelar', 'cancelar'))
    elif st.session_state['historial']:
        # Solicitud cancelada o sin pasos activos: ofrecer empezar de cero.
        botones.append(('Otra portada, por favor', None))
    return botones


@st.cache_data(show_spinner=False)
def leer_metricas(ruta):
    try:
        return json.loads(Path(ruta).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def barra_probabilidades(prediccion):
    st.info('Esta es una sugerencia de nuestro lector de portadas. Tú decides la categoría.')
    for clase, p in sorted(prediccion['probabilidades'].items(), key=lambda kv: -kv[1]):
        st.progress(float(p), text=f'{clase}: {p:.0%}')


# ---------- estado de la sesion (solo lo necesario) ----------
st.session_state.setdefault('sesion_id', None)
st.session_state.setdefault('historial', [])
st.session_state.setdefault('ultima', None)
st.session_state.setdefault('aviso', None)
st.session_state.setdefault('version_subida', 0)

# ---------- barra lateral ----------
with st.sidebar:
    st.header('¿Todo listo?')
    try:
        salud = llamar('GET', '/health')
        if salud['estado'] == 'ok':
            st.success('API en línea. ¡Todo listo para revisar tu portada!')
        else:
            st.warning(f'API en línea con modelos degradados: {salud["modelos"]}')
    except ErrorAPI as e:
        st.error(str(e))

    ultima = st.session_state['ultima']
    st.subheader('Tu solicitud, paso a paso')
    if ultima:
        for paso in ultima['plan']:
            st.write(f"{ICONO_PASO[paso['estado']]} {NOMBRE_PASO[paso['paso']]}")
        st.subheader('Lo que llevas')
        st.write(f"Categoría: **{ultima['solicitud']['categoria'] or '—'}**")
        precio = ultima['solicitud']['precio']
        st.write(f"Precio: **{'$' + format(precio, '.2f') if precio is not None else '—'}**")
    else:
        st.caption('Todavía no empezaste. Sube una portada para comenzar.')

    st.subheader('Cuidamos tus portadas')
    st.caption('Tus portadas se revisan al momento y no se guardan. '
               'Tampoco guardamos tus conversaciones completas.')

# ---------- pestañas ----------
tab_asistente, tab_acerca = st.tabs(['Asistente', 'Cómo funciona'])

with tab_asistente:
    col_imagen, col_chat = st.columns([1, 1.3])

    with col_imagen:
        st.subheader('1. Sube tu portada')
        subida = st.file_uploader('Elige una portada de tu colección', type=TIPOS_IMAGEN,
                                  key=f"subida_{st.session_state['version_subida']}")
        if subida is not None:
            try:
                st.image(subida, width=260)
            except (UnidentifiedImageError, OSError, ValueError):
                # La vista previa no puede leer el archivo; el analisis lo rechazara la API (415).
                st.error('Ese archivo no parece una imagen. Prueba con JPG, PNG, WEBP o BMP.')
        if st.button('¡Revisar portada!', disabled=subida is None, type='primary'):
            with st.spinner('Revisando la portada…'):
                try:
                    r = enviar('imagen', nombre=subida.name, contenido=subida.getvalue())
                    st.session_state['ultima'] = r
                    st.session_state['historial'].append(('assistant', r['respuesta']))
                except ErrorAPI as e:
                    st.error(str(e))
        if st.session_state['ultima'] and st.session_state['ultima'].get('prediccion_visual'):
            barra_probabilidades(st.session_state['ultima']['prediccion_visual'])

    with col_chat:
        st.subheader('2. Platica con el asistente')
        texto = st.chat_input('Escribe aquí, por ejemplo: MANGAS, precio $199 o sí')
        if texto:
            enviar_texto(texto)
        if st.session_state['aviso']:
            st.warning(st.session_state['aviso'])
            st.session_state['aviso'] = None

        for rol, contenido in st.session_state['historial']:
            if rol == 'error':
                st.chat_message('assistant').error(contenido)
            else:
                st.chat_message(rol).write(contenido)

        botones = botones_del_estado(st.session_state['ultima'])
        if botones:
            columnas = st.columns(len(botones))
            for col, (etiqueta, mensaje) in zip(columnas, botones):
                if mensaje is None:
                    col.button(etiqueta, key='btn_nueva', on_click=nueva_solicitud)
                else:
                    col.button(etiqueta, key=f'btn_{mensaje}', on_click=enviar_texto, args=(mensaje,))

with tab_acerca:
    st.header('Qué tan bien funciona')
    st.write('Estas cifras salen de las pruebas que hicimos antes de publicar la aplicación.')
    nlp = leer_metricas(METRICAS_NLP)
    cnn = leer_metricas(METRICAS_CNN)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader('Chatbot (SVM de intenciones)')
        if nlp:
            st.metric('Accuracy (prueba sintética)', f"{nlp['accuracy_prueba']:.1%}")
            st.metric('F1 macro (prueba sintética)', f"{nlp['f1_macro_prueba']:.1%}")
            st.caption(f"Fuente: nlp/resultados/metricas_nlp.json · {nlp['filas_prueba']} ejemplos sintéticos")
        else:
            st.warning('No se encontró nlp/resultados/metricas_nlp.json en esta copia.')
    with c2:
        st.subheader('Portadas (CNN EfficientNet-B0)')
        if cnn:
            st.metric('Accuracy (prueba)', f"{cnn['accuracy']:.1%}")
            st.metric('F1 macro (prueba)', f"{cnn['f1_macro']:.1%}")
            st.caption(f"Fuente: vision/resultados/cnn/metricas_cnn.json · {cnn['n_test']} imágenes de prueba")
        else:
            st.warning('No se encontró vision/resultados/cnn/metricas_cnn.json en esta copia.')

    st.subheader('Limitaciones')
    st.markdown(
        '- Los datos del chatbot son sintéticos; no son conversaciones reales.\n'
        '- La CNN distingue solo tres clases (MANGAS, DC_COMICS, MARVEL_COMICS). OTROS se elige a mano.\n'
        '- El profesor señaló que un desempeño por debajo de 70 % es poco confiable; la línea base está en 60 %.\n'
        '- La confianza de la CNN no está calibrada; el umbral de decisión aún no se fija con validación.\n'
        '- La app no genera anuncios ni modifica WooCommerce; solo registra la solicitud.'
    )

    st.subheader('Uso de la API en esta sesión del servidor')
    try:
        metricas = llamar('GET', '/metricas')
        filas = [{'endpoint': ep, **valores} for ep, valores in metricas['endpoints'].items()]
        if filas:
            st.dataframe(filas, hide_index=True)
        else:
            st.caption('Aún no hay peticiones registradas.')
    except ErrorAPI as e:
        st.error(str(e))
