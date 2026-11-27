"""Pruebas funcionales de la API local (paso 5 de la fase 1).

Requiere api.py en marcha (por defecto http://127.0.0.1:5000; variable GENERA_API_URL).
Ejecutar desde la raiz del proyecto, con la API ya iniciada en otra terminal:
    .\\.venv\\Scripts\\python.exe pruebas_funcionales.py

Genera en evidencias_pruebas/proyecto_final/<marca_de_tiempo>/:
    escenarios.csv          detalle de cada paso (codigo HTTP esperado y obtenido, criterio, resultado)
    resumen_escenarios.csv  un renglon por escenario
    resumen.json            recuentos y version de la API
    informe.md              tabla legible para el documento final

No entrena modelos, no modifica resultados y no guarda imagenes: las portadas de prueba son sinteticas.
Los escenarios de sesion expirada por tiempo (30 min) no se esperan aqui; se cubren en test_api.py.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chatbot_multimodal import CLASE_VISUAL_A_CHAT  # noqa: E402
from config import LIMITE_IMAGEN_BYTES  # noqa: E402

API_URL = os.environ.get('GENERA_API_URL', 'http://127.0.0.1:5000').rstrip('/')
API_KEY = os.environ.get('GENERA_API_KEY')
TIMEOUT = 30
CARPETA_SALIDA = ROOT / 'evidencias_pruebas' / 'proyecto_final'


def png_sintetico(color=(180, 40, 40), tamano=(300, 450)) -> bytes:
    buf = io.BytesIO()
    Image.new('RGB', tamano, color).save(buf, format='PNG')
    return buf.getvalue()


class Cliente:
    """Llamadas HTTP a la API. Cada metodo devuelve (codigo_http, cuerpo_json)."""

    def __init__(self):
        self.cabeceras = {'X-API-Key': API_KEY} if API_KEY else {}

    def _pedir(self, metodo, ruta, **kwargs):
        r = requests.request(metodo, API_URL + ruta, headers=self.cabeceras, timeout=TIMEOUT, **kwargs)
        try:
            cuerpo = r.json()
        except ValueError:
            cuerpo = {}
        return r.status_code, cuerpo

    def crear_sesion(self):
        codigo, cuerpo = self._pedir('POST', '/sesiones')
        return cuerpo.get('sesion_id')

    def mensaje(self, sid, texto):
        return self._pedir('POST', f'/sesiones/{sid}/mensajes', json={'mensaje': texto})

    def imagen(self, sid, datos):
        return self._pedir('POST', f'/sesiones/{sid}/imagen',
                           files={'imagen': ('portada.png', datos, 'image/png')})

    def borrar(self, sid):
        return self._pedir('DELETE', f'/sesiones/{sid}')

    def clasificar(self, datos):
        return self._pedir('POST', '/clasificar', files={'imagen': ('portada.png', datos, 'image/png')})

    def intencion(self, texto):
        return self._pedir('POST', '/intencion', json={'texto': texto})

    def health(self):
        return self._pedir('GET', '/health')


@dataclass
class Registro:
    escenario: str
    paso: int
    accion: str
    http_esperado: int
    http_obtenido: int
    criterio: str
    cumple: bool
    detalle: str = ''


@dataclass
class Escenario:
    ident: str
    descripcion: str
    registros: list = field(default_factory=list)

    def paso(self, accion, http_esperado, codigo, cuerpo, criterio, cumple_extra=True):
        cumple = (codigo == http_esperado) and bool(cumple_extra)
        detalle = ''
        if isinstance(cuerpo, dict):
            if 'respuesta' in cuerpo:
                detalle = str(cuerpo['respuesta'])[:120]
            elif 'error' in cuerpo:
                detalle = cuerpo['error'].get('codigo', '')
        self.registros.append(Registro(self.ident, len(self.registros) + 1, accion,
                                       http_esperado, codigo, criterio, cumple, detalle))
        return cuerpo


def _estado(cuerpo):
    return cuerpo.get('estado') if isinstance(cuerpo, dict) else None


def _solicitud(cuerpo):
    return cuerpo.get('solicitud', {}) if isinstance(cuerpo, dict) else {}


def ejecutar_escenarios(c: Cliente) -> list[Escenario]:
    escenarios = []
    img = png_sintetico()

    # E01 texto feliz
    e = Escenario('E01', 'Flujo feliz por texto: MANGAS, precio $199, confirmacion')
    sid = c.crear_sesion()
    cod, b = c.mensaje(sid, 'quiero generar publicidad')
    e.paso('Iniciar solicitud', 200, cod, b, 'estado captura', _estado(b) == 'captura')
    cod, b = c.mensaje(sid, 'MANGAS')
    e.paso('Indicar categoria MANGAS', 200, cod, b, 'categoria MANGAS', _solicitud(b).get('categoria') == 'MANGAS')
    cod, b = c.mensaje(sid, 'precio $199')
    e.paso('Indicar precio $199', 200, cod, b, 'estado confirmar y precio 199',
           _estado(b) == 'confirmar' and _solicitud(b).get('precio') == 199.0)
    cod, b = c.mensaje(sid, 'si')
    e.paso('Confirmar solicitud', 200, cod, b, 'estado finalizado', _estado(b) == 'finalizado')
    c.borrar(sid)
    escenarios.append(e)

    # E02 imagen feliz (la categoria la decide la CNN; se verifica el flujo, no el acierto)
    e = Escenario('E02', 'Flujo feliz por imagen: propuesta de la CNN, confirmacion y precio')
    sid = c.crear_sesion()
    cod, b = c.imagen(sid, img)
    pv = b.get('prediccion_visual') or {}
    sugerida = CLASE_VISUAL_A_CHAT.get(pv.get('clase'))
    e.paso('Subir portada sintetica', 200, cod, b, 'prediccion_visual con clase valida y estado captura',
           sugerida is not None and _estado(b) == 'captura')
    cod, b = c.mensaje(sid, 'si')
    e.paso('Aceptar categoria sugerida', 200, cod, b, 'categoria igual a la sugerida',
           _solicitud(b).get('categoria') == sugerida)
    cod, b = c.mensaje(sid, 'precio $250')
    e.paso('Indicar precio $250', 200, cod, b, 'precio 250', _solicitud(b).get('precio') == 250.0)
    cod, b = c.mensaje(sid, 'si')
    e.paso('Confirmar solicitud', 200, cod, b, 'estado finalizado', _estado(b) == 'finalizado')
    c.borrar(sid)
    escenarios.append(e)

    # E03 correccion de categoria despues de la CNN
    e = Escenario('E03', 'Correccion de categoria: la CNN sugiere y el usuario corrige a OTROS')
    sid = c.crear_sesion()
    cod, b = c.imagen(sid, img)
    e.paso('Subir portada sintetica', 200, cod, b, 'propuesta pendiente', _estado(b) == 'captura')
    cod, b = c.mensaje(sid, 'no')
    e.paso('Rechazar sugerencia', 200, cod, b, 'pide la categoria correcta', 'categoria correcta' in b.get('respuesta', ''))
    cod, b = c.mensaje(sid, 'OTROS')
    e.paso('Indicar categoria OTROS', 200, cod, b, 'categoria OTROS', _solicitud(b).get('categoria') == 'OTROS')
    cod, b = c.mensaje(sid, 'precio $120')
    e.paso('Indicar precio $120', 200, cod, b, 'precio 120', _solicitud(b).get('precio') == 120.0)
    cod, b = c.mensaje(sid, 'si')
    e.paso('Confirmar solicitud', 200, cod, b, 'finalizado con OTROS y 120',
           _estado(b) == 'finalizado' and _solicitud(b).get('categoria') == 'OTROS')
    c.borrar(sid)
    escenarios.append(e)

    # E04 correccion de precio en la confirmacion final
    e = Escenario('E04', 'Correccion de precio: en la confirmacion final se cambia el precio a $180')
    sid = c.crear_sesion()
    c.mensaje(sid, 'quiero generar publicidad')
    c.mensaje(sid, 'MARVEL')
    cod, b = c.mensaje(sid, 'precio $100')
    e.paso('Indicar precio $100', 200, cod, b, 'estado confirmar', _estado(b) == 'confirmar')
    cod, b = c.mensaje(sid, 'no')
    e.paso('Rechazar confirmacion', 200, cod, b, 'pide corregir categoria o precio', 'corregir' in b.get('respuesta', ''))
    cod, b = c.mensaje(sid, 'precio')
    e.paso('Elegir corregir precio', 200, cod, b, 'precio vacio', _solicitud(b).get('precio') is None)
    cod, b = c.mensaje(sid, 'precio $180')
    e.paso('Indicar precio $180', 200, cod, b, 'precio 180', _solicitud(b).get('precio') == 180.0)
    cod, b = c.mensaje(sid, 'si')
    e.paso('Confirmar solicitud', 200, cod, b, 'finalizado con 180', _estado(b) == 'finalizado'
           and _solicitud(b).get('precio') == 180.0)
    c.borrar(sid)
    escenarios.append(e)

    # E05 cancelacion y nuevo inicio
    e = Escenario('E05', 'Cancelacion a mitad de solicitud y nuevo inicio')
    sid = c.crear_sesion()
    c.mensaje(sid, 'quiero generar publicidad')
    c.mensaje(sid, 'DC')
    cod, b = c.mensaje(sid, 'cancelar')
    e.paso('Cancelar', 200, cod, b, 'estado inicio y categoria vacia',
           _estado(b) == 'inicio' and _solicitud(b).get('categoria') is None)
    cod, b = c.mensaje(sid, 'quiero generar publicidad')
    e.paso('Iniciar nueva solicitud', 200, cod, b, 'estado captura', _estado(b) == 'captura')
    c.borrar(sid)
    escenarios.append(e)

    # E06 no reemplazar una categoria registrada
    e = Escenario('E06', 'Imagen con categoria ya registrada: no se reemplaza')
    sid = c.crear_sesion()
    c.mensaje(sid, 'quiero generar publicidad')
    c.mensaje(sid, 'MARVEL')
    cod, b = c.imagen(sid, img)
    e.paso('Subir imagen con categoria registrada', 400, cod, b, 'codigo categoria_registrada',
           b.get('error', {}).get('codigo') == 'categoria_registrada')
    cod, b = c.mensaje(sid, 'precio $199')
    e.paso('Continuar la solicitud', 200, cod, b, 'categoria sigue MARVEL', _solicitud(b).get('categoria') == 'MARVEL')
    c.borrar(sid)
    escenarios.append(e)

    # E07 precios no validos
    e = Escenario('E07', 'Precios no validos: cero y negativo se rechazan sin cambiar el precio')
    sid = c.crear_sesion()
    c.mensaje(sid, 'quiero generar publicidad')
    c.mensaje(sid, 'DC')
    cod, b = c.mensaje(sid, 'precio $0')
    e.paso('Indicar precio $0', 200, cod, b, 'precio sigue vacio', _solicitud(b).get('precio') is None)
    cod, b = c.mensaje(sid, 'precio -50 pesos')
    e.paso('Indicar precio -50', 200, cod, b, 'precio vacio y mensaje de mayor a cero',
           _solicitud(b).get('precio') is None and 'mayor a cero' in b.get('respuesta', ''))
    c.borrar(sid)
    escenarios.append(e)

    # E08 entrada vacia
    e = Escenario('E08', 'Mensaje vacio: error 400 sin cambiar el estado')
    sid = c.crear_sesion()
    cod, b = c.mensaje(sid, '   ')
    e.paso('Enviar mensaje vacio', 400, cod, b, 'codigo entrada_vacia', b.get('error', {}).get('codigo') == 'entrada_vacia')
    c.borrar(sid)
    escenarios.append(e)

    # E09 imagen invalida
    e = Escenario('E09', 'Imagen danada (texto con extension de imagen): error 415 sin cambiar el estado')
    sid = c.crear_sesion()
    cod, b = c.imagen(sid, b'esto no es una imagen')
    e.paso('Subir archivo no imagen', 415, cod, b, 'codigo imagen_invalida', b.get('error', {}).get('codigo') == 'imagen_invalida')
    cod, b = c.mensaje(sid, 'quiero generar publicidad')
    e.paso('Iniciar solicitud despues del error', 200, cod, b, 'estado captura sin datos previos', _estado(b) == 'captura')
    c.borrar(sid)
    escenarios.append(e)

    # E10 imagen mayor a 5 MB
    e = Escenario('E10', 'Imagen mayor a 5 MB: error 413')
    sid = c.crear_sesion()
    cod, b = c.imagen(sid, b'x' * (LIMITE_IMAGEN_BYTES + 1024))
    e.paso('Subir imagen de mas de 5 MB', 413, cod, b, 'codigo archivo_grande', b.get('error', {}).get('codigo') == 'archivo_grande')
    c.borrar(sid)
    escenarios.append(e)

    # E11 sesion eliminada o inexistente
    e = Escenario('E11', 'Sesion eliminada o inexistente: error 404')
    sid = c.crear_sesion()
    c.borrar(sid)
    cod, b = c.mensaje(sid, 'hola')
    e.paso('Enviar mensaje a sesion eliminada', 404, cod, b, 'codigo sesion_no_encontrada',
           b.get('error', {}).get('codigo') == 'sesion_no_encontrada')
    escenarios.append(e)

    # E12 endpoints de apoyo: clasificar y intencion
    e = Escenario('E12', 'Endpoints de apoyo: /clasificar (imagen valida e invalida) y /intencion (regla y SVM)')
    cod, b = c.clasificar(img)
    suma = sum((b.get('probabilidades') or {}).values())
    e.paso('Clasificar portada sintetica', 200, cod, b, 'clase valida y probabilidades suman 1',
           b.get('clase') in CLASE_VISUAL_A_CHAT and abs(suma - 1.0) < 1e-2)
    cod, b = c.clasificar(b'texto')
    e.paso('Clasificar archivo no imagen', 415, cod, b, 'codigo imagen_invalida', b.get('error', {}).get('codigo') == 'imagen_invalida')
    cod, b = c.intencion('quiero generar publicidad')
    e.paso('Intencion por regla', 200, cod, b, 'origen regla', b.get('origen') == 'regla')
    cod, b = c.intencion('xyz abc sin reglas')
    e.paso('Intencion por SVM', 200, cod, b, 'origen svm', b.get('origen') == 'svm')
    escenarios.append(e)

    return escenarios


def escribir(carpeta: Path, escenarios: list[Escenario], info: dict):
    registros = [r for e in escenarios for r in e.registros]
    with (carpeta / 'escenarios.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(Registro.__dataclass_fields__))
        w.writeheader()
        for r in registros:
            w.writerow(r.__dict__)
    resumen = []
    for e in escenarios:
        ok = sum(r.cumple for r in e.registros)
        resumen.append({'escenario': e.ident, 'descripcion': e.descripcion, 'pasos': len(e.registros),
                        'pasos_correctos': ok, 'cumple': int(ok == len(e.registros))})
    with (carpeta / 'resumen_escenarios.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(resumen[0]))
        w.writeheader()
        w.writerows(resumen)
    info.update({'escenarios': len(escenarios),
                 'escenarios_que_cumplen': sum(x['cumple'] for x in resumen),
                 'pasos': len(registros),
                 'pasos_correctos': sum(r.cumple for r in registros)})
    (carpeta / 'resumen.json').write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')

    md = ['# Pruebas funcionales de la API — fase 1', '',
          f"Fecha: {info['fecha']}", f"API: {info['api_url']} (version {info['version_api']}, estado {info['estado_api']})", '',
          f"Escenarios que cumplen: {info['escenarios_que_cumplen']}/{info['escenarios']}",
          f"Pasos correctos: {info['pasos_correctos']}/{info['pasos']}", '',
          '| Escenario | Descripcion | Pasos correctos | Cumple |', '|---|---|---|---|']
    for x in resumen:
        md.append(f"| {x['escenario']} | {x['descripcion']} | {x['pasos_correctos']}/{x['pasos']} | "
                  f"{'Sí' if x['cumple'] else 'No'} |")
    md += ['', '## Detalle por paso', '',
           '| Escenario | Paso | Accion | HTTP esperado | HTTP obtenido | Criterio | Cumple |', '|---|---|---|---|---|---|---|']
    for r in registros:
        md.append(f"| {r.escenario} | {r.paso} | {r.accion} | {r.http_esperado} | {r.http_obtenido} | "
                  f"{r.criterio} | {'Sí' if r.cumple else 'No'} |")
    md += ['', 'Nota: las portadas de prueba son sinteticas. El acierto de la CNN no se mide aqui; '
           'ver metricas_cnn.json y el informe de metricas.']
    (carpeta / 'informe.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    return info


def main() -> int:
    c = Cliente()
    codigo, salud = c.health()
    if codigo != 200:
        print(f'La API no responde correctamente en {API_URL} (codigo {codigo}). Inicia api.py antes de ejecutar.')
        return 2
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    carpeta = CARPETA_SALIDA / stamp
    carpeta.mkdir(parents=True, exist_ok=False)
    escenarios = ejecutar_escenarios(c)
    info = {'fecha': datetime.now().isoformat(timespec='seconds'), 'api_url': API_URL,
            'version_api': salud.get('version'), 'estado_api': salud.get('estado'),
            'carpeta': str(carpeta.relative_to(ROOT))}
    info = escribir(carpeta, escenarios, info)
    print(f"Carpeta: {info['carpeta']}")
    print(f"Escenarios que cumplen: {info['escenarios_que_cumplen']}/{info['escenarios']}")
    print(f"Pasos correctos: {info['pasos_correctos']}/{info['pasos']}")
    return 0 if info['escenarios_que_cumplen'] == info['escenarios'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
