"""Metricas del chatbot y de la API a partir de los logs locales (paso 5 de la fase 1).

Lee:
    logs/api.jsonl              una linea por peticion (endpoint, codigo, latencia, estado, componentes, clase)
    logs/discrepancias.jsonl    una linea por correccion del usuario a una sugerencia de la CNN (sin imagen)
Tambien reune, SIN recalcularlas, las metricas de clasificacion ya existentes:
    nlp/resultados/metricas_nlp.json
    vision/resultados/cnn/metricas_cnn.json

Ejecutar desde la raiz del proyecto:
    .\\.venv\\Scripts\\python.exe analizar_metricas.py

Salida en evidencias_pruebas/proyecto_final/metricas_<marca_de_tiempo>/: metricas.json y metricas.md.
No modifica los logs ni los resultados de entrenamiento.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import LOGS_DIR  # noqa: E402

CARPETA_SALIDA = ROOT / 'evidencias_pruebas' / 'proyecto_final'
METRICAS_NLP = ROOT / 'nlp' / 'resultados' / 'metricas_nlp.json'
METRICAS_CNN = ROOT / 'vision' / 'resultados' / 'cnn' / 'metricas_cnn.json'


def leer_jsonl(ruta: Path):
    """Devuelve (registros, lineas_malformadas). Un archivo inexistente equivale a vacio."""
    registros, malas = [], 0
    if not ruta.is_file():
        return registros, malas
    for linea in ruta.read_text(encoding='utf-8').splitlines():
        if not linea.strip():
            continue
        try:
            registros.append(json.loads(linea))
        except json.JSONDecodeError:
            malas += 1
    return registros, malas


def leer_json(ruta: Path):
    try:
        return json.loads(ruta.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def metricas_api(peticiones: list[dict]) -> dict:
    total = len(peticiones)
    errores = sum(1 for p in peticiones if int(p.get('codigo', 0)) >= 400)
    por_endpoint = defaultdict(list)
    for p in peticiones:
        por_endpoint[p.get('endpoint', 'desconocido')].append(p)
    endpoints = {}
    for ep, items in sorted(por_endpoint.items()):
        lat = [float(i['latencia_ms']) for i in items if i.get('latencia_ms') is not None]
        endpoints[ep] = {
            'peticiones': len(items),
            'errores': sum(1 for i in items if int(i.get('codigo', 0)) >= 400),
            'latencia_media_ms': round(statistics.fmean(lat), 2) if lat else None,
            'latencia_maxima_ms': round(max(lat), 2) if lat else None,
        }
    codigos = Counter(str(p.get('codigo')) for p in peticiones)
    componentes = Counter(c for p in peticiones for c in (p.get('componentes') or []))
    return {
        'peticiones_total': total,
        'errores_total': errores,
        'tasa_errores': round(errores / total, 4) if total else None,
        'peticiones_por_codigo': dict(sorted(codigos.items())),
        'peticiones_por_endpoint': endpoints,
        'componentes_usados': dict(componentes),
    }


def metricas_solicitudes(peticiones: list[dict]) -> dict:
    """Solicitudes completadas: transiciones a 'finalizado' por sesion (los registros sin 'estado' son anteriores al ajuste)."""
    ultimo_estado = {}
    completadas = 0
    con_sesion = set()
    sin_estado = 0
    for p in peticiones:
        sid = p.get('sesion')
        if not sid:
            continue
        con_sesion.add(sid)
        estado = p.get('estado')
        if estado is None:
            sin_estado += 1
            continue
        if estado == 'finalizado' and ultimo_estado.get(sid) != 'finalizado':
            completadas += 1
        ultimo_estado[sid] = estado
    return {
        'solicitudes_completadas': completadas,
        'sesiones_con_actividad': len(con_sesion),
        'registros_sin_estado_anteriores_al_ajuste': sin_estado,
    }


def metricas_discrepancias(discrepancias: list[dict], completadas: int) -> dict:
    por_clase = Counter(d.get('clase_cnn') for d in discrepancias)
    por_categoria = Counter(d.get('categoria_corregida') for d in discrepancias)
    probs = [float(d['probabilidad']) for d in discrepancias if d.get('probabilidad') is not None]
    return {
        'discrepancias_cnn_usuario': len(discrepancias),
        'discrepancias_por_clase_cnn': dict(por_clase),
        'discrepancias_por_categoria_corregida': dict(por_categoria),
        'probabilidad_media_en_discrepancias': round(statistics.fmean(probs), 4) if probs else None,
        'correcciones_por_solicitud': round(len(discrepancias) / completadas, 4) if completadas else None,
        'alcance': ('Solo cuenta correcciones de la sugerencia de la CNN. Las correcciones de precio '
                    'o de categoria escrita por el usuario no se registran en este log.'),
    }


def metricas_clasificacion_existentes() -> dict:
    nlp = leer_json(METRICAS_NLP) or {}
    cnn = leer_json(METRICAS_CNN) or {}
    return {
        'nlp_svm_intenciones': {
            'fuente': 'nlp/resultados/metricas_nlp.json',
            'accuracy_prueba': nlp.get('accuracy_prueba'),
            'f1_macro_prueba': nlp.get('f1_macro_prueba'),
            'ejemplos_prueba': nlp.get('filas_prueba'),
            'nota': 'Datos sinteticos; no son conversaciones reales.',
        },
        'cnn_portadas': {
            'fuente': 'vision/resultados/cnn/metricas_cnn.json',
            'accuracy_prueba': cnn.get('accuracy'),
            'f1_macro_prueba': cnn.get('f1_macro'),
            'precision_macro_prueba': cnn.get('precision_macro'),
            'recall_macro_prueba': cnn.get('recall_macro'),
            'imagenes_prueba': cnn.get('n_test'),
            'nota': 'Linea base de entrenamiento; no se recalculo en esta fase.',
        },
    }


def formatear_md(res: dict) -> str:
    a, s, d, c = res['api'], res['solicitudes'], res['discrepancias'], res['clasificacion']
    lineas = [
        '# Metricas de la fase 1', '',
        f"Fecha de generacion: {res['fecha']}",
        f"Registros de API leidos: {res['fuentes']['api_registros']} (lineas malformadas: {res['fuentes']['api_malformadas']})",
        f"Registros de discrepancias leidos: {res['fuentes']['discrepancias_registros']}", '',
        '## Solicitudes', '',
        f"- Solicitudes completadas (confirmacion final): {s['solicitudes_completadas']}",
        f"- Sesiones con actividad: {s['sesiones_con_actividad']}",
        f"- Registros anteriores al campo de estado (no cuentan para completadas): {s['registros_sin_estado_anteriores_al_ajuste']}", '',
        '## Discrepancias CNN/usuario', '',
        f"- Discrepancias: {d['discrepancias_cnn_usuario']}",
        f"- Correcciones por solicitud completada: {d['correcciones_por_solicitud'] if d['correcciones_por_solicitud'] is not None else 'sin solicitudes completadas'}",
        f"- Probabilidad media de la CNN en discrepancias: {d['probabilidad_media_en_discrepancias'] if d['probabilidad_media_en_discrepancias'] is not None else 'sin datos'}",
        f"- Alcance: {d['alcance']}",
    ]
    if s['registros_sin_estado_anteriores_al_ajuste']:
        lineas.append('- Advertencia: el log incluye ejecuciones anteriores al campo de estado. Las discrepancias '
                      'de esas ejecuciones no tienen solicitud completada asociada, por lo que el cociente por '
                      'solicitud esta sobrestimado y es solo orientativo.')
    lineas += ['',
        '## API', '',
        f"- Peticiones: {a['peticiones_total']}; errores: {a['errores_total']}; tasa de errores: {a['tasa_errores'] if a['tasa_errores'] is not None else 'sin datos'}",
        f"- Componentes usados: {a['componentes_usados']}", '',
        '| Endpoint | Peticiones | Errores | Latencia media (ms) | Latencia maxima (ms) |',
        '|---|---|---|---|---|',
    ]
    for ep, v in a['peticiones_por_endpoint'].items():
        lineas.append(f"| {ep} | {v['peticiones']} | {v['errores']} | {v['latencia_media_ms']} | {v['latencia_maxima_ms']} |")
    lineas += ['', '## Clasificacion (metricas existentes, no recalculadas)', '',
               '| Modelo | Metrica | Valor | Fuente |', '|---|---|---|---|']
    nlp, cnn = c['nlp_svm_intenciones'], c['cnn_portadas']
    lineas += [
        f"| SVM de intenciones | accuracy (prueba) | {nlp['accuracy_prueba']} | {nlp['fuente']} |",
        f"| SVM de intenciones | F1 macro (prueba) | {nlp['f1_macro_prueba']} | {nlp['fuente']} |",
        f"| CNN de portadas | accuracy (prueba) | {cnn['accuracy_prueba']} | {cnn['fuente']} |",
        f"| CNN de portadas | F1 macro (prueba) | {cnn['f1_macro_prueba']} | {cnn['fuente']} |",
        '', 'Nota: las metricas del chatbot y de la API son de uso local; no sustituyen las de clasificacion.',
    ]
    return '\n'.join(lineas) + '\n'


def main() -> int:
    peticiones, malas_api = leer_jsonl(LOGS_DIR / 'api.jsonl')
    discrepancias, _ = leer_jsonl(LOGS_DIR / 'discrepancias.jsonl')
    solicitudes = metricas_solicitudes(peticiones)
    res = {
        'fecha': datetime.now().isoformat(timespec='seconds'),
        'fuentes': {
            'api_registros': len(peticiones),
            'api_malformadas': malas_api,
            'discrepancias_registros': len(discrepancias),
            'ruta_logs': str(LOGS_DIR),
        },
        'api': metricas_api(peticiones),
        'solicitudes': solicitudes,
        'discrepancias': metricas_discrepancias(discrepancias, solicitudes['solicitudes_completadas']),
        'clasificacion': metricas_clasificacion_existentes(),
    }
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    carpeta = CARPETA_SALIDA / f'metricas_{stamp}'
    carpeta.mkdir(parents=True, exist_ok=False)
    (carpeta / 'metricas.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    (carpeta / 'metricas.md').write_text(formatear_md(res), encoding='utf-8')
    print(f'Carpeta: {carpeta.relative_to(ROOT)}')
    print(f"Solicitudes completadas: {solicitudes['solicitudes_completadas']}")
    print(f"Discrepancias CNN/usuario: {res['discrepancias']['discrepancias_cnn_usuario']}")
    print(f"Peticiones de API: {res['api']['peticiones_total']} (errores: {res['api']['errores_total']})")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
