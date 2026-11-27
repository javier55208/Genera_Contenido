"""Pruebas de predecir_detalle con una CNN de prueba (sin checkpoint local ni descargas)."""
import io
import math
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torchvision.models import EfficientNet_B0_Weights

from predecir_imagen import CLASES_ESPERADAS, ClasificadorPortadas


class CNNFalsa(nn.Module):
    """Devuelve siempre los mismos logits; la clase esperada es la de mayor logit (DC_COMICS)."""

    def forward(self, x):
        return torch.tensor([[0.2, 2.0, -1.0]]).repeat(x.shape[0], 1)


def _clasificador_de_prueba():
    c = ClasificadorPortadas(modelo_path='no_existe.pth')
    c.modelo = CNNFalsa()
    c.modelo.eval()
    c.transformacion = EfficientNet_B0_Weights.DEFAULT.transforms()
    c.clases = CLASES_ESPERADAS
    return c


def _png_bytes(color=(200, 30, 30)):
    buf = io.BytesIO()
    Image.new('RGB', (64, 48), color).save(buf, format='PNG')
    return buf.getvalue()


class TestPredecirDetalle(unittest.TestCase):
    def setUp(self):
        self.c = _clasificador_de_prueba()

    def test_bytes_devuelve_clase_y_probabilidades(self):
        r = self.c.predecir_detalle(_png_bytes())
        self.assertEqual(set(r), {'clase', 'probabilidades'})
        self.assertEqual(set(r['probabilidades']), set(CLASES_ESPERADAS))
        self.assertEqual(r['clase'], 'DC_COMICS')
        self.assertEqual(max(r['probabilidades'], key=r['probabilidades'].get), r['clase'])

    def test_probabilidades_suman_uno_y_son_softmax(self):
        p = self.c.predecir_detalle(_png_bytes())['probabilidades']
        self.assertAlmostEqual(sum(p.values()), 1.0, places=6)
        esperado = [math.exp(v) for v in (0.2, 2.0, -1.0)]
        total = sum(esperado)
        for clase, valor in zip(CLASES_ESPERADAS, esperado):
            self.assertAlmostEqual(p[clase], valor / total, places=6)

    def test_acepta_imagen_pil(self):
        r = self.c.predecir_detalle(Image.new('RGB', (80, 60), (10, 10, 10)))
        self.assertEqual(r['clase'], 'DC_COMICS')

    def test_bytes_no_imagen_se_rechaza(self):
        with self.assertRaises(ValueError):
            self.c.predecir_detalle(b'esto no es una imagen')

    def test_formato_no_permitido_se_rechaza(self):
        buf = io.BytesIO()
        Image.new('RGB', (16, 16), (0, 0, 0)).save(buf, format='GIF')
        with self.assertRaises(ValueError):
            self.c.predecir_detalle(buf.getvalue())

    def test_tipo_de_entrada_no_admitido(self):
        with self.assertRaises(ValueError):
            self.c.predecir_detalle('ruta/como/texto.png')


class TestPredecirEnvoltura(unittest.TestCase):
    def test_predecir_devuelve_solo_la_clase(self):
        c = _clasificador_de_prueba()
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / 'portada.png'
            ruta.write_bytes(_png_bytes())
            self.assertEqual(c.predecir(ruta), 'DC_COMICS')

    def test_archivo_inexistente(self):
        c = _clasificador_de_prueba()
        with self.assertRaises(FileNotFoundError):
            c.predecir('no_existe_portada.png')

    def test_extension_no_permitida(self):
        c = _clasificador_de_prueba()
        with tempfile.TemporaryDirectory() as d:
            ruta = Path(d) / 'portada.txt'
            ruta.write_text('x', encoding='utf-8')
            with self.assertRaises(ValueError):
                c.predecir(ruta)


if __name__ == '__main__':
    unittest.main(verbosity=2)
