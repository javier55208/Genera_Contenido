"""Inferencia local CNN EfficientNet-B0 del Avance 2.

Solo lee imagenes locales y el checkpoint creado por vision/entrenar_cnn.py.
No descarga modelos ni envia datos a servicios externos.
"""
from pathlib import Path

CLASES_ESPERADAS = ('MANGAS', 'DC_COMICS', 'MARVEL_COMICS')
EXTENSIONES_PERMITIDAS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
FORMATOS_PERMITIDOS = {'JPEG', 'PNG', 'WEBP', 'BMP'}  # Formato real detectado por PIL, no la extension


class ClasificadorPortadas:
    def __init__(self, modelo_path=None):
        self.modelo_path = Path(modelo_path) if modelo_path else Path(__file__).resolve().parent / 'resultados' / 'cnn' / 'mejor_modelo_cnn.pth'
        self.modelo = None
        self.transformacion = None
        self.clases = None

    def cargar(self):
        """Carga diferida: ningun paquete pesado se importa hasta la primera imagen."""
        if self.modelo is not None:
            return
        if not self.modelo_path.is_file():
            raise FileNotFoundError(f'No se encuentra el modelo CNN: {self.modelo_path}')
        import torch
        from torch import nn
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

        # Solo checkpoint propio de confianza. weights_only reduce superficie de deserializacion.
        ck = torch.load(self.modelo_path, map_location='cpu', weights_only=True)
        if ck.get('arquitectura') != 'efficientnet_b0':
            raise ValueError('Checkpoint con arquitectura desconocida.')
        clases = tuple(ck.get('clases', []))
        if clases != CLASES_ESPERADAS:
            raise ValueError('Las clases o su orden no coinciden con el entrenamiento.')
        modelo = efficientnet_b0(weights=None)  # Nunca se descarga aqui.
        modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, len(clases))
        modelo.load_state_dict(ck['state_dict'], strict=True)
        modelo.eval()
        self.modelo = modelo
        self.transformacion = EfficientNet_B0_Weights.DEFAULT.transforms()
        self.clases = clases

    def predecir(self, ruta_imagen):
        """Envoltura de compatibilidad: devuelve solo la clase (argmax)."""
        ruta = Path(ruta_imagen).expanduser()
        if not ruta.is_file():
            raise FileNotFoundError(f'No se encuentra la imagen: {ruta}')
        if ruta.suffix.lower() not in EXTENSIONES_PERMITIDAS:
            raise ValueError('Formato no admitido: usa JPG, JPEG, PNG, WEBP o BMP.')
        return self.predecir_detalle(ruta.read_bytes())['clase']

    def predecir_detalle(self, imagen):
        """Acepta bytes o PIL.Image. Devuelve {'clase': str, 'probabilidades': {clase: float}} con softmax.

        Las imagenes se procesan solo en memoria; no se escribe nada en disco.
        """
        import io
        from PIL import Image, ImageOps, UnidentifiedImageError
        try:
            if isinstance(imagen, (bytes, bytearray)):
                with Image.open(io.BytesIO(bytes(imagen))) as im:
                    if im.format not in FORMATOS_PERMITIDOS:
                        raise ValueError('Formato no admitido: usa JPG, PNG, WEBP o BMP.')
                    imagen_rgb = ImageOps.exif_transpose(im).convert('RGB')
            elif isinstance(imagen, Image.Image):
                imagen_rgb = ImageOps.exif_transpose(imagen).convert('RGB')
            else:
                raise ValueError('Entrada no admitida: se esperan bytes o PIL.Image.')
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError('No se pudo leer la imagen; verifica que no este danada.') from exc
        self.cargar()
        import torch
        tensor = self.transformacion(imagen_rgb).unsqueeze(0)
        with torch.inference_mode():
            logits = self.modelo(tensor)
            probabilidades_tensor = torch.softmax(logits, dim=1)[0]
        probabilidades = {clase: float(p) for clase, p in zip(self.clases, probabilidades_tensor.tolist())}
        clase = max(probabilidades, key=probabilidades.get)
        return {'clase': clase, 'probabilidades': probabilidades}
