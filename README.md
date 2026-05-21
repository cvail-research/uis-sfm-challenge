---
title: UIS SfM Challenge
emoji: 🧭
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.14.0
app_file: app.py
pinned: false
---

# UIS SfM Challenge

Primer paquete local para evaluar reconstrucciones 3D de la escena `oxido2`.

## Contenido

- `data/oxido2/images/`: imagenes originales del reto.
- `data/oxido2/gt_colmap/pointcloud_sparse.ply`: reconstruccion de referencia generada con COLMAP.
- `data/oxido2/baselines/unik3d_vits_single_view.ply`: baseline monocular precomputada con UniK3D-Small.
- `data/oxido2/metadata.json`: resumen de la reconstruccion de referencia.
- `scripts/evaluate_reconstruction.py`: comparador local de nubes de puntos `.ply`.

La referencia de COLMAP no es un escaneo fisico de ground truth. Es la mejor referencia reproducible disponible para este proyecto.

La baseline UniK3D es una reconstruccion monocular directa desde una sola imagen central de la secuencia. Sirve como referencia base para comparar contra entregas multi-vista, pero no debe interpretarse como una reconstruccion SfM.

## Uso

Desde esta carpeta:

```bash
python3 scripts/evaluate_reconstruction.py \
  --submission path/to/student_reconstruction.ply
```

Por defecto el script compara contra:

```text
data/oxido2/gt_colmap/pointcloud_sparse.ply
```

El resultado queda en:

```text
outputs/evaluation/metrics.json
outputs/evaluation/comparison.html
```

## Sanity check

Para verificar que el evaluador funciona, compara la referencia contra si misma:

```bash
python3 scripts/evaluate_reconstruction.py \
  --submission data/oxido2/gt_colmap/pointcloud_sparse.ply \
  --output-dir outputs/self_test
```

El error debe ser cercano a cero.

## Interfaz Gradio

Para probar la interfaz local:

```bash
pip install -r requirements.txt
python3 app.py
```

En Hugging Face Spaces, crea un Space tipo Gradio y sube esta carpeta completa. El archivo `app.py` usa rutas relativas, por lo que la referencia queda disponible sin configuracion adicional.

La interfaz muestra la comparacion 3D directamente en la pagina. El archivo HTML se conserva solo como artefacto de respaldo para depuracion local.

La interfaz tambien incluye el boton `Ver baseline UniK3D`, que carga la baseline precomputada sin que el usuario tenga que subir un archivo.

## Deploy en Render

El proyecto ya incluye configuracion para Render en `render.yaml`.

Puntos importantes:

- La app hace bind a `0.0.0.0`.
- Usa el puerto definido por la variable `PORT`.
- Fija Python `3.13.x` con `.python-version` y `PYTHON_VERSION`.

Flujo recomendado:

1. Sube esta carpeta a un repo de GitHub.
2. En Render, crea un `Web Service` desde ese repo.
3. Si Render detecta `render.yaml`, acepta esa configuracion.
4. Espera el primer build y abre la URL `onrender.com` que Render asigne.

Si prefieres configurarlo manualmente en el dashboard, usa:

```text
Build Command: pip install -r requirements.txt
Start Command: python app.py
```
