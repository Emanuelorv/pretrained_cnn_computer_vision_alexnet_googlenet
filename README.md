# Deep Learning con Redes Neuronales Pre-entrenadas
## Visión Computacional - Clasificación de Imágenes con AlexNet y GoogLeNet
## **CIMA — Centro de Investigación Multidisciplinaria Aragón | Laboratorio de Macrodatos | FES Aragón, UNAM**
## Importancia del proyecto en sectores productivos

La clasificación automática de imágenes mediante redes neuronales profundas no es un ejercicio académico aislado: es una tecnología que ya opera en el núcleo de los sectores más críticos de la economía global. Comprender su funcionamiento y ser capaz de implementarla representa una ventaja competitiva directa para profesionales en los siguientes ámbitos:

* **Sector bancario y financiero:** detección automática de documentos (cheques, identificaciones, contratos escaneados), verificación de identidad facial, clasificación de comprobantes de pago y análisis de firmas. Bancos como JPMorgan, BBVA y Santander ya utilizan sistemas basados en visión por computadora para reducir fraudes y agilizar procesos de KYC (*Know Your Customer*).

* **Seguridad y vigilancia:** clasificación en tiempo real de objetos, vehículos o personas en cámaras de CCTV; detección de intrusos, placas vehiculares o artículos prohibidos en aeropuertos, aduanas y recintos corporativos.

* **Análisis de datos e inteligencia de mercado:** clasificación automática de imágenes de producto para comercio electrónico, catalogación masiva de inventarios visuales, análisis de imágenes satelitales para sectores agrícolas, mineros o de bienes raíces.

* **Salud y diagnóstico clínico:** identificación preliminar de lesiones en imágenes médicas (rayos X, tomografías, dermoscopía), permitiendo triaje más rápido y liberando tiempo de especialistas para casos complejos.

* **Manufactura e industria:** inspección visual automatizada de piezas en líneas de producción, detección de defectos superficiales, control de calidad sin intervención humana en tiempo real.

---

## Descripción general del proyecto

Este proyecto presenta la **traducción completa y funcional** de un notebook de MATLAB (`AN&GNParcial2.mlx`), que es de mi autoría producto un exámen práctico, que posteriormente fue traducido a Python, implementado en dos versiones paralelas usando los dos frameworks de deep learning más relevantes del mercado: **PyTorch** (a través de `torchvision`) y **TensorFlow/Keras** (a través de `keras.applications`) para usos dicacticos. El tercer notebook  que amplía el alcance al incorporar **clasificación en tiempo real por webcam** y carga de imágenes desde carpeta local y desde URLs de internet. Este último es del docente del autor M. en I. Marcos Francisco Esparza Posadas, del cuál tuve su consentimiento para traducir su nb `ML_Deep_Learning.mlx` de lenguaje de matlab a python, se agradece su contribución al desarrollo de este proyecto educativo.

Los tres notebooks implementan el mismo flujo conceptual: cargar redes neuronales convolucionales profundas pre-entrenadas en ImageNet (1000 clases), pasarles imágenes propias, obtener predicciones con sus valores de confianza, visualizarlas con gráficas y generar una tabla comparativa de desempeño entre dos arquitecturas.

El proyecto está pensado como **material didáctico de alto nivel técnico** para cursos de inteligencia artificial, visión por computadora y deep learning, pero con una implementación lo suficientemente robusta para servir como base de sistemas productivos reales.

---

## Impacto

* **Ahorro de tiempo**: Una tarea de clasificación manual de 1,000 imágenes por un operador humano puede tomar entre 4 y 8 horas con una tasa de error de hasta el 15% en condiciones de fatiga. El mismo proceso ejecutado con cualquiera de estos notebooks tarda menos de 5 minutos en CPU estándar y menos de 30 segundos con GPU, con una tasa de error consistente y medible.
* **Reducción de mano de obra operativa**: En industrias como retail, logística o manufactura, la clasificación de imágenes suele requerir equipos de 5 a 20 personas. Un sistema basado en estas arquitecturas puede sustituir esa carga operativa rutinaria y redirigir al personal hacia tareas de supervisión y mejora de procesos, que generan mayor valor.
* **Estandarización de procesos**: A diferencia del juicio humano (que varía entre operadores, turnos y estados de ánimo), una red pre-entrenada aplica **siempre el mismo criterio**, lo que permite auditorías reproducibles, trazabilidad completa y cumplimiento regulatorio más sencillo en sectores como el financiero o el farmacéutico.
* **Escalabilidad inmediata**: Mientras que duplicar la capacidad de clasificación humana requiere contratar y capacitar más personal, duplicar la capacidad de un sistema basado en estos notebooks solo requiere escalar el hardware, con un costo marginal mínimo.
* **Integración con pipelines existentes**: Los notebooks están escritos en Python estándar con bibliotecas ampliamente adoptadas (PyTorch, TensorFlow, NumPy, PIL, Matplotlib), lo que facilita su integración directa en pipelines de datos empresariales, APIs REST o plataformas de MLOps.

---

## Contexto histórico: AlexNet y GoogLeNet

**AlexNet** (Krizhevsky, Sutskever & Hinton, 2012) representa el punto de inflexión que marcó el inicio de la era moderna del deep learning. Al ganar el concurso ImageNet Large Scale Visual Recognition Challenge (ILSVRC 2012) con una tasa de error del 15.3% —casi 11 puntos por debajo del segundo lugar— demostró que las redes neuronales convolucionales profundas entrenadas en GPU superaban con creces a los métodos de visión por computadora tradicionales. Su arquitectura de 8 capas (5 convolucionales + 3 totalmente conectadas), el uso de ReLU y el dropout como regularización se convirtieron en estándares que todavía influyen en el diseño de redes modernas.

**GoogLeNet** (Szegedy et al., Google, 2014), también conocida como Inception v1, representó el siguiente salto cualitativo. Con 22 capas pero usando solo 5 millones de parámetros (frente a los 60 millones de AlexNet), introdujo el **módulo Inception**: un bloque que aplica convoluciones de distintos tamaños en paralelo y las concatena, capturando patrones a múltiples escalas simultáneamente. Ganó ILSVRC 2014 con un 6.67% de error, acercándose al rendimiento humano. Su eficiencia computacional la hizo especialmente relevante para aplicaciones con recursos limitados.

Dado que el ecosistema Python no ofrece ambas arquitecturas con pesos pre-entrenados en todos los frameworks, se emplean sus equivalentes más cercanos según el caso: en PyTorch (`torchvision`), **AlexNet y GoogLeNet** están disponibles nativamente; en Keras/TensorFlow, se utilizan **VGG16** (heredera del estilo AlexNet) e **InceptionV3** (sucesora directa de GoogLeNet con módulos Inception refinados).

---

## Arquitectura de capas y por qué se eligió ese orden

Todas las redes usadas siguen el patrón clásico de CNN para clasificación:

```
Entrada de imagen (RGB normalizada)
        │
        ▼
┌─────────────────────────────────┐
│  Extracción de características  │  ← Capas convolucionales + pooling.
│  (bloque features)              │    Detectan bordes, texturas, formas
│                                 │    y objetos a distintas escalas.
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Aplanado                       │  ← Flatten o Global Average Pooling.
│  (Flatten / GAP)                │    Convierte el mapa 2D en vector 1D.
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Clasificador                   │  ← Capas densas (fully connected)
│  (capas densas + dropout)       │    que combinan las características
└─────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────┐
│  Softmax (1000 clases)          │  ← Convierte logits en probabilidades.
└─────────────────────────────────┘
        │
        ▼
   Predicción + confianza (Top-N)
```

**Por qué este orden:** las capas convolucionales actúan como detectores jerárquicos. Las primeras detectan bordes y gradientes de color; las intermedias detectan formas complejas; las profundas reconocen conceptos de alto nivel (objetos, escenas). Este orden es la única forma de ir del píxel crudo al concepto semántico de manera progresiva y eficiente.

El **Global Average Pooling** (usado en GoogLeNet/InceptionV3) reduce drásticamente los parámetros antes del clasificador, mitigando el sobreajuste sin dropout agresivo. El **Softmax** final garantiza que las 1000 salidas sean probabilidades comparables directamente entre arquitecturas.

El uso de redes **pre-entrenadas en ImageNet** evita entrenar desde cero, aprovechando millones de horas-GPU ya invertidas, y permite obtener predicciones de alta calidad sobre cualquier imagen con costo computacional mínimo en tiempo de inferencia.

---

## Estructura del proyecto

```
Proyecto_DeepLearning/
│
├── alexNet&GoogleNetKeras.ipynb            # Notebook 1: VGG16 vs InceptionV3 (Keras/TF)
├── alexNet&GoogleNetPyTorch.ipynb          # Notebook 2: AlexNet vs GoogLeNet (PyTorch)
├── Parcial_AlexNet_GoogLeNet_Webcam.ipynb  # Notebook 3: AlexNet+GoogLeNet+Webcam (PyTorch)
│
├── img1.jpg                                # Imágenes propias para clasificar
├── img2.jpg
├── img3.jpg
├── img4.jpg
├── img5.jpg
├── peppers.png
│
├── AN&GNParcial2.mlx                         # Archivo original en MATLAB (referencia)
├── ML_Deep_Learning.mlx                      # Archivo original en MATLAB (referencia)
├── requirements.txt                        # Dependencias unificadas del proyecto
├── README.md                               # Este archivo
└── venv/                                   # Entorno virtual (no subir a control de versiones)
```

---

## Descripción y flujo de los notebooks

### Flujo general compartido (Notebooks 1 y 2)

```
1. Setup (equivalente a clear/clc) + imports
2. Configuración general: carpeta, nombres y rutas de imágenes
3. Verificación de existencia de las 5 imágenes en disco
4. [EXTRA] Celda de carga desde carpeta local (imagen individual)
   [EXTRA] Celda de carga desde URL de internet
5. Funciones auxiliares: cargar_y_sanear_imagen + clasificar
6. Bucle RED 1 sobre 5 imágenes:
   ├── Forward pass + softmax
   ├── Top-3 impreso con confianza
   ├── Figura: imagen original + barras horizontales Top-5
   └── Tabla resumen
7. Bucle RED 2 (mismo flujo)
8. Comparativa final: tabla cruzada + gráfica de barras agrupadas
```

---

### Notebook 1 — `alexNet&GoogleNetKeras.ipynb`

**Framework:** TensorFlow / Keras | **Redes:** VGG16 + InceptionV3
**Entrada:** VGG16 → 224×224×3 | InceptionV3 → 299×299×3

Usa la API de alto nivel de Keras. La clasificación se realiza con `modelo.predict()` y la decodificación con `decode_predictions()`, que devuelve directamente etiqueta y confianza del Top-N sin archivos externos. La normalización es específica de cada red (`vgg16.preprocess_input` escala por media BGR; `inception_v3.preprocess_input` normaliza al rango [−1, 1]).

**Diferencia clave:** al no existir AlexNet ni GoogLeNet en `keras.applications`, se usan VGG16 e InceptionV3 como equivalentes funcionales. El flujo, las gráficas y las tablas son idénticas a los del Notebook 2.

---

### Notebook 2 — `alexNet&GoogleNetPyTorch.ipynb`

**Framework:** PyTorch / torchvision | **Redes:** AlexNet + GoogLeNet
**Entrada:** AlexNet → 227×227×3 | GoogLeNet → 224×224×3

Usa la API de medio nivel de PyTorch. El pipeline de preprocesamiento se construye manualmente (`transforms.Compose` con `Resize`, `ToTensor` y `Normalize`), el forward pass se ejecuta explícitamente y se aplica `softmax` a mano. Esto hace el código más verbose pero también más transparente y extensible.

**Diferencia clave:** usa las arquitecturas originales AlexNet y GoogLeNet (disponibles en `torchvision.models`), las mismas que en el MATLAB original.

---

### Notebook 3 — `Parcial_AlexNet_GoogLeNet_Webcam.ipynb`

**Framework:** PyTorch / torchvision | **Redes:** AlexNet + GoogLeNet

Amplía el Notebook 2 con funcionalidades adicionales que no estaban en el `.mlx` original de comparativa (sí en el `.mlx` de "Día 5"):

* **Carga de imagen individual** desde carpeta local o desde URL (celdas extra).
* **Webcam en tiempo real** (`while True` + `cv2.VideoCapture`): captura frames, los clasifica con AlexNet/GoogLeNet y muestra la etiqueta superpuesta en la ventana de video. Equivalente directo al bucle `while true` de MATLAB con `snapshot(camera)` + `drawnow`. Requiere ejecutar en VSCode local (no en Colab).
* **Inspección de arquitectura** en dos celdas separadas: `print(net)` y `torchinfo.summary()`, como equivalente a `deepNetworkDesigner(net)` de MATLAB.
* **Nota sobre Classification Learner** de MATLAB y sus equivalentes Python (scikit-learn/PyCaret para ML clásico; TensorBoard/W&B para deep learning).

Este notebook no genera tabla comparativa final (cada red se evalúa por separado en su bloque), lo que refleja el flujo del `.mlx` original de "Día 5" donde el énfasis está en entender cada red individualmente.

---

## Ideas de mejora e implementaciones futuras

### Mejoras técnicas inmediatas

* **Mantenimiento de la Base de Datos:** Como se ha mencionado, la base de datos de sus imagenes clasificadas lleva alrededor de una decada sin actualizarse, por lo cual varias de las fotografías contemporaneas no las conoce y por ende las clasificaría mal. Requerira hacer una investigación, o incluso ver la documentación del programa para meterse cn su código fuente para lograr el cometido.
* **Fine-tuning sobre dataset propio:** Reemplazar la última capa y reentrenar las capas finales sobre un dataset específico del dominio (defectos industriales propios, documentos bancarios, productos del inventario). Puede elevar la precisión de 60–70% (ImageNet genérico) a más del 95% en tareas específicas.
* **Exportación a ONNX o TensorFlow Lite:** Convertir los modelos a formato portable para desplegarlos en dispositivos embebidos (Raspberry Pi, Jetson Nano, smartphones) sin depender del entorno Python completo.
* **Batcheo de inferencias:** Modificar el bucle de 5 imágenes para procesar lotes de cientos o miles de imágenes en paralelo, maximizando el uso de GPU.
* **Interfaz gráfica (GUI):** Añadir una interfaz simple con Tkinter o Gradio que permita arrastrar imágenes y ver las predicciones sin abrir el notebook.

### Posibles aplicaciones industriales y laborales

* **Control de calidad en manufactura:** Conectar la webcam a una línea de producción y clasificar piezas como "conforme" o "defectuosa" en tiempo real, generando registros automáticos con timestamp para auditorías.
* **Verificación de documentos en banca:** Clasificador de tipos de documento (INE, pasaporte, comprobante de domicilio, estado de cuenta) que alimente un sistema de onboarding digital, reduciendo el tiempo de apertura de cuenta de días a minutos.
* **Inventario visual automatizado:** En almacenes o tiendas, clasificar productos capturados con cámara fija para actualizar el inventario sin escaneo manual de códigos de barras.
* **Monitoreo de accesos:** Clasificar en tiempo real si el objeto frente a la cámara corresponde a una categoría permitida (persona autorizada, vehículo válido) o sospechosa.
* **API REST de clasificación:** Envolver cualquier modelo en una API con FastAPI o Flask para que sistemas empresariales envíen imágenes y reciban clasificaciones como microservicio integrable en arquitecturas SOA.
* **Dashboard de confianza en tiempo real:** Extender la visualización de la webcam con una barra de confianza superpuesta al video, generando un sistema de monitoreo más informativo para operadores.
* **Alertas automáticas:** Combinar la clasificación en tiempo real con notificaciones (correo, Telegram, webhook) que se disparen al detectar una clase específica (persona sin casco en zona industrial, objeto no autorizado).
* **Integración con bases de datos:** Guardar automáticamente clasificaciones, nivel de confianza, red usada e imagen analizada en SQL/NoSQL para reportes de auditoría y análisis de tendencias.

---

## Licencia

```
Creative Commons Atribución-NoComercial 4.0 Internacional (CC BY-NC 4.0)

Copyright © 2026 Emanuel Ortega Ventura
CIMA — Centro de Investigación Multidisciplinaria Aragón
Laboratorio de Macrodatos | FES Aragón, Universidad Nacional Autónoma de México (UNAM)

Este proyecto se distribuye bajo los términos de la licencia
Creative Commons Atribución-NoComercial 4.0 Internacional.

Usted es libre de:
  Compartir — copiar y redistribuir el material en cualquier medio o formato con fines educativos.
  Adaptar — remezclar, transformar y construir sobre el material.

Bajo las siguientes condiciones:
  📌 Atribución — Debe otorgar crédito apropiado al autor y a la institución
     (Emanuel Ortega Ventura / CIMA - Laboratorio de Macrodatos - FES Aragón, UNAM), proporcionar un
     enlace a la licencia e indicar si se realizaron cambios.
  🚫 NoComercial — No puede utilizar este material con fines comerciales
     o de lucro sin autorización expresa y por escrito del autor y del CIMA.

Uso educativo y didáctico:
  Este proyecto fue desarrollado con fines estrictamente educativos y
  didácticos en el marco del CIMA — Centro de Investigación Multidisciplinaria
  Aragón, Laboratorio de Macrodatos, FES Aragón, UNAM. Su uso como material de enseñanza, referencia
  académica o base para proyectos de investigación sin fines comerciales
  está expresamente permitido y fomentado.

Para solicitar autorización de uso comercial o industrial, contactar a:
  Emanuel Ortega Ventura — FES Aragón, UNAM

Texto completo de la licencia:
  https://creativecommons.org/licenses/by-nc/4.0/legalcode.es
```

---

<div align="center">

**Desarrollado con fines didácticos en colaboración con:**
**CIMA — Centro de Investigación Multidisciplinaria Aragón**
**Laboratorio de Macrodatos | FES Aragón | UNAM | 2026**

*"La inteligencia artificial no reemplaza al ser humano; lo amplifica."*

</div>
