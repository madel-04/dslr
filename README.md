# DSLR · Data Science × Logistic Regression

Un Sombrero Seleccionador en Python. Analiza las notas de Hogwarts y predice la casa de cada estudiante con regresión logística **uno contra el resto**, implementada desde cero. Solución para la versión 5 del enunciado.

## Instalación

Necesitas Python 3.10 o posterior. NumPy se usa para operaciones con matrices y Matplotlib para dibujar. No se usa pandas, scikit-learn ni un optimizador externo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Coloca tus CSV de 42 en `datasets/`: `dataset_train.csv` con `Hogwarts House` y `dataset_test.csv` sin etiquetas (la columna puede estar vacía u omitirse). Los CSV no se distribuyen en este proyecto. Puedes usar otras rutas.

## Ejecución

| Programa | Qué genera |
| --- | --- |
| `describe.py` | Recuento, media, desviación muestral, extremos y cuartiles calculados a mano. |
| `histogram.py` | Histograma de la asignatura más homogénea. |
| `scatter_plot.py` | Gráfico de las dos asignaturas con mayor correlación lineal absoluta. |
| `pair_plot.py` | Matriz triangular de gráficos, con las variables seleccionadas marcadas con `*`. |
| `logreg_train.py` | `weights.json`: pesos y parámetros de preprocesamiento. |
| `logreg_predict.py` | `houses.csv` con la cabecera exacta `Index,Hogwarts House`. |

```bash
python describe.py datasets/dataset_train.csv
python histogram.py datasets/dataset_train.csv
python scatter_plot.py datasets/dataset_train.csv
python pair_plot.py datasets/dataset_train.csv
python logreg_train.py datasets/dataset_train.csv
python logreg_predict.py datasets/dataset_test.csv weights.json
```

Los gráficos se guardan como PNG por defecto; `--show` abre una ventana gráfica. `-o` cambia el nombre de salida. Para hacer un gráfico de pares más pequeño, repite `--feature` para cada asignatura. El entrenamiento también admite `--feature` repetido para fijar la selección. La predicción conserva el orden y los identificadores de entrada. Si falta `Index`, numera las filas desde cero.

## Qué muestran los gráficos

Resultados sobre la copia de referencia descrita abajo:

- **Histograma:** Cuidado de Criaturas Mágicas (`Care of Magical Creatures`) tiene la menor distancia media entre las distribuciones de las cuatro casas (0,111 con 18 intervalos comunes). Se compara la proporción por intervalo, no el número bruto de estudiantes.
- **Dispersión:** `Astronomy` y `Defense Against the Dark Arts` tienen una relación prácticamente perfecta e inversa (Pearson ≈ −1). Son información redundante aunque sus escalas y signos sean distintos.
- **Pares:** `Charms`, `Herbology` y `Ancient Runes`, entre otras, separan mejor las casas que `Arithmancy` o `Care of Magical Creatures`. La selección automática parte de la fracción de varianza explicada por las diferencias entre medias de casas (umbral 0,025) y descarta duplicados lineales con |r| > 0,995. En esa copia quedan diez asignaturas. `describe.py` informa sobre `Index`, pero el modelo no usa el índice, los nombres, la fecha de nacimiento ni la mano dominante.

## Cómo funciona el modelo

1. Selecciona asignaturas solo en entrenamiento. Si falta una nota, recupera el valor con una relación lineal si hay una asignatura redundante casi exacta; si tampoco hay nota ahí, usa la mediana de entrenamiento. Centra y escala cada asignatura con sus parámetros de entrenamiento.
2. Para cada casa forma una etiqueta binaria. Con `z = Xw + b`, calcula `p = sigmoid(z)`. En cada paso actualiza los pesos con `Xᵀ(p − y) / n` y una penalización L2 suave, que no se aplica al término independiente. Las cuatro columnas de pesos se actualizan a la vez, pero cada pérdida binaria es independiente.
3. Guarda todo lo necesario para reutilizar el mismo preprocesamiento. Predice con la casa cuyo logit es mayor; es el mismo orden que el de la sigmoide, sin saturar probabilidades extremas. Los cuatro resultados binarios no se interpretan como una distribución normalizada.

## Pruebas y alcance

```bash
python -m unittest -v
python validate.py datasets/dataset_train.csv --seed 42
```

Las ocho pruebas automatizadas usan datos sintéticos y cubren las estadísticas, la selección exploratoria, el gradiente, la persistencia, los valores ausentes, el formato de predicción y los tres PNG. No necesitan los datos de 42.

Se probó además el flujo completo con una [copia de terceros de los CSV de referencia](https://github.com/beatriangu/DSLR), sin incluir esos archivos ni usar código de ese proyecto. Con una partición estratificada (semilla 42) del CSV etiquetado, entrenó en 1.282 filas y acertó **314 de 318 (98,74 %)** en las reservadas. Generó además 400 predicciones para el CSV de test de esa copia, sin usar sus etiquetas. El 98,74 % es una medición de validación local con esa copia, no la nota ni la exactitud del test oficial de 42.
