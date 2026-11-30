# Casa de apuestas en LaLiga mediante redes neuronales y algoritmos genéticos

Proyecto individual de la asignatura de Aprendizaje Automático (Grado en Ingeniería Matemática, 3.º curso, Universidad Francisco de Vitoria).

**Autor:** Néstor Moreno Muñoz

## Descripción

En este proyecto se va a construir una casa de apuestas ficticia para LaLiga. Para ello, se entrena una red neuronal, cuyos hiperparámetros se optimizan con un algoritmo genético, que estima la probabilidad de victoria local, empate y victoria visitante de cada partido a partir únicamente de datos anteriores a ese partido. Después, esas probabilidades se comparan con las de dos casas de apuestas reales, Bet365 y Pinnacle, se convierten en cuotas y se simulan apuestas contra las cuotas reales.

Se ha elegido el enfoque de crear una casa propia, en la que el modelo aprende de los resultados, y no el de imitar las cuotas reales, ya que así se pueden comparar las probabilidades del modelo con las de las casas y simular apuestas contra ellas.

El proyecto tiene un fin únicamente académico: entender cómo se forman las cuotas, no fomentar las apuestas. No se ha apostado dinero real.

### Preguntas de investigación

1. ¿Produce la red probabilidades comparables a las de las casas reales, medidas con log loss y Brier?
2. ¿Mejora la red neuronal a la regresión logística, es decir, aportan valor las relaciones no lineales?
3. ¿Mejora el algoritmo genético a una red configurada con los valores por defecto?
4. ¿Se pueden detectar «errores de cuota» que den beneficio (ROI positivo) en temporadas no vistas?

## Datos

Los datos son los ficheros CSV de la Primera División española de [Football-Data.co.uk](https://www.football-data.co.uk/spainm.php), uno por temporada, desde 2010-11 hasta 2025-26 (esta última, solo los partidos jugados hasta enero de 2026). En total hay 5889 partidos.

De cada partido se usan:

- **Partido:** fecha (`Date`), equipo local (`HomeTeam`) y visitante (`AwayTeam`).
- **Resultado (variable objetivo):** `FTR` (H = victoria local, D = empate, A = victoria visitante).
- **Estadísticas:** goles, goles al descanso, tiros, tiros a puerta, córners, faltas y tarjetas de cada equipo. Solo se usan para calcular la forma de los equipos en partidos **posteriores**, nunca la del propio partido.
- **Cuotas:** Bet365 (`B365H`, `B365D`, `B365A`) y Pinnacle (`PSH`, `PSD`, `PSA`). Las cuotas **no son variables de entrada** del modelo, sino que solo se usan al final como referencia y para simular apuestas.

Los datos son gratuitos y se usan con fin académico citando la fuente. No contienen datos personales, solo equipos, resultados, estadísticas y cuotas.

Los CSV ya están incluidos en el repositorio, por lo que no hace falta descargarlos. Si se quisieran volver a descargar, cada fichero sigue el patrón `https://www.football-data.co.uk/mmz4281/2425/SP1.csv` (en este ejemplo, 2425 corresponde a la temporada 2024-25), y hay que guardarlo con el nombre de la temporada (por ejemplo, `2024-2025.csv`).

## Estructura del repositorio

```
├── 2010-2011.csv ... 2025-2026.csv   # datos originales, uno por temporada (16 ficheros)
├── main.ipynb                        # todo el código del proyecto, ejecutado y con sus conclusiones
├── results/                          # gráficas que genera el notebook
├── requirements.txt                  # librerías y versiones necesarias
└── README.md
```

Todo el trabajo se encuentra en `main.ipynb`, ordenado en las siguientes secciones:

1. **Preprocesamiento de los datos:** unificar las 16 temporadas, limpiar los datos y convertir las fechas.
2. **Análisis exploratorio:** distribución de las estadísticas, frecuencia de cada resultado, ventaja de jugar en casa por temporada (incluidas las temporadas sin público), rendimiento de los ascendidos y análisis de las cuotas (margen de cada casa, frecuencia con la que gana el favorito y calibración).
3. **Creación de variables:** forma de los 5 últimos partidos (puntos y 8 estadísticas a favor y en contra), Elo de cada equipo, recién ascendido y puntos en casa del local y fuera del visitante. Todas se calculan solo con partidos anteriores a cada partido.
4. **Análisis exploratorio de las variables creadas:** asimetría, capacidad de separar los resultados y redundancia, para elegir las 17 variables del modelo base y los grupos de variables dudosas.
5. **Partidos sin historial:** se quita la temporada 2010-11, que solo sirve de calentamiento para que las variables tengan historial.
6. **División del dataset:** por temporadas y en orden temporal.
7. **Normalización:** z-score con la media y la desviación típica calculadas solo con el entrenamiento.
8. **Modelos base:** referencia ingenua, regresión logística (con la prueba de los grupos de variables dudosas) y red neuronal con una rejilla de arquitecturas y regularización.
9. **AG:** algoritmo genético programado a mano para optimizar los hiperparámetros de la red.
10. **Comparación y simulación:** evaluación final en test frente a las casas, simulación de apuestas y cuotas de la casa ficticia.

## Requisitos e instalación

El proyecto se ha desarrollado con **Python 3.14.7**. Las librerías necesarias y sus versiones están en `requirements.txt`:

```bash
pip install -r requirements.txt
```

No se usan TensorFlow, PyTorch ni DEAP: tanto la regresión logística como la red neuronal (`MLPClassifier`) son de scikit-learn, y el algoritmo genético está programado a mano con NumPy.

## Cómo ejecutar

1. Clonar el repositorio y entrar en la carpeta:

   ```bash
   git clone https://github.com/nestorm1/casa_apuestas_laliga.git
   cd casa_apuestas_laliga
   ```

2. Instalar las librerías con `pip install -r requirements.txt`.
3. Abrir `main.ipynb` (con Jupyter o con VS Code) y ejecutar todas las celdas en orden, de arriba abajo. Es importante ejecutarlas en orden, ya que cada sección usa variables creadas en las anteriores.

Los CSV tienen que estar en la misma carpeta que el notebook, y las gráficas se guardan en la carpeta `results/`, que tiene que existir antes de ejecutar.

**Tiempo de ejecución:** unos 20 minutos en total en un ordenador portátil. La mayor parte se la lleva el algoritmo genético (unos 13 minutos), ya que entrena una red por cada semilla de cada configuración que evalúa, y la rejilla de la red neuronal y la comparación final tardan uno o dos minutos cada una.

### Reproducibilidad

Todos los procesos aleatorios tienen una semilla fija, por lo que al ejecutar el notebook se obtienen siempre los mismos resultados:

- Cada red neuronal se entrena con las semillas 0, 1, 2, 3 y 4, y se usa la media de sus probabilidades.
- El algoritmo genético usa su propio generador con la semilla 42.

Con otras versiones de las librerías los resultados pueden variar ligeramente.

## Metodología

- **Sin información del futuro:** cada variable de un partido se calcula solo con partidos anteriores a su fecha (por ejemplo, la forma usa los 5 partidos **anteriores**).
- **División temporal, nunca aleatoria:** se entrena con el pasado y se evalúa con temporadas posteriores, ya que así se reproduce el uso real del modelo.

| Conjunto | Temporadas | Partidos |
|---|---|---|
| Calentamiento (no se usa para entrenar) | 2010-11 | 380 |
| Entrenamiento | 2011-12 a 2022-23 | 4560 |
| Validación (elección de variables, hiperparámetros y fitness del AG) | 2023-24 | 380 |
| Test (solo se usa una vez, al final) | 2024-25 y 2025-26 | 569 |

- **Variables del modelo:** 17 variables (Diferencia Elo; forma de puntos, goles, tiros y tiros a puerta, a favor y en contra, del local y del visitante; y recién ascendido del local y del visitante). Los 4 grupos de variables dudosas se probaron en validación y ninguno mejoró el log loss más allá del ruido.
- **Métricas:** log loss y Brier, comparando siempre con las probabilidades de las casas **sin margen**. No se usa el porcentaje de aciertos, ya que no mide si las probabilidades están bien estimadas.
- **Comparación entre modelos:** partido a partido, con la media de las diferencias de log loss y su error estándar. Una mejora se considera real solo si supera dos errores estándar.
- **Algoritmo genético:** cada individuo tiene tres genes (capas ocultas, neuronas y logaritmo de alpha). La fitness es el log loss medio en validación con 5 semillas. Se usa selección por torneo, cruce uniforme, mutación y elitismo, con 20 individuos durante 10 generaciones.
- **Modelo final:** los modelos se vuelven a entrenar con entrenamiento y validación juntos, con los hiperparámetros ya elegidos, y se evalúan en test.
- **Simulación de apuestas:** en cada partido se apuesta 1 unidad al resultado con más valor esperado (probabilidad del modelo × cuota real − 1) si supera un umbral, contra las cuotas reales de Bet365, con su margen.

## Resultados principales

Log loss y Brier en los 569 partidos de test:

| Modelo | Log loss | Brier |
|---|---|---|
| Pinnacle (sin margen) | 0.9504 | 0.5624 |
| Bet365 (sin margen) | 0.9506 | 0.5624 |
| Red neuronal optimizada con el AG | 0.9618 | 0.5707 |
| Red neuronal de la rejilla | 0.9660 | 0.5724 |
| Regresión logística | 0.9713 | 0.5745 |
| Red neuronal por defecto | 1.0621 | 0.6261 |
| Referencia ingenua | 1.0696 | 0.6466 |

- La red optimizada con el algoritmo genético es el único modelo que mejora a la regresión logística de forma significativa en test, y mejora con mucha diferencia a la red con los valores por defecto, que sobreajusta y queda casi al nivel de la referencia ingenua.
- Aun así, ningún modelo alcanza a las casas de apuestas: la mejor red queda a unos 0.011 de Pinnacle, ya que las casas tienen información que las variables no recogen (lesiones, alineaciones, el propio mercado de apuestas, etc.).
- En la simulación de apuestas no se obtiene un beneficio fiable: la regresión logística pierde entre un 13 % y un 20 % y la red optimizada se queda entre un −3 % y un +3 %, dentro del ruido. Esto confirma la hipótesis de partida de que, por el margen de las casas y la eficiencia de sus cuotas, no se puede obtener un beneficio sostenido apostando contra el mercado.

El análisis completo, con todas las tablas, gráficas y conclusiones, está en `main.ipynb`.

## Limitaciones

- La temporada de validación tiene solo 380 partidos, por lo que muchas diferencias entre modelos están dentro del ruido.
- La ventaja de jugar en casa ha bajado con los años, por lo que los modelos, que aprenden del pasado, pueden sobreestimar la probabilidad de victoria local en las temporadas más recientes.
- Los primeros partidos de los recién ascendidos usan un valor estándar, ya que no tienen historial en Primera División.
- Las variables no recogen lesiones, alineaciones ni fichajes.
- El test no cubre la temporada 2025-26 completa.

## Uso de inteligencia artificial

Durante el proyecto se ha utilizado Claude Opus 5.5 (Anthropic) como tutor, para plantear preguntas, explicar conceptos y corregir el código y la redacción, y en algunas partes también para escribir código. Todos sus usos están detallados en la declaración de uso de IA del artículo final.

## Fuente de los datos

Football-Data.co.uk, *Spain Football Results and Betting Odds Data*. https://www.football-data.co.uk/spainm.php
