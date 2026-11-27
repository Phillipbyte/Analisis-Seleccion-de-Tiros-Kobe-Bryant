# Análisis de Selección de Tiro y Confiabilidad — Kobe Bryant (1996–2016)

Tablero interactivo de Inteligencia de Negocios y Analítica Deportiva construido en Python con **Solara**, **Pandas**, **Matplotlib** y **Scikit-Learn**.

## Pregunta de Decisión
* **Quién decide:** Gerencia deportiva y cuerpo técnico de Los Angeles Lakers.
* **Qué decide:** Definir la selección de tiro y el rol ofensivo óptimo de Kobe Bryant.
* **Qué número necesita ver:** La **efectividad de tiro (`FG%`)** por zona de la cancha y etapa de su carrera, contrastada contra su línea base histórica (`44.62%`) y umbrales de confiabilidad (`≥ 45%` en tiros de 2 puntos y `≥ 35%` en triples con mínimo 50 intentos).

## Ficha de Datos Abiertos
* **Dataset:** *Kobe Bryant Shot Selection* (`data.csv`).
* **Fuente:** [Kaggle — Kobe Bryant Shot Selection](https://www.kaggle.com/c/kobe-bryant-shot-selection/data).
* **Licencia:** Uso público académico y de investigación bajo términos de Kaggle Open Data.
* **Grano (qué representa una fila):** Un lanzamiento de campo individual intentado por Kobe Bryant en un partido oficial de la NBA.
* **Columna de fecha:** `game_date` (fechas entre el `1996-11-03` y el `2016-04-13`).
* **Privacidad:** **Sin datos personales privados**; contiene únicamente estadísticas deportivas públicas de partidos oficiales de la NBA.
* **Limpieza documentada:** De 30,697 registros originales, se depuran 5,000 filas sin etiqueta (`shot_made_flag` nulo correspondiente al set oculto de prueba), conservando **25,697 lanzamientos válidos** sin duplicados ni valores faltantes.

## Cómo Ejecutar Localmente
```bash
pip install -r requirements.txt
solara run app.py

## En el momento de la subida, es posible que realice algunos cambios en  relación con la versión que hay en el notebook.
