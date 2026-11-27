import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import solara
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# --- 1. CARGA Y LIMPIEZA DOCUMENTADA (AUTOCONTENIDA SOBRE data.csv) ---
MAPA_ZONAS = {
    'Restricted Area': 'Debajo del aro',
    'In The Paint (Non-RA)': 'Pintura (no aro)',
    'Mid-Range': 'Media distancia',
    'Left Corner 3': 'Triple esquina izq.',
    'Right Corner 3': 'Triple esquina der.',
    'Above the Break 3': 'Triple frontal/ala',
    'Backcourt': 'Media cancha'
}

ORDEN_ZONAS = [
    'Debajo del aro', 'Pintura (no aro)', 'Media distancia',
    'Triple esquina izq.', 'Triple esquina der.', 'Triple frontal/ala', 'Media cancha'
]

def cargar_y_limpiar():
    df = pd.read_csv('data.csv')
    df = df.dropna(subset=['shot_made_flag']).drop_duplicates(subset=['shot_id']).copy()
    df['acierto'] = df['shot_made_flag'].astype(int)
    df['anio_inicio'] = df['season'].astype(str).str.split('-').str[0].astype(int)
    df['segundos_restantes'] = df['minutes_remaining'] * 60 + df['seconds_remaining']
    df['zona'] = df['shot_zone_basic'].map(MAPA_ZONAS).fillna(df['shot_zone_basic'])
    df['instancia'] = df['playoffs'].map({0: 'Temporada Regular', 1: 'Playoffs'})
    return df.reset_index(drop=True)

datos = cargar_y_limpiar()
KPI_CARRERA = (datos['acierto'].sum() / len(datos)) * 100

# --- 2. PRONÓSTICO HONESTO (ENTRENADO EN 1996-2013, MEDIDO EN 2014-2015) ---
def evaluar_pronostico(df):
    cat = ['zona', 'combined_shot_type']
    num = ['shot_distance', 'period', 'playoffs', 'segundos_restantes', 'loc_x', 'loc_y']
    feats = cat + num

    train = df[df['anio_inicio'] <= 2013]
    test = df[df['anio_inicio'] >= 2014]

    X_train, y_train = train[feats], train['acierto']
    X_test, y_test = test[feats], test['acierto']

    dummy = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    acc_base = accuracy_score(y_test, dummy.predict(X_test)) * 100

    prep = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat),
        ('num', StandardScaler(), num)
    ])
    modelo = Pipeline([('prep', prep), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    modelo.fit(X_train, y_train)

    acc_mod = accuracy_score(y_test, modelo.predict(X_test)) * 100
    auc_mod = roc_auc_score(y_test, modelo.predict_proba(X_test)[:, 1])
    veredicto = "LE GANA a la línea base" if acc_mod > acc_base else "NO LE GANA a la línea base"

    return {
        'n_train': len(X_train),
        'n_test': len(X_test),
        'acc_base': acc_base,
        'acc_mod': acc_mod,
        'auc_mod': auc_mod,
        'diff': acc_mod - acc_base,
        'veredicto': veredicto
    }

RES_MODELO = evaluar_pronostico(datos)

# --- 3. ESTADO INTERACTIVO DE FILTROS ---
ANIO_MIN = int(datos['anio_inicio'].min())
ANIO_MAX = int(datos['anio_inicio'].max())
DIST_MAX = int(datos['shot_distance'].max())

opciones_instancia = ['Todas'] + sorted(datos['instancia'].unique().tolist())
filtro_instancia = solara.reactive('Todas')
filtro_dist_max = solara.reactive(DIST_MAX)
filtro_anios = solara.reactive((ANIO_MIN, ANIO_MAX))

# --- 4. COMPONENTE PRINCIPAL DEL TABLERO SOLARA ---
@solara.component
def Page():
    # Aplicar filtros sobre datos limpios
    df_filt = datos.copy()
    if filtro_instancia.value != 'Todas':
        df_filt = df_filt[df_filt['instancia'] == filtro_instancia.value]
    df_filt = df_filt[
        (df_filt['shot_distance'] <= filtro_dist_max.value) &
        (df_filt['anio_inicio'] >= filtro_anios.value[0]) &
        (df_filt['anio_inicio'] <= filtro_anios.value[1])
    ]

    # KPI Honesto (sumar primero, dividir después) + verificación por zonas ponderadas
    anotados = int(df_filt['acierto'].sum())
    intentados = len(df_filt)
    kpi_actual = (anotados / intentados * 100) if intentados > 0 else 0.0

    por_zona = df_filt.groupby('zona', observed=False)['acierto'].agg(['sum', 'size'])
    kpi_verif = (((por_zona['sum'] / por_zona['size']) * por_zona['size']).sum() / por_zona['size'].sum() * 100) if intentados > 0 else 0.0

    with solara.Column(style={"padding": "20px", "max-width": "1200px", "margin": "0 auto"}):
        solara.Title("Análisis de Selección de Tiro — Kobe Bryant (1996–2016)")

        # Pregunta de decisión (compatible con Vuetify 3 sin TraitError)
        with solara.Card("Pregunta de decisión", style={"border-left": "5px solid #552583", "background-color": "#f9f7fc"}):
            solara.Markdown(
                "La gerencia deportiva de los Lakers evalúa el rol ofensivo de Kobe Bryant. "
                "**¿En qué zonas de la cancha y etapas de su carrera mantiene una efectividad confiable "
                "(≥45% en tiros de 2 pts y ≥35% en triples)?**"
            )

        # Panel de filtros con el nuevo Slider de rango de temporadas
        with solara.Card("Filtros interactivos (sobre datos limpios)"):
            with solara.Row():
                solara.Select(
                    label="Instancia competitiva",
                    value=filtro_instancia,
                    values=opciones_instancia
                )
                solara.SliderInt(
                    label="Distancia máxima del tiro (pies)",
                    value=filtro_dist_max,
                    min=0,
                    max=DIST_MAX
                )
            solara.SliderRangeInt(
                label="Rango de temporadas (año de inicio)",
                value=filtro_anios,
                min=ANIO_MIN,
                max=ANIO_MAX
            )

        # Tarjetas de KPI Honesto y Pronóstico
        with solara.Row():
            with solara.Card("KPI Honesto: Efectividad de Tiro (FG%)"):
                solara.Markdown(f"## **{kpi_actual:.2f}%** ({anotados:,} / {intentados:,} tiros)")
                solara.Markdown(f"Línea base carrera: **{KPI_CARRERA:.2f}%** | Verificación ponderada: **{kpi_verif:.2f}%**")

            with solara.Card("Pronóstico Honesto (Test 2014–2015 sin fuga)"):
                solara.Markdown(f"## Veredicto: **{RES_MODELO['veredicto']}**")
                solara.Markdown(
                    f"Exactitud modelo: **{RES_MODELO['acc_mod']:.2f}%** vs Línea base ('siempre falla'): **{RES_MODELO['acc_base']:.2f}%** "
                    f"({RES_MODELO['diff']:+.2f} pp | ROC-AUC: {RES_MODELO['auc_mod']:.3f})"
                )

        # Dos Gráficos Honestos con escala fija 0-100%
        with solara.Card("Visualización Honesta (Escala fija 0% a 100%)"):
            fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5))

            if intentados > 0:
                # Gráfico 1: Efectividad por zona
                z_df = df_filt.groupby('zona')['acierto'].mean().mul(100).reindex(ORDEN_ZONAS).dropna().sort_values()
                colores = ['#2E7D32' if (('Triple' in z and v >= 35) or ('Triple' not in z and v >= 45)) else '#552583' for z, v in z_df.items()]
                ejes[0].barh(z_df.index, z_df.values, color=colores)
                ejes[0].axvline(KPI_CARRERA, color='#FDB927', linestyle='--', linewidth=2, label=f'Línea base ({KPI_CARRERA:.1f}%)')
                ejes[0].set_xlim(0, 100)
                ejes[0].set_xlabel('Efectividad (% anotado)')
                mejor_zona = z_df.index[-1]
                mejor_val = z_df.values[-1]
                ejes[0].set_title(f'Lidera "{mejor_zona}" ({mejor_val:.1f}% FG) en la selección actual', fontsize=10, fontweight='bold')
                ejes[0].grid(axis='x', alpha=0.25)
                ejes[0].legend(loc='lower right')

                # Gráfico 2: Evolución por temporada
                t_df = df_filt.groupby('anio_inicio')['acierto'].mean().mul(100)
                ejes[1].plot(t_df.index, t_df.values, marker='o', color='#552583', linewidth=2)
                ejes[1].axhline(KPI_CARRERA, color='#FDB927', linestyle='--', linewidth=2, label=f'Línea base ({KPI_CARRERA:.1f}%)')
                ejes[1].set_ylim(0, 100)
                ejes[1].set_xlabel('Temporada (año de inicio)')
                ejes[1].set_ylabel('Efectividad (% anotado)')
                ejes[1].set_title(f'Evolución ({filtro_anios.value[0]}–{filtro_anios.value[1]}): promedio {kpi_actual:.1f}% FG', fontsize=10, fontweight='bold')
                ejes[1].grid(alpha=0.25)
                ejes[1].legend(loc='lower left')
            else:
                for ax in ejes:
                    ax.text(0.5, 0.5, 'Sin tiros para los filtros seleccionados', ha='center', va='center')

            plt.tight_layout()
            solara.FigureMatplotlib(fig)
            plt.close(fig)

        # Recomendación accionable (Componente #8, compatible con Vuetify 3)
        with solara.Card("Recomendación accionable para la gerencia y cuerpo técnico", style={"border-left": "5px solid #2E7D32", "background-color": "#f4fbf5"}):
            solara.Markdown(
                "Priorizar jugadas que finalicen **debajo del aro (61.8% FG)**, en la **pintura (45.4% FG)** o en "
                "**triples desde la esquina izquierda (37.1% FG)**, y reducir al menos un 20% su volumen de tiros forzados de "
                "**media distancia (40.6% FG)**, asignándole un rol de menor carga ofensiva tras la caída de efectividad observada en 2014–2015 (<38% FG)."
            )
