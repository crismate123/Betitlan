from base64 import b64encode
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from plotly.subplots import make_subplots

import historico as H
import modelos as M
import statslab as S

CARPETA_DISENO = M.RAIZ / "Diseño"
LOGO = CARPETA_DISENO / "Betitlán.png"
FOTO_AUTOR = CARPETA_DISENO / "Tu guiso favorito.jpeg"
BUHO = CARPETA_DISENO / "Martingalo negro.jpeg"

# ==========================================
# 1. Configuración inicial de la página
# ==========================================
st.set_page_config(
    page_title="BETiTLÁN",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==========================================
# 2. Paleta
# ==========================================
OLIVO = "#6B7A2F"          # color principal
OLIVO_OSCURO = "#3F4A1A"
OLIVO_SUAVE = "#F5F7EC"    # superficies con un tinte de olivo
BORDE = "#E1E6CF"
TINTA = "#262B14"          # texto principal
TINTA_2 = "#5C6247"        # texto secundario
TINTA_3 = "#8C917B"        # texto atenuado
REJILLA = "#ECEFE1"
AZUL = "#3D5A9E"           # segunda serie
GRIS = "#A9AE99"           # serie neutra (empates, referencias)

# Identidad de cada serie. El par olivo/azul se validó para daltonismo (protanopia y
# deuteranopia); un segundo color cálido junto al olivo se confunde con él.
MODELOS = {
    "Pi-ratings + CatBoost": {"pref": "pi", "color": OLIVO, "corto": "Pi-ratings", "tipo": "modelo"},
    "Dixon-Coles": {"pref": "dc", "color": AZUL, "corto": "Dixon-Coles", "tipo": "modelo"},
    "Mezcla 50/50": {"pref": "mz", "color": f"linear-gradient(90deg, {OLIVO} 50%, {AZUL} 50%)",
                     "corto": "Mezcla", "tipo": "mezcla"},
    "Mercado": {"pref": "mk", "color": "#6F7466", "corto": "Mercado", "tipo": "referencia"},
    "Tasa base": {"pref": "base", "color": "#B9BDA9", "corto": "Tasa base", "tipo": "referencia"},
}
CONTENDIENTES = [m for m, d in MODELOS.items() if d["tipo"] == "modelo"]

# Columnas de la tabla resumen: (nombre, formato, True si menor es mejor)
METRICAS = [
    ("Log loss", "{:.4f}", True), ("RPS", "{:.4f}", True), ("Brier", "{:.4f}", True),
    ("Acierto", "{:.1f}%", False), ("Marcador exacto", "{:.1f}%", False),
    ("LL marcador", "{:.4f}", True), ("MAE goles", "{:.3f}", True),
]

# Definición formal de cada métrica. Reproducen lo que calculan `metricas_1x2` y
# `metricas_marcador` en modelos.py: si esas funciones cambian, esto cambia con ellas.
FORMULAS_METRICAS = [
    ("Log loss", "Pérdida logarítmica del 1X2",
     r"-\frac{1}{n}\sum_{i=1}^{n}\ln p_{i,r_i}",
     "La métrica principal. Mide la probabilidad que el modelo le dio al resultado que ocurrió y "
     "castiga con dureza la confianza mal puesta. Tirar un volado de tres caras vale 1.0986."),
    ("RPS", "Ranked probability score",
     r"\frac{1}{2n}\sum_{i=1}^{n}\sum_{k=1}^{2}\Big(\sum_{j\le k}p_{i,j}-\sum_{j\le k}o_{i,j}\Big)^{2}",
     "El estándar en futbol. Respeta el orden local, empate, visitante: confundir local con empate "
     "cuesta menos que confundir local con visitante."),
    ("Brier", "Error cuadrático de las probabilidades",
     r"\frac{1}{n}\sum_{i=1}^{n}\sum_{j\in\{1,X,2\}}\left(p_{i,j}-o_{i,j}\right)^{2}",
     "Error cuadrático entre las tres probabilidades y lo ocurrido. Más tolerante que el log loss "
     "con los pronósticos muy confiados que fallan."),
    ("Acierto", "Aciertos del resultado más probable",
     r"\frac{100}{n}\sum_{i=1}^{n}\mathbb{1}\big[\arg\max_{j}p_{i,j}=r_i\big]",
     "Porcentaje de partidos en que el resultado con mayor probabilidad fue el que ocurrió. Fácil "
     "de leer, pero ignora qué tan seguro estaba el modelo."),
    ("Marcador exacto", "Aciertos del marcador más probable",
     r"\frac{100}{n}\sum_{i=1}^{n}\mathbb{1}\big[(\hat g^{L}_i,\hat g^{V}_i)=(g^{L}_i,g^{V}_i)\big]",
     "Porcentaje de partidos en que el marcador más probable fue el exacto. Su techo ronda el 14%: "
     "ni el 1-1 ni el 1-0 ocurren más que eso."),
    ("LL marcador", "Pérdida logarítmica del marcador",
     r"-\frac{1}{n}\sum_{i=1}^{n}\ln P_i\big(g^{L}_i,g^{V}_i\big)",
     "La métrica justa para un pronóstico de marcadores: evalúa la matriz completa, no solo su "
     "celda más alta."),
    ("MAE goles", "Error absoluto medio de los goles",
     r"\frac{1}{2n}\sum_{i=1}^{n}\Big(\big|g^{L}_i-\hat\lambda_i\big|+\big|g^{V}_i-\hat\mu_i\big|\Big)",
     "Distancia promedio entre los goles esperados y los anotados, en goles por equipo."),
]

# ==========================================
# 3. CSS
# ==========================================
st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Great+Vibes&family=Cinzel:wght@400;600;700&family=Montserrat:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {{ font-family: 'Montserrat', sans-serif !important; }}
    #MainMenu {{visibility: hidden;}}
    header {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    .stApp {{ background-color: #FFFFFF; }}

    .top-header {{
        background: linear-gradient(135deg, {OLIVO_OSCURO} 0%, {OLIVO} 100%);
        color: white;
        padding: 1.8rem 3rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-top: -3.5rem;
        margin-bottom: 2rem;
        border-radius: 0 0 10px 10px;
        box-shadow: 0 4px 15px rgba(63, 74, 26, 0.18);
    }}
    .header-titles {{ display: flex; flex-direction: column; }}
    .title-text {{ font-size: 1.8rem; font-weight: 700; margin: 0; letter-spacing: 2px; text-transform: uppercase; }}
    .subtitle-text {{ font-size: 1rem; font-weight: 300; margin-top: 5px; color: #E3E9CC; }}
    .author-signature {{ font-family: 'Great Vibes', cursive !important; font-size: 2.5rem; margin: 0; color: #F1F4E4; }}
    .logo-header {{ height: 68px; width: auto; display: block; filter: drop-shadow(0 1px 1.5px rgba(0,0,0,0.35)); }}

    /* Pie de página: búho de Martingalo a la izquierda y la firma a la derecha, en la misma línea.
       Va al final de la página, después de todas las pestañas, y se desplaza con ella. */
    .pie {{ display: flex; justify-content: space-between; align-items: center; margin-top: 2rem; padding: 0 2rem; }}
    .pie .footer-signature {{ margin: 0; padding: 0; line-height: 1; }}
    .buho-pie {{ height: 52px; width: auto; display: block; }}

    /* Pestañas. Se seleccionan por rol ARIA y no por data-baseweb: Streamlit cambió de
       librería de pestañas y los atributos internos ya no son los mismos entre versiones. */
    .stTabs [role="tablist"] {{ gap: 8px; border-bottom: none !important; box-shadow: none !important; }}
    .stTabs [role="tab"] {{ background-color: {OLIVO_SUAVE} !important; border-radius: 8px 8px 0 0 !important; padding: 12px 30px !important; height: auto !important; border: 1px solid {BORDE} !important; border-bottom: none !important; transition: all 0.3s ease; }}
    .stTabs [role="tab"] p {{ color: {TINTA_2} !important; font-size: 1.05rem !important; font-weight: 500 !important; }}
    .stTabs [role="tab"][aria-selected="true"] {{ background-color: {OLIVO} !important; border-color: {OLIVO} !important; }}
    .stTabs [role="tab"][aria-selected="true"] p {{ color: #FFFFFF !important; font-weight: 600 !important; }}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
    .stTabs .react-aria-SelectionIndicator {{ display: none !important; }}
    .stTabs [role="tabpanel"] {{
        background-color: #FFFFFF;
        border: 1px solid {BORDE};
        border-top: 3px solid {OLIVO};
        border-radius: 0 8px 8px 8px;
        padding: 2.5rem 3rem 3rem 3rem !important;
        min-height: 60vh;
    }}
    .stTabs [role="tabpanel"] h2 {{
        color: {TINTA}; font-weight: 600; margin-bottom: 0.6rem;
        border-bottom: 1px solid {BORDE}; padding-bottom: 10px;
    }}
    .intro {{ color: {TINTA_2}; font-size: 1.05rem; line-height: 1.65; max-width: 110ch; }}

    /* Tarjetas de métricas */
    [data-testid="stMetric"] {{
        background: #FFFFFF; border: 1px solid {BORDE}; border-radius: 10px;
        padding: 1rem 1.2rem; transition: all 0.3s ease;
    }}
    [data-testid="stMetric"]:hover {{ border-color: {OLIVO}; transform: translateY(-2px); box-shadow: 0 6px 16px rgba(107,122,47,0.10); }}
    [data-testid="stMetricValue"] {{ color: {TINTA} !important; font-weight: 700 !important; }}
    [data-testid="stMetricLabel"] {{ color: {TINTA_2} !important; }}
    [data-testid="stMetricLabel"] p {{ font-size: 0.98rem !important; }}
    /* Distintivo del mejor modelo: borde olivo y sin flecha, que ahí no significa nada */
    .st-key-metrica_mejor [data-testid="stMetric"] {{ border: 1px solid {OLIVO}; border-left: 4px solid {OLIVO}; background: {OLIVO_SUAVE}; }}
    .st-key-metrica_mejor [data-testid="stMetricDelta"] svg {{ display: none; }}
    .st-key-metrica_mejor [data-testid="stMetricDelta"] {{ font-weight: 600; color: {OLIVO} !important; }}

    .stButton > button {{
        background: {OLIVO} !important; color: white !important; border: none !important;
        border-radius: 8px !important; padding: 0.7rem 1.4rem !important; font-weight: 600 !important;
        transition: all 0.3s ease;
    }}
    .stButton > button:hover {{ background: {OLIVO_OSCURO} !important; transform: translateY(-2px); }}

    .section-title {{ color: {TINTA}; font-weight: 600; font-size: 1.2rem; margin: 0 0 0.3rem 0; }}
    .section-caption {{ color: {TINTA_2}; font-size: 0.95rem; line-height: 1.6; margin-bottom: 1rem; max-width: 120ch; }}
    .sep {{ border: 0; border-top: 1px solid {BORDE}; margin: 2.2rem 0; }}
    .stRadio [data-testid="stWidgetLabel"] p {{ color: {TINTA_2} !important; font-weight: 500; }}

    /* Tabla resumen */
    .tabla-metricas {{ width: 100%; border-collapse: collapse; font-size: 0.95rem; font-variant-numeric: tabular-nums; }}
    .tabla-metricas th {{
        color: {OLIVO}; font-size: 0.76rem; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase;
        text-align: right; padding: 0.7rem 0.9rem; border-bottom: 2px solid {OLIVO}; white-space: nowrap;
    }}
    .tabla-metricas th:first-child, .tabla-metricas td:first-child {{ text-align: left; }}
    .tabla-metricas td {{ padding: 0.75rem 0.9rem; border-bottom: 1px solid {BORDE}; text-align: right; color: {TINTA}; }}
    .tabla-metricas tr.referencia td {{ color: {TINTA_3}; }}
    .tabla-metricas tr.corte td {{ border-top: 2px solid {BORDE}; }}
    .tabla-metricas td.mejor {{ font-weight: 700; color: {OLIVO_OSCURO}; background: {OLIVO_SUAVE}; }}
    .tabla-metricas .nombre {{ font-weight: 600; white-space: nowrap; }}
    .punto {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 0.55rem; }}
    .etiqueta {{ font-size: 0.72rem; font-weight: 600; letter-spacing: 0.8px; text-transform: uppercase; color: {TINTA_3}; margin-left: 0.5rem; }}

    /* Tabla de fórmulas */
    .st-key-tabla_formulas {{ background: {OLIVO_SUAVE}; border: 1px solid {BORDE} !important; border-radius: 10px; padding: 0.4rem 1.4rem 1rem 1.4rem !important; }}
    .st-key-tabla_formulas .katex {{ color: {TINTA} !important; font-size: 1rem; }}
    .st-key-tabla_formulas [data-testid="stElementContainer"] {{ margin-bottom: 0; }}
    .tabla-encabezado {{ color: {OLIVO}; font-size: 0.78rem; font-weight: 700; letter-spacing: 1.4px; text-transform: uppercase; margin: 0.2rem 0 0.1rem 0; }}
    .formula-sigla {{ color: {TINTA}; font-size: 1.05rem; font-weight: 600; margin: 0; }}
    .formula-nombre {{ color: {TINTA_2}; font-size: 0.82rem; line-height: 1.4; margin: 0.15rem 0 0 0; }}
    .formula-lectura {{ color: {TINTA_2}; font-size: 0.88rem; line-height: 1.6; margin: 0; }}
    .fila-sep {{ border: 0; border-top: 1px solid {BORDE}; margin: 0.55rem 0; }}

    /* Fichas de los modelos */
    .info-card {{ background: #FFFFFF; border: 1px solid {BORDE}; border-left: 3px solid {OLIVO}; border-radius: 10px; padding: 1.2rem 1.4rem; height: 100%; min-height: 15.5rem; }}
    .info-card h4 {{ color: {TINTA}; font-size: 1rem; font-weight: 600; margin: 0 0 0.6rem 0; padding: 0; }}
    .info-card p {{ color: {TINTA_2}; font-size: 0.92rem; line-height: 1.65; margin: 0; }}

    /* ---------- Pestaña: Histórico Liga MX ---------- */
    .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 0.9rem; margin: 0.4rem 0 0.6rem 0; }}
    .tile {{ background: #FFFFFF; border: 1px solid {BORDE}; border-radius: 10px; padding: 0.95rem 1.1rem; }}
    .tile.acento {{ border-left: 4px solid {OLIVO}; background: {OLIVO_SUAVE}; }}
    .tile-label {{ color: {TINTA_2}; font-size: 0.88rem; font-weight: 500; }}
    .tile-value {{ color: {TINTA}; font-size: 1.85rem; font-weight: 700; line-height: 1.25; }}
    .tile-sub {{ color: {TINTA_3}; font-size: 0.8rem; margin-top: 0.1rem; }}
    .tile-sub b {{ color: {OLIVO_OSCURO}; font-weight: 600; }}

    /* Barra segmentada del cara a cara */
    .barra-h2h {{ display: flex; gap: 2px; height: 28px; margin: 0.6rem 0 0.4rem 0; }}
    .barra-h2h div {{ display: flex; align-items: center; padding-left: 0.6rem; border-radius: 4px; color: #FFFFFF; font-size: 0.85rem; font-weight: 600; white-space: nowrap; overflow: hidden; min-width: 0; }}
    .leyenda-h2h {{ display: flex; gap: 1.4rem; flex-wrap: wrap; color: {TINTA_2}; font-size: 0.88rem; margin-bottom: 1rem; }}
    .tabla-metricas.compacta th {{ padding: 0.6rem 0.45rem; letter-spacing: 0.5px; white-space: normal; }}
    .tabla-metricas.compacta td {{ padding: 0.65rem 0.45rem; }}
    .tabla-metricas.compacta td:not(.izq) {{ white-space: nowrap; }}
    .tabla-metricas td.gana {{ font-weight: 700; color: {TINTA}; }}
    .tabla-metricas td.centro, .tabla-metricas th.centro {{ text-align: center; }}
    .tabla-metricas td.izq, .tabla-metricas th.izq {{ text-align: left; }}

    .nota {{ background: {OLIVO_SUAVE}; border: 1px solid {BORDE}; border-left: 3px solid {OLIVO}; border-radius: 8px; padding: 0.9rem 1.2rem; color: {TINTA_2}; font-size: 0.9rem; line-height: 1.6; margin-top: 1.2rem; }}
    .aviso-pie {{ color: {TINTA_3}; font-size: 0.82rem; text-align: center; margin-top: 1.6rem; }}
    [data-testid="stDataFrame"] {{ border: 1px solid {BORDE}; border-radius: 8px; }}

    /* ---------- Pestaña: Pronóstico de jornada ---------- */
    .partido {{ background: #FFFFFF; border: 1px solid {BORDE}; border-radius: 12px; padding: 1.1rem 1.3rem 1rem 1.3rem; margin-bottom: 1.1rem; transition: all 0.3s ease; }}
    .partido:hover {{ border-color: {OLIVO}; box-shadow: 0 6px 18px rgba(107,122,47,0.10); }}
    .partido-meta {{ display: flex; justify-content: space-between; align-items: center; color: {TINTA_3}; font-size: 0.82rem; }}
    .pick {{ background: {OLIVO_SUAVE}; color: {OLIVO_OSCURO}; border: 1px solid {BORDE}; border-radius: 999px; padding: 0.15rem 0.75rem; font-weight: 600; font-size: 0.78rem; }}
    .partido-equipos {{ display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 0.9rem; margin: 0.6rem 0 0.1rem 0; }}
    .partido-equipos .eq {{ font-size: 1.3rem; font-weight: 700; color: {TINTA}; }}
    .partido-equipos .eq.l {{ text-align: right; }}
    .partido-equipos .vs {{ color: {TINTA_3}; font-size: 0.8rem; font-weight: 500; }}
    .partido .leyenda-h2h {{ justify-content: space-between; margin-bottom: 0; font-size: 0.8rem; }}
    .partido-datos {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.6rem; margin-top: 0.8rem; border-top: 1px solid {BORDE}; padding-top: 0.75rem; }}
    .dato-l {{ color: {TINTA_3}; font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.3px; font-weight: 600; }}
    .dato-v {{ color: {TINTA}; font-size: 1.05rem; font-weight: 700; }}
    .dato-s {{ color: {TINTA_3}; font-size: 0.74rem; }}
    .partido-momios {{ color: {TINTA_2}; font-size: 0.82rem; margin-top: 0.7rem; }}
    .partido-momios b {{ color: {OLIVO_OSCURO}; }}

    /* ---------- Pestaña: Acerca del autor ---------- */
    .autor-nombre {{ font-family: 'Cinzel', serif !important; font-size: 2.6rem; font-weight: 700; color: {TINTA}; letter-spacing: 2px; margin: 0 0 0.2rem 0; line-height: 1.15; }}
    .autor-rol {{ color: {OLIVO}; font-size: 1.05rem; font-weight: 600; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 1.2rem; }}
    .autor-bio {{ color: {TINTA_2}; font-size: 1.5rem !important; font-weight: 300; line-height: 1.6 !important; max-width: 46ch; margin-top: 1.2rem; }}
    [data-testid="stImage"] img {{ border-radius: 12px; border: 2px solid {BORDE}; box-shadow: 0 10px 30px rgba(63,74,26,0.18); }}
    .contacto-grid {{ display: flex; flex-wrap: wrap; gap: 0.8rem; margin-top: 1.4rem; }}
    .contacto-chip {{ display: inline-flex; align-items: center; background: {OLIVO_SUAVE}; border: 1px solid {BORDE}; border-radius: 999px; padding: 0.55rem 1.1rem; color: {OLIVO_OSCURO} !important; text-decoration: none !important; font-size: 0.95rem; font-weight: 500; transition: all 0.25s ease; }}
    .contacto-chip:hover {{ background: {OLIVO}; border-color: {OLIVO}; color: #FFFFFF !important; transform: translateY(-2px); }}
    .info-card li {{ color: {TINTA_2}; font-size: 0.92rem; line-height: 1.65; margin: 0; }}
    .info-card ul {{ margin: 0; padding-left: 1.1rem; }}
    .info-card.baja {{ min-height: 0; }}

    .footer-signature {{ font-family: 'Great Vibes', cursive !important; font-size: 2.2rem; text-align: right; color: {TINTA_3}; margin-top: 2rem; padding-right: 2rem; }}
    </style>
""", unsafe_allow_html=True)


# ==========================================
# 4. Datos y cálculo
# ==========================================
@st.cache_data(show_spinner=False)
def datos_validacion(sello):
    """Pronósticos fuera de muestra de ambos modelos. `sello` (fecha del archivo) invalida la caché."""
    return M.cargar_validacion()


@st.cache_data(show_spinner=False)
def datos_historico(sello):
    """Todos los partidos jugados. `sello` (fecha de partidos.csv) invalida la caché al descargar datos nuevos."""
    return H.cargar()


@st.cache_data(show_spinner=False)
def datos_pronostico(sello_partidos, sello_proximos):
    """Pronóstico de los partidos por jugar. Se recalcula solo cuando cambian los datos descargados."""
    return M.pronosticar()


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
RONDAS = {"Quarter-Finals": "Cuartos de final", "Semi-Finals": "Semifinales", "Final": "Final",
          "First Preliminary Round": "Play-in, primera ronda", "Second Preliminary Round": "Play-in, segunda ronda",
          "Preliminary Round": "Play-in", "1st Leg": "ida", "2nd Leg": "vuelta", "1st leg": "ida", "2nd leg": "vuelta"}


def etiqueta_ronda(fila):
    """'Jornada 17' en fase regular; el nombre de la ronda, traducido, en liguilla."""
    if fila.fase == "Regular" and pd.notna(fila.jornada):
        return f"Jornada {int(fila.jornada)}"
    texto = str(fila.ronda)
    for ingles, espanol in RONDAS.items():
        texto = texto.replace(ingles, espanol)
    return texto


def tarjeta_partido(p, mk):
    """Tarjeta de un partido pronosticado: probabilidades 1X2, marcador, goles y momios justos."""
    probs = [mk["p1"], mk["px"], mk["p2"]]
    k = int(np.argmax(probs))
    pick = [f"Gana {p.eq_local}", "Empate", f"Gana {p.eq_visitante}"][k]
    if probs[k] < 0.40:
        pick += " · parejo"
    segmentos = [(p.eq_local, probs[0], OLIVO), ("Empate", probs[1], "#8E937F"), (p.eq_visitante, probs[2], AZUL)]
    barra = "".join(f"<div style='flex:{v:.4f} 1 0;background:{c}'>{v:.0%}</div>" for _, v, c in segmentos)
    leyenda = "".join(f"<span><span class='punto' style='background:{c}'></span>{n}</span>" for n, _, c in segmentos)
    (gl, gv, pm), otros = mk["marcadores"][0], mk["marcadores"][1:3]
    alternativas = " · ".join(f"{a}-{b}" for a, b, _ in otros)
    hora = f" · {p.hora_mx}" if isinstance(p.hora_mx, str) else ""
    html = f"""
        <div class="partido">
            <div class="partido-meta"><span>{DIAS[p.fecha.weekday()]} {p.fecha:%d/%m}{hora} · {p.ciudad_local}</span>
                <span class="pick">{pick}</span></div>
            <div class="partido-equipos"><span class="eq l">{p.eq_local}</span><span class="vs">vs</span>
                <span class="eq v">{p.eq_visitante}</span></div>
            <div class="barra-h2h">{barra}</div>
            <div class="leyenda-h2h">{leyenda}</div>
            <div class="partido-datos">
                <div><div class="dato-l">Marcador probable</div><div class="dato-v">{gl}-{gv}</div>
                     <div class="dato-s">{pm:.0%} · luego {alternativas}</div></div>
                <div><div class="dato-l">Goles esperados</div><div class="dato-v">{mk['goles_l']:.2f} – {mk['goles_v']:.2f}</div>
                     <div class="dato-s">total {mk['goles_l'] + mk['goles_v']:.2f}</div></div>
                <div><div class="dato-l">Más de 2.5</div><div class="dato-v">{mk['mas_25']:.0%}</div>
                     <div class="dato-s">momio justo {momio(mk['mas_25'])}</div></div>
                <div><div class="dato-l">Ambos anotan</div><div class="dato-v">{mk['ambos']:.0%}</div>
                     <div class="dato-s">momio justo {momio(mk['ambos'])}</div></div>
            </div>
            <div class="partido-momios">Momios justos · {p.eq_local} <b>{momio(probs[0])}</b> · empate
                <b>{momio(probs[1])}</b> · {p.eq_visitante} <b>{momio(probs[2])}</b></div>
        </div>"""
    # En una sola línea: Markdown trataría las líneas con sangría como bloque de código
    return " ".join(linea.strip() for linea in html.splitlines())


@st.cache_data(show_spinner=False)
def datos_lab(sello):
    """Histórico enriquecido con coordenadas, pi-ratings y forma reciente para el Stats lab."""
    return S.preparar(H.cargar())


def valor_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_txt(p):
    """Valor p con su signo: 'p < 0.001' o 'p = 0.123'."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def datos_hover(*columnas):
    """customdata de Plotly que mezcla texto y números sin convertir todo a texto
    (np.column_stack lo haría y los formatos numéricos del hover dejarían de funcionar)."""
    return np.array(list(zip(*columnas)), dtype=object)


def mapa_base(fig, titulo, altura=520, zoom=3.55):
    """Mapa de México sobre teselas claras, con el mismo tema que el resto de las gráficas."""
    estilo_grafica(fig, titulo, altura=altura, leyenda=False)
    fig.update_layout(hovermode="closest", margin=dict(l=0, r=0, t=58, b=0),
                      map=dict(style="carto-positron", center=dict(lat=24.2, lon=-102.2), zoom=zoom))
    return fig


# Sin zoom con la rueda del ratón: en una página larga, el mapa atraparía el desplazamiento.
# Se acerca con los botones + y − de la barra del mapa o con doble clic.
CONFIG_MAPA = {"scrollZoom": False, "displayModeBar": True, "displaylogo": False,
               "modeBarButtonsToRemove": ["select2d", "lasso2d", "toImage"]}

# Escala secuencial de un solo tono (claro a oscuro) y divergente azul - neutro - olivo
ESCALA_OLIVO = [[0, "#E6EBCB"], [0.5, "#9BAA55"], [1, "#333D12"]]
# En los mapas el extremo claro debe distinguirse del fondo gris de las teselas
ESCALA_MAPA = [[0, "#C2CC7E"], [0.5, "#7C8C34"], [1, "#262E0C"]]
ESCALA_DIVERGENTE = [[0, "#2C4580"], [0.25, "#8FA3CF"], [0.5, "#F1F2EC"], [0.75, "#A9B56B"], [1, "#3F4A1A"]]


def pct(x, dec=1):
    return "—" if pd.isna(x) else f"{x * 100:.{dec}f}%"


def momio(prob):
    """Momio decimal justo para una probabilidad."""
    return "—" if pd.isna(prob) or prob <= 0 else f"{1 / prob:.2f}"


def tiles_html(tiles):
    """Fila de tarjetas: cada una es (etiqueta, valor, nota al pie[, True si va resaltada])."""
    partes = []
    for t in tiles:
        clase = "tile acento" if len(t) > 3 and t[3] else "tile"
        sub = f"<div class='tile-sub'>{t[2]}</div>" if t[2] else ""
        partes.append(f"<div class='{clase}'><div class='tile-label'>{t[0]}</div>"
                      f"<div class='tile-value'>{t[1]}</div>{sub}</div>")
    return f"<div class='tiles'>{''.join(partes)}</div>"


def tabla_simple(encabezados, filas, alineacion=None, compacta=False):
    """Tabla HTML con el estilo de la app. `alineacion` lleva 'izq', 'centro' o '' por columna.
    `compacta` reduce el relleno para tablas de muchas columnas en espacios angostos."""
    alineacion = alineacion or [""] * len(encabezados)
    th = "".join(f"<th class='{a}'>{e}</th>" for e, a in zip(encabezados, alineacion))
    tr = "".join("<tr>" + "".join(f"<td class='{a} {c[1] if isinstance(c, tuple) else ''}'>"
                                  f"{c[0] if isinstance(c, tuple) else c}</td>"
                                  for c, a in zip(fila, alineacion)) + "</tr>" for fila in filas)
    clase = "tabla-metricas compacta" if compacta else "tabla-metricas"
    return f"<table class='{clase}'><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>"


def probs(df, pref):
    return df[[f"{pref}_p1", f"{pref}_px", f"{pref}_p2"]].to_numpy()


def perdida_por_partido(df, pref):
    p = np.clip(probs(df, pref), 1e-12, 1)
    return -np.log(p[np.arange(len(df)), df.y.to_numpy()])


def evaluar(df):
    """Métricas de cada modelo y referencia sobre los mismos partidos."""
    y = df.y.to_numpy()
    res = {}
    for nombre, d in MODELOS.items():
        m = M.metricas_1x2(probs(df, d["pref"]), y)
        if d["tipo"] == "modelo":
            m.update(M.metricas_marcador(df, d["pref"]))
        res[nombre] = m
    return res


def curva_calibracion(df, pref, minimo=25):
    """Probabilidad pronosticada vs. frecuencia observada, juntando los tres resultados."""
    c = pd.DataFrame({"p": probs(df, pref).ravel(), "o": np.eye(3)[df.y.to_numpy()].ravel()})
    c["bin"] = pd.cut(c.p, np.arange(0, 1.0001, 0.1))
    t = c.groupby("bin", observed=True).agg(n=("o", "size"), predicho=("p", "mean"), real=("o", "mean"))
    return t[t.n >= minimo]


def estilo_grafica(fig, titulo, altura=340, leyenda=True):
    """Tema claro consistente para toda figura Plotly: fondo blanco, rejilla tenue y título
    anclado arriba a la izquierda con la leyenda debajo."""
    fig.update_layout(
        title=dict(text=titulo, x=0, xanchor="left", yref="container", y=1.0, yanchor="top",
                   pad=dict(t=14, l=6), font=dict(color=TINTA, size=16)),
        height=altura,
        margin=dict(l=10, r=10, t=88 if leyenda else 58, b=10),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Montserrat, sans-serif", color=TINTA_2, size=12),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDE, font=dict(color=TINTA, family="Montserrat, sans-serif")),
        showlegend=leyenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.015, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=TINTA_2, size=12), itemsizing="constant"),
        barcornerradius=4,
    )
    fig.update_xaxes(gridcolor=REJILLA, linecolor=BORDE, zeroline=False)
    fig.update_yaxes(gridcolor=REJILLA, linecolor=BORDE, zerolinecolor=BORDE)
    return fig


def tabla_html(met):
    """Tabla resumen. Se resalta el mejor valor de cada columna entre los dos modelos."""
    mejores = {}
    for col, _, menor in METRICAS:
        vals = {m: met[m][col] for m in CONTENDIENTES if col in met[m]}
        mejores[col] = (min if menor else max)(vals, key=vals.get)

    filas = []
    previo = None
    for nombre, d in MODELOS.items():
        clases = []
        if d["tipo"] != "modelo":
            clases.append("referencia")
        if previo == "modelo" and d["tipo"] != "modelo":
            clases.append("corte")
        previo = d["tipo"]
        etiqueta = "" if d["tipo"] == "modelo" else f"<span class='etiqueta'>{d['tipo']}</span>"
        celdas = [f"<td class='nombre'><span class='punto' style='background:{d['color']}'></span>{nombre}{etiqueta}</td>"]
        for col, fmt, _ in METRICAS:
            if col not in met[nombre]:
                celdas.append("<td>—</td>")
            else:
                cls = " class='mejor'" if mejores[col] == nombre else ""
                celdas.append(f"<td{cls}>{fmt.format(met[nombre][col])}</td>")
        filas.append(f"<tr class='{' '.join(clases)}'>{''.join(celdas)}</tr>")

    encabezado = "".join(f"<th>{c}</th>" for c in ["Modelo"] + [m[0] for m in METRICAS])
    return f"<table class='tabla-metricas'><thead><tr>{encabezado}</tr></thead><tbody>{''.join(filas)}</tbody></table>"


# ==========================================
# 5. Encabezado
# ==========================================
@st.cache_data(show_spinner=False)
def logo_encabezado(ruta: str, sello: float) -> str:
    """El logo trae letras blancas con sombra sobre un fondo blanco opaco, que sobre el olivo se vería
    como un rectángulo blanco. Se usa el contorno gris de cada letra como su trazo, en blanco, y el resto
    queda transparente. Devuelve el PNG en base64 para incrustarlo en el HTML. `sello` invalida la caché
    si se reemplaza la imagen."""
    lum = np.asarray(Image.open(ruta).convert("L"), dtype=float)
    alfa = np.clip((255 - lum) / 60, 0, 1) ** 0.7
    rgba = np.zeros(lum.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = (alfa * 255).astype(np.uint8)
    logo = Image.fromarray(rgba, "RGBA")
    caja = logo.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()   # quita el margen vacío
    if caja:
        logo = logo.crop(caja)
    return _png_base64(logo)


@st.cache_data(show_spinner=False)
def buho_esquina(ruta: str, sello: float) -> str:
    """El búho viene en trazo negro sobre un fondo gris muy claro (JPEG, sin transparencia). La opacidad
    sale de qué tan oscuro es cada píxel: el trazo queda negro y el fondo (~247) transparente, con los
    bordes suavizados."""
    lum = np.asarray(Image.open(ruta).convert("L"), dtype=float)
    rgba = np.zeros(lum.shape + (4,), dtype=np.uint8)
    rgba[..., 3] = (np.clip((240 - lum) / 220, 0, 1) * 255).astype(np.uint8)
    return _png_base64(Image.fromarray(rgba, "RGBA"))


def _png_base64(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return b64encode(buf.getvalue()).decode()


if LOGO.exists():
    marca = (f"<img class='logo-header' alt='Martingalo Lab · Por Materanda' "
             f"src='data:image/png;base64,{logo_encabezado(str(LOGO), LOGO.stat().st_mtime)}'>")
else:
    marca = "<div class='author-signature'>Por Materanda</div>"
st.markdown(f"""
    <div class="top-header">
        <div class="header-titles">
            <div class="title-text">BETiTLÁN</div>
            <div class="subtitle-text">Pronóstico de marcadores · Liga MX</div>
        </div>
        {marca}
    </div>
""", unsafe_allow_html=True)

# ==========================================
# 6. Pestañas
# ==========================================
tab_pronostico, tab_modelos, tab_historico, tab_lab, tab_autor = st.tabs(
    ["Pronóstico de jornada", "Selección de modelos", "Histórico Liga MX", "Stats lab", "Acerca del autor"])

# --- CONTENIDO PESTAÑA: PRONÓSTICO DE JORNADA ---
with tab_pronostico:
    st.markdown("""
        <h2>Pronóstico de jornada</h2>
        <p class="intro">Probabilidades de cada partido por jugar, calculadas con los dos motores de BETiTLÁN
        entrenados con todo lo jugado hasta hoy. Cada probabilidad viene con su <b>momio justo</b>: si tu casa
        de apuestas paga más que ese número, la apuesta tiene valor según el modelo.</p>
    """, unsafe_allow_html=True)

    ruta_partidos, ruta_proximos = H.DATA / "partidos.csv", H.DATA / "proximos.csv"
    with st.spinner("Entrenando los modelos y calculando el pronóstico..."):
        pron = datos_pronostico(ruta_partidos.stat().st_mtime, ruta_proximos.stat().st_mtime)

    hist_p = datos_historico(ruta_partidos.stat().st_mtime)
    clave_modelo = "mz"            # sin jornada por pronosticar, el resumen usa la mezcla
    if pron.empty:
        st.info("Todavía no hay partidos programados en los datos. El calendario se actualiza solo los lunes y "
                "los jueves; en cuanto se publiquen los siguientes partidos aparecerán aquí.")
    else:
        cortos = H.nombres_cortos()
        pron = pron.assign(eq_local=pron.local_id.map(cortos).fillna(pron.local),
                           eq_visitante=pron.visitante_id.map(cortos).fillna(pron.visitante))
        pron["grupo"] = pron.apply(etiqueta_ronda, axis=1)

        # Jornadas disponibles, en orden de fecha. Un partido suelto de una jornada anterior es un pendiente.
        resumen_g = pron.groupby("grupo", sort=False).agg(inicio=("fecha", "min"), fin=("fecha", "max"),
                                                          n=("match_id", "size")).sort_values("inicio")
        completas = resumen_g[resumen_g.n >= 3]
        por_defecto = completas.index[0] if len(completas) else resumen_g.index[0]

        def nombre_grupo(g):
            r = resumen_g.loc[g]
            fechas = f"{r.inicio:%d/%m}" if r.inicio == r.fin else f"{r.inicio:%d/%m} al {r.fin:%d/%m}"
            pendiente = " · pendiente" if r.n < 3 and len(completas) else ""
            return f"{g}{pendiente} · {fechas} · {r.n} partido{'s' if r.n != 1 else ''}"

        c1, c2 = st.columns([2, 3])
        grupo = c1.selectbox("Jornada", list(resumen_g.index), index=list(resumen_g.index).index(por_defecto),
                             format_func=nombre_grupo, key="p_grupo")
        MODELOS_PRON = {"Mezcla de ambos (recomendado)": "mz", "Pi-ratings + CatBoost": "pi", "Dixon-Coles": "dc"}
        modelo_txt = c2.radio("Modelo", list(MODELOS_PRON), horizontal=True, key="p_modelo")
        clave_modelo = MODELOS_PRON[modelo_txt]

        jornada = pron[pron.grupo == grupo].sort_values(["fecha", "hora_mx"]).reset_index(drop=True)
        mks = [M.mercados(M.matriz_modelo(f, clave_modelo)) for _, f in jornada.iterrows()]
        torneo_txt = f"{jornada.torneo.iloc[0]} {jornada.anio_torneo.iloc[0]}"
        st.markdown(
            f"<p class='section-caption' style='margin-top:0.4rem'>{grupo} del {torneo_txt}. Modelos entrenados con "
            f"{len(hist_p):,} partidos, el último del {hist_p.fecha.max():%d/%m/%Y}. La mezcla promedia las matrices "
            "de marcadores de los dos modelos; en la validación fue más precisa que cualquiera por separado.</p>",
            unsafe_allow_html=True)
        hoy = pd.Timestamp.now(tz="America/Mexico_City").normalize().tz_localize(None)
        if jornada.fecha.min() < hoy:
            st.warning("Algunos partidos de esta jornada ya pasaron. Actualiza los datos con "
                       "`python descargar_datos.py --refrescar` para pronosticar lo que sigue.")

        # ---------- Tarjetas de la jornada ----------
        columnas = st.columns(2, gap="large")
        for i, (p, mk) in enumerate(zip(jornada.itertuples(), mks)):
            columnas[i % 2].markdown(tarjeta_partido(p, mk), unsafe_allow_html=True)

        with st.expander("Ver la jornada en tabla"):
            st.markdown(tabla_simple(
                ["Partido", "Local", "Empate", "Visitante", "Marcador", "Goles esperados", "Más de 2.5", "Ambos anotan"],
                [[f"{p.eq_local} vs {p.eq_visitante}", pct(mk["p1"], 0), pct(mk["px"], 0), pct(mk["p2"], 0),
                  "{}-{}".format(*mk["marcadores"][0][:2]), f"{mk['goles_l']:.2f} – {mk['goles_v']:.2f}",
                  pct(mk["mas_25"], 0), pct(mk["ambos"], 0)] for p, mk in zip(jornada.itertuples(), mks)],
                ["izq", "", "", "", "centro", "", "", ""]), unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Detalle de un partido ----------
        st.markdown("<p class='section-title'>Partido a detalle</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Todos los mercados de un partido salen de la misma matriz de marcadores: "
            "cada celda es la probabilidad de ese resultado exacto.</p>", unsafe_allow_html=True)
        nombres_p = [f"{p.eq_local} vs {p.eq_visitante}" for p in jornada.itertuples()]
        i_sel = st.selectbox("Partido", range(len(jornada)), format_func=lambda i: nombres_p[i], key=f"p_partido_{grupo}")
        fila = jornada.iloc[i_sel]
        matriz = M.matriz_modelo(fila, clave_modelo)
        mk = mks[i_sel]

        d1, d2 = st.columns([3, 2], gap="large")
        with d1:
            ejes = ["0", "1", "2", "3", "4", "5 o más"]
            m6 = matriz[:6, :6].copy()
            m6[5, :5] = matriz[5:, :5].sum(0)
            m6[:5, 5] = matriz[:5, 5:].sum(1)
            m6[5, 5] = matriz[5:, 5:].sum()
            fig = go.Figure(go.Heatmap(
                z=m6 * 100, x=ejes, y=ejes, xgap=2, ygap=2, showscale=False, colorscale=ESCALA_OLIVO,
                text=[[f"{v * 100:.1f}" for v in f_] for f_ in m6], texttemplate="%{text}",
                hovertemplate=f"{fila.eq_local} %{{y}} – %{{x}} {fila.eq_visitante}: %{{z:.1f}}%<extra></extra>"))
            estilo_grafica(fig, f"Probabilidad de cada marcador (%) · {nombres_p[i_sel]}", altura=430, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title_text=f"goles de {fila.eq_visitante}", type="category", showgrid=False)
            fig.update_yaxes(title_text=f"goles de {fila.eq_local}", type="category", autorange="reversed", showgrid=False)
            st.plotly_chart(fig, width="stretch")
        with d2:
            lineas = [(f"Gana {fila.eq_local}", mk["p1"]), ("Empate", mk["px"]), (f"Gana {fila.eq_visitante}", mk["p2"]),
                      (f"{fila.eq_local} o empate", mk["p1"] + mk["px"]),
                      (f"{fila.eq_visitante} o empate", mk["p2"] + mk["px"]),
                      ("Más de 1.5 goles", mk["mas_15"]), ("Más de 2.5 goles", mk["mas_25"]),
                      ("Menos de 2.5 goles", 1 - mk["mas_25"]), ("Más de 3.5 goles", mk["mas_35"]),
                      ("Ambos anotan", mk["ambos"]), ("Al menos uno no anota", 1 - mk["ambos"])]
            st.markdown(tabla_simple(["Mercado", "Probabilidad", "Momio justo"],
                                     [[n, pct(v), momio(v)] for n, v in lineas], ["izq", "", ""], compacta=True),
                        unsafe_allow_html=True)

        # ---------- Los dos modelos y el contexto ----------
        st.markdown("<br>", unsafe_allow_html=True)
        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("<p class='section-title'>Los dos modelos, lado a lado</p>", unsafe_allow_html=True)
            filas_m = []
            for nombre, clave in (("Pi-ratings + CatBoost", "pi"), ("Dixon-Coles", "dc"), ("Mezcla", "mz")):
                x = M.mercados(M.matriz_modelo(fila, clave))
                filas_m.append([(nombre, "gana" if clave == clave_modelo else ""), f"{x['goles_l']:.2f} – {x['goles_v']:.2f}",
                                pct(x["p1"], 0), pct(x["px"], 0), pct(x["p2"], 0), "{}-{}".format(*x["marcadores"][0][:2])])
            st.markdown(tabla_simple(["Modelo", "Goles esperados", "Local", "Empate", "Visitante", "Marcador"], filas_m,
                                     ["izq", "", "", "", "", "centro"], compacta=True), unsafe_allow_html=True)
            dif_modelos = abs(M.mercados(M.matriz_modelo(fila, "pi"))["p1"] - M.mercados(M.matriz_modelo(fila, "dc"))["p1"])
            st.markdown(
                f"<p class='section-caption' style='margin-top:0.9rem'>Los modelos difieren en "
                f"{dif_modelos * 100:.0f} puntos en la probabilidad del local. "
                + ("Coinciden: el pronóstico es más confiable." if dif_modelos < 0.04 else
                   "Discrepan: conviene tratar este partido con más cautela.") + "</p>", unsafe_allow_html=True)
        with e2:
            st.markdown("<p class='section-title'>Contexto del partido</p>", unsafe_allow_html=True)
            cc_p = H.cara_a_cara(H.filtrar(hist_p, 5, "Todas"), fila.eq_local, fila.eq_visitante)["total"]
            h2h = (f"{cc_p['gana_a']} – {cc_p['empates']} – {cc_p['gana_b']}" if cc_p["PJ"] else "sin partidos")
            st.markdown(tiles_html([
                ("Forma del local", f"{fila.forma_pts5_local:.1f}", "puntos por partido, últimos 5"),
                ("Forma del visitante", f"{fila.forma_pts5_visitante:.1f}", "puntos por partido, últimos 5"),
                ("Altitud", f"{fila.dif_altitud:+,.0f} m", f"estadio a {fila.altitud_local:,.0f} m"),
                ("Viaje del visitante", f"{fila.distancia_km:,.0f} km",
                 f"descanso: {fila.dias_descanso_local:.0f} y {fila.dias_descanso_visitante:.0f} días"),
                ("Últimos 5 años", h2h, f"gana {fila.eq_local} – empates – gana {fila.eq_visitante}"),
            ]), unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Calculadora de valor ----------
        st.markdown("<p class='section-title'>Calculadora de valor</p>", unsafe_allow_html=True)
        st.markdown(
            f"<p class='section-caption'>Escribe los momios decimales que ofrece tu casa de apuestas para "
            f"<b>{nombres_p[i_sel]}</b>. El valor esperado es lo que ganarías o perderías en promedio por cada "
            "$100, si las probabilidades del modelo fueran exactas.</p>", unsafe_allow_html=True)
        v1, v2, v3 = st.columns(3)
        entradas = [(v1, f"Gana {fila.eq_local}", mk["p1"]), (v2, "Empate", mk["px"]), (v3, f"Gana {fila.eq_visitante}", mk["p2"])]
        tiles_valor = []
        for k, (col, nombre, prob) in enumerate(entradas):
            cuota = col.number_input(f"Momio: {nombre}", min_value=1.01, max_value=100.0, value=None, step=0.05,
                                     format="%.2f", placeholder=f"justo: {momio(prob)}", key=f"p_momio_{grupo}_{i_sel}_{k}")
            if cuota:
                ve = prob * cuota - 1
                tiles_valor.append((nombre, f"{ve * 100:+.1f}%",
                                    f"modelo {pct(prob, 0)} · la casa implica {pct(1 / cuota, 0)}", ve > 0))
        if tiles_valor:
            st.markdown(tiles_html(tiles_valor), unsafe_allow_html=True)
            if len(tiles_valor) == 3:
                margen = sum(1 / st.session_state[f"p_momio_{grupo}_{i_sel}_{k}"] for k in range(3)) - 1
                st.markdown(f"<p class='section-caption'>Margen de la casa en este partido: {margen * 100:.1f}%. "
                            "Las apuestas resaltadas tienen valor esperado positivo según el modelo.</p>",
                            unsafe_allow_html=True)
        st.markdown(
            "<div class='nota'><b>Antes de apostar.</b> En la validación, los momios de cierre del mercado "
            "pronosticaron mejor que estos modelos: saben de lesiones, alineaciones y noticias que aquí no entran. "
            "Un valor esperado positivo puede ser un error del modelo y no de la casa, sobre todo cuando la "
            "diferencia es grande. Úsalo como una señal para investigar el partido, no como una orden.</div>",
            unsafe_allow_html=True)

    # ---------- Jornada anterior: pronóstico contra resultado ----------
    if M.RUTA_VALIDACION.exists():
        val_p = datos_validacion(M.RUTA_VALIDACION.stat().st_mtime).sort_values(["fecha", "match_id"])
        ult = val_p.iloc[-1]
        if pd.notna(ult.jornada):
            previa = val_p[(val_p.anio_torneo == ult.anio_torneo) & (val_p.torneo == ult.torneo)
                           & (val_p.jornada == ult.jornada)]
            titulo_prev = f"Jornada {int(ult.jornada)}"
        else:
            previa = val_p[val_p.fecha >= ult.fecha - pd.Timedelta(days=3)]
            titulo_prev = "Última ronda"
        a_corto = dict(zip(hist_p.local, hist_p.eq_local))
        pref = clave_modelo
        pp = previa[[f"{pref}_p1", f"{pref}_px", f"{pref}_p2"]].to_numpy()
        elegido = pp.argmax(1)
        aciertos = int((elegido == previa.y.to_numpy()).sum())
        st.markdown("<hr class='sep'>", unsafe_allow_html=True)
        st.markdown(f"<p class='section-title'>Cómo le fue al modelo: {titulo_prev.lower()}</p>", unsafe_allow_html=True)
        st.markdown(
            f"<p class='section-caption'>Pronósticos hechos sin conocer el resultado, con "
            f"{'el modelo elegido arriba' if not pron.empty else 'la mezcla de ambos modelos'}. Acertó el resultado en <b>{aciertos} de {len(previa)}</b> partidos. Una sola jornada es "
            "muy poca muestra: el desempeño de fondo está en la pestaña Selección de modelos.</p>",
            unsafe_allow_html=True)
        ETIQ = ["Local", "Empate", "Visitante"]
        filas_prev = []
        for x, probs_x, e in zip(previa.itertuples(), pp, elegido):
            bien = e == x.y
            filas_prev.append([
                f"{x.fecha:%d/%m}", f"{a_corto.get(x.local, x.local)} vs {a_corto.get(x.visitante, x.visitante)}",
                pct(probs_x[0], 0), pct(probs_x[1], 0), pct(probs_x[2], 0), ETIQ[e],
                (f"{int(x.goles_local)} – {int(x.goles_visitante)}", "gana"), ETIQ[x.y],
                ("Acierto" if bien else "Fallo", "gana" if bien else "")])
        st.markdown(tabla_simple(
            ["Fecha", "Partido", "Local", "Empate", "Visitante", "Pronóstico", "Marcador", "Resultado", ""],
            filas_prev, ["izq", "izq", "", "", "", "izq", "centro", "izq", "izq"], compacta=True),
            unsafe_allow_html=True)

    st.markdown("<p class='aviso-pie'>BETiTLÁN es una herramienta de análisis. Ningún pronóstico garantiza "
                "un resultado; apuesta solo lo que puedas permitirte perder.</p>", unsafe_allow_html=True)

# --- CONTENIDO PESTAÑA: HISTÓRICO LIGA MX ---
with tab_historico:
    st.markdown("""
        <h2>Histórico Liga MX</h2>
        <p class="intro">Lo que ha pasado en la liga, ordenado según las preguntas que se hace quien va a apostar:
        qué tan seguido ocurre cada resultado, cómo rinde cada equipo en casa y fuera, qué ha pasado entre dos
        rivales y dónde han acertado o fallado las casas de apuestas. Cada frecuencia viene con su <b>momio
        justo</b> (1 ÷ probabilidad): si una casa paga más que eso por el mismo evento, la apuesta ha tenido
        valor en promedio.</p>
    """, unsafe_allow_html=True)

    hist = datos_historico((H.DATA / "partidos.csv").stat().st_mtime)

    # ---------- Filtros: una sola fila que gobierna toda la pestaña ----------
    f1, f2 = st.columns([3, 2])
    PERIODOS_H = {"Últimos 3 años": 3, "Últimos 5 años": 5, "Últimos 10 años": 10,
                  f"Todo desde {hist.fecha.min():%Y}": None}
    periodo_h = f1.radio("Periodo", list(PERIODOS_H), index=1, horizontal=True, key="h_periodo")
    fase_h = f2.radio("Fase", ["Todas", "Fase regular", "Liguilla"], horizontal=True, key="h_fase")
    hf = H.filtrar(hist, PERIODOS_H[periodo_h], fase_h)

    VISTAS = ["Panorama de la liga", "Equipos", "Cara a cara", "Contra el mercado"]
    vista = st.segmented_control("Vista", VISTAS, default=VISTAS[0], key="h_vista",
                                 label_visibility="collapsed") or VISTAS[0]
    st.markdown(
        f"<p class='section-caption' style='margin-top:0.6rem'>{len(hf):,} partidos entre el "
        f"{hf.fecha.min():%d/%m/%Y} y el {hf.fecha.max():%d/%m/%Y}.</p>" if len(hf) else
        "<p class='section-caption'>No hay partidos con esos filtros.</p>",
        unsafe_allow_html=True,
    )

    if len(hf) == 0:
        pass

    # ======================= Vista 1: panorama =======================
    elif vista == "Panorama de la liga":
        r = H.resumen_liga(hf)
        st.markdown("<p class='section-title'>Tasas base</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Lo que ocurre en un partido cualquiera, antes de saber quién juega. "
            "Es el punto de partida de cualquier análisis: un pronóstico solo aporta si se aleja de estas "
            "cifras con buenas razones.</p>", unsafe_allow_html=True)
        st.markdown(tiles_html([
            ("Gana el local", pct(r["local"]), f"momio justo <b>{momio(r['local'])}</b>", True),
            ("Empate", pct(r["empate"]), f"momio justo <b>{momio(r['empate'])}</b>"),
            ("Gana el visitante", pct(r["visitante"]), f"momio justo <b>{momio(r['visitante'])}</b>"),
            ("Goles por partido", f"{r['goles']:.2f}",
             f"local {r['goles_local']:.2f} · visitante {r['goles_visitante']:.2f}"),
            ("Más de 2.5 goles", pct(r["mas_25"]), f"momio justo <b>{momio(r['mas_25'])}</b>"),
            ("Ambos anotan", pct(r["ambos_anotan"]), f"momio justo <b>{momio(r['ambos_anotan'])}</b>"),
        ]), unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Tendencia por año ----------
        st.markdown("<p class='section-title'>Cómo ha cambiado la liga</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Las tasas base no son fijas. Si la ventaja de local o el número de "
            "goles se han movido, conviene dar más peso a los años recientes. El primer y el último año del "
            "periodo pueden estar incompletos.</p>", unsafe_allow_html=True)
        tend = H.tendencia_anual(hf)
        t1, t2 = st.columns(2, gap="large")
        with t1:
            fig = go.Figure()
            for col, nombre, color in (("local", "Gana el local", OLIVO), ("empate", "Empate", GRIS),
                                       ("visitante", "Gana el visitante", AZUL)):
                fig.add_trace(go.Scatter(x=tend.index, y=tend[col], name=nombre, mode="lines+markers",
                                         line=dict(color=color, width=2),
                                         marker=dict(size=8, color=color, line=dict(color="#FFFFFF", width=2)),
                                         hovertemplate="%{y:.1%}"))
            estilo_grafica(fig, "Resultado por año", altura=380)
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(dtick=1 if len(tend) <= 12 else 2)
            st.plotly_chart(fig, width="stretch")
        with t2:
            fig = go.Figure()
            for col, nombre, color in (("mas_25", "Más de 2.5 goles", OLIVO), ("ambos_anotan", "Ambos anotan", AZUL)):
                fig.add_trace(go.Scatter(x=tend.index, y=tend[col], name=nombre, mode="lines+markers",
                                         line=dict(color=color, width=2),
                                         marker=dict(size=8, color=color, line=dict(color="#FFFFFF", width=2)),
                                         hovertemplate="%{y:.1%}"))
            estilo_grafica(fig, "Mercados de goles por año", altura=380)
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(dtick=1 if len(tend) <= 12 else 2)
            st.plotly_chart(fig, width="stretch")

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Goles: distribución y líneas ----------
        st.markdown("<p class='section-title'>Goles totales y líneas de más/menos</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>A la izquierda, cuántos goles tiene un partido. A la derecha, la misma "
            "información convertida a las líneas que ofrecen las casas, con el momio que sería justo para cada "
            "lado.</p>", unsafe_allow_html=True)
        d1, d2 = st.columns([3, 2], gap="large")
        with d1:
            dist = H.distribucion_goles(hf)
            etiquetas = [str(i) for i in dist.index[:-1]] + [f"{dist.index[-1]} o más"]
            fig = go.Figure(go.Bar(x=etiquetas, y=dist.values, width=0.28,
                                   marker=dict(color=OLIVO, line_width=0),
                                   text=[f"{v:.0%}" for v in dist.values], textposition="outside",
                                   textfont=dict(color=TINTA, size=11),
                                   hovertemplate="%{x} goles: %{y:.1%}<extra></extra>"))
            estilo_grafica(fig, "Partidos según su total de goles", altura=380, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(title_text="goles en el partido", type="category")
            st.plotly_chart(fig, width="stretch")
        with d2:
            lg = H.lineas_goles(hf)
            st.markdown(tabla_simple(
                ["Línea", "Más de", "Momio justo", "Menos de", "Momio justo"],
                [[f"{x.linea:.1f}", pct(x.mas), f"{x.momio_mas:.2f}", pct(x.menos), f"{x.momio_menos:.2f}"]
                 for x in lg.itertuples()], ["izq", "", "", "", ""]), unsafe_allow_html=True)
            st.markdown(
                f"<p class='section-caption' style='margin-top:0.9rem'>Ejemplo de lectura: el más de 2.5 ha "
                f"ocurrido en el {pct(r['mas_25'])} de los partidos, así que vale la pena solo si el momio "
                f"supera {momio(r['mas_25'])}.</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Marcadores ----------
        st.markdown("<p class='section-title'>Marcadores más frecuentes</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Porcentaje de partidos que terminaron con cada marcador. Ninguno pasa "
            "de uno de cada siete u ocho partidos: por eso el marcador exacto paga tanto y se acierta tan "
            "poco.</p>", unsafe_allow_html=True)
        mm = H.matriz_marcadores(hf)
        m1, m2 = st.columns([3, 2], gap="large")
        with m1:
            ejes = ["0", "1", "2", "3", "4", "5 o más"]
            fig = go.Figure(go.Heatmap(
                z=mm * 100, x=ejes, y=ejes, xgap=2, ygap=2, showscale=False,
                colorscale=[[0, "#F7F9EF"], [0.5, "#A9B56B"], [1, OLIVO_OSCURO]],
                text=[[f"{v * 100:.1f}" for v in fila] for fila in mm], texttemplate="%{text}",
                hovertemplate="local %{y} – %{x} visitante: %{z:.1f}% de los partidos<extra></extra>"))
            estilo_grafica(fig, "Frecuencia de cada marcador (%)", altura=420, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title_text="goles del visitante", type="category", side="bottom", showgrid=False)
            fig.update_yaxes(title_text="goles del local", type="category", autorange="reversed", showgrid=False)
            st.plotly_chart(fig, width="stretch")
        with m2:
            orden = np.dstack(np.unravel_index(np.argsort(mm, axis=None)[::-1][:8], mm.shape))[0]
            st.markdown(tabla_simple(
                ["Marcador", "Frecuencia", "Momio justo"],
                [[f"{i}-{j}".replace("5", "5+"), pct(mm[i, j]), momio(mm[i, j])] for i, j in orden],
                ["izq", "", ""]), unsafe_allow_html=True)
            st.markdown("<p class='section-caption' style='margin-top:0.9rem'>Local primero. Los ocho "
                        "marcadores más repetidos del periodo.</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Contexto: altitud, clásicos y liguilla ----------
        st.markdown("<p class='section-title'>Lo que mueve la ventaja de local</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>La altitud es el factor de contexto con más peso en la Liga MX: "
            "cuando el local juega mucho más alto que la ciudad del visitante, gana bastante más seguido. "
            "Los clásicos y la liguilla, en cambio, tienden a emparejar los partidos.</p>",
            unsafe_allow_html=True)
        a1, a2 = st.columns(2, gap="large")
        with a1:
            alt = H.por_altitud(hf)
            fig = go.Figure(go.Bar(
                x=list(alt.index), y=alt.local, width=0.34, marker=dict(color=OLIVO, line_width=0),
                text=[pct(v, 0) for v in alt.local], textposition="outside", textfont=dict(color=TINTA, size=11),
                customdata=alt.partidos,
                hovertemplate="%{x} m: gana el local %{y:.1%}<br>%{customdata:,} partidos<extra></extra>"))
            fig.add_hline(y=r["local"], line=dict(color=TINTA_3, width=1))
            estilo_grafica(fig, f"Victorias del local según la diferencia de altitud "
                                f"(línea gris: promedio, {pct(r['local'], 0)})", altura=400, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(title_text="altitud del local menos altitud del visitante (m)", tickfont_size=10)
            st.plotly_chart(fig, width="stretch")
        with a2:
            cond = H.por_condicion(hf)
            st.markdown(tabla_simple(
                ["Situación", "Partidos", "Local", "Empate", "Visitante", "Más de 2.5"],
                [[k, f"{int(x.partidos):,}", pct(x.local, 0), pct(x.empate, 0), pct(x.visitante, 0), pct(x.mas_25, 0)]
                 for k, x in cond.iterrows()], ["izq", "", "", "", "", ""], compacta=True), unsafe_allow_html=True)
            st.markdown("<p class='section-caption' style='margin-top:0.9rem'>Los clásicos son América-Chivas, "
                        "América-Pumas, América-Cruz Azul, Tigres-Monterrey y Chivas-Atlas. En la liguilla, "
                        "un partido definido en penales cuenta como empate.</p>", unsafe_allow_html=True)

    # ======================= Vista 2: equipos =======================
    elif vista == "Equipos":
        st.markdown("<p class='section-title'>Rendimiento por equipo</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Cada porcentaje es la frecuencia con que ocurrió ese evento en los "
            "partidos del equipo. Haz clic en el encabezado de una columna para ordenar la tabla.</p>",
            unsafe_allow_html=True)
        e1, e2 = st.columns([2, 3])
        sede = e1.radio("Partidos como", ["Total", "Local", "Visitante"], horizontal=True, key="h_sede")
        solo_actuales = e2.checkbox("Solo equipos del torneo actual", value=True, key="h_actuales")
        actuales = H.equipos_actuales(hist)

        te = H.tabla_equipos(hf, sede)
        if solo_actuales:
            te = te[te.index.isin(actuales)]
        porcentajes = ["gana", "empata", "pierde", "mas_25", "ambos_anotan", "cero", "sin_gol"]
        vista_te = te.assign(**{c: te[c] * 100 for c in porcentajes}).reset_index()
        st.dataframe(
            vista_te, hide_index=True, width="stretch", height=35 * (len(vista_te) + 1) + 3,
            column_config={
                "equipo": st.column_config.TextColumn("Equipo", pinned=True),
                "PJ": st.column_config.NumberColumn("PJ", help="Partidos jugados"),
                "gana": st.column_config.NumberColumn("Gana", format="%.0f%%"),
                "empata": st.column_config.NumberColumn("Empata", format="%.0f%%"),
                "pierde": st.column_config.NumberColumn("Pierde", format="%.0f%%"),
                "gf": st.column_config.NumberColumn("Goles a favor", format="%.2f", help="Por partido"),
                "gc": st.column_config.NumberColumn("Goles en contra", format="%.2f", help="Por partido"),
                "pts": st.column_config.ProgressColumn("Puntos por partido", format="%.2f", min_value=0, max_value=3),
                "mas_25": st.column_config.NumberColumn("Más de 2.5", format="%.0f%%"),
                "ambos_anotan": st.column_config.NumberColumn("Ambos anotan", format="%.0f%%"),
                "cero": st.column_config.NumberColumn("Portería en cero", format="%.0f%%",
                                                      help="Partidos en que no recibió gol"),
                "sin_gol": st.column_config.NumberColumn("Sin anotar", format="%.0f%%",
                                                         help="Partidos en que no anotó"),
            })
        firmes = te[te.PJ >= 30]      # con menos partidos, un extremo es casi siempre ruido
        if len(firmes) >= 2:
            mas_goles, menos_goles = firmes.mas_25.idxmax(), firmes.mas_25.idxmin()
            st.markdown(
                f"<p class='section-caption' style='margin-top:0.9rem'>Mejor rendimiento: <b>{firmes.index[0]}</b> "
                f"con {firmes.pts.iloc[0]:.2f} puntos por partido. Los partidos con más goles son los de "
                f"<b>{mas_goles}</b> ({pct(firmes.mas_25.max(), 0)} con más de 2.5) y los más cerrados los de "
                f"<b>{menos_goles}</b> ({pct(firmes.mas_25.min(), 0)}). Solo se consideran equipos con al menos "
                "30 partidos.</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Local contra visitante ----------
        st.markdown("<p class='section-title'>Fortaleza en casa y fuera</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Puntos por partido de cada equipo como local y como visitante. "
            "Mientras más larga la línea, más depende el equipo de su estadio: son los que conviene "
            "tratar distinto según dónde juegan.</p>", unsafe_allow_html=True)
        lv = H.local_vs_visitante(hf).dropna()
        if solo_actuales:
            lv = lv[lv.index.isin(actuales)]
        lv = lv.sort_values("local")
        fig = go.Figure()
        xs, ys = [], []
        for eq, x in lv.iterrows():
            xs += [x.visitante, x.local, None]
            ys += [eq, eq, None]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#CDD2BD", width=3),
                                 hoverinfo="skip", showlegend=False))
        for col, nombre, color in (("local", "Como local", OLIVO), ("visitante", "Como visitante", AZUL)):
            fig.add_trace(go.Scatter(x=lv[col], y=lv.index, mode="markers", name=nombre,
                                     marker=dict(size=12, color=color, line=dict(color="#FFFFFF", width=2)),
                                     hovertemplate="%{y}: %{x:.2f} pts por partido<extra>" + nombre + "</extra>"))
        estilo_grafica(fig, "Puntos por partido: local frente a visitante", altura=110 + 27 * len(lv))
        fig.update_layout(hovermode="closest")
        fig.update_xaxes(title_text="puntos por partido")
        fig.update_yaxes(showgrid=False)
        st.plotly_chart(fig, width="stretch")

    # ======================= Vista 3: cara a cara =======================
    elif vista == "Cara a cara":
        st.markdown("<p class='section-title'>Historial entre dos equipos</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>El historial directo dice poco cuando son pocos partidos o cuando los "
            "planteles ya cambiaron. Úsalo como contexto, no como pronóstico. Para ver todos los "
            "enfrentamientos, cambia el periodo a «Todo».</p>", unsafe_allow_html=True)
        actuales = H.equipos_actuales(hist)
        todos = sorted(set(hf.eq_local) | set(hf.eq_visitante))
        opciones = [e for e in actuales if e in todos] + [e for e in todos if e not in actuales]
        s1, s2 = st.columns(2)
        eq_a = s1.selectbox("Equipo A", opciones, key="h_a",
                            index=opciones.index("América") if "América" in opciones else 0)
        eq_b = s2.selectbox("Equipo B", opciones, key="h_b",
                            index=opciones.index("Chivas") if "Chivas" in opciones else min(1, len(opciones) - 1))
        cc = H.cara_a_cara(hf, eq_a, eq_b)
        tot = cc["total"]

        if eq_a == eq_b:
            st.info("Elige dos equipos distintos.")
        elif tot["PJ"] == 0:
            st.info(f"{eq_a} y {eq_b} no se enfrentaron con estos filtros. Prueba con un periodo más largo.")
        else:
            segmentos = [(eq_a, tot["gana_a"], OLIVO), ("Empates", tot["empates"], "#8E937F"), (eq_b, tot["gana_b"], AZUL)]
            barra = "".join(
                f"<div style='flex:{n} 1 0;background:{color}' title='{nombre}: {n}'>"
                f"{n if n / tot['PJ'] >= 0.07 else ''}</div>" for nombre, n, color in segmentos if n > 0)
            leyenda = "".join(
                f"<span><span class='punto' style='background:{color}'></span>{nombre}: <b>{n}</b> "
                f"({n / tot['PJ']:.0%})</span>" for nombre, n, color in segmentos)
            st.markdown(f"<div class='barra-h2h'>{barra}</div><div class='leyenda-h2h'>{leyenda}</div>",
                        unsafe_allow_html=True)
            st.markdown(tiles_html([
                ("Partidos", f"{tot['PJ']}", f"{eq_a} local en {cc['a_local']['PJ']}"),
                ("Goles por partido", f"{cc['goles']:.2f}",
                 f"{eq_a} {tot['goles_a']:.2f} · {eq_b} {tot['goles_b']:.2f}"),
                ("Más de 2.5 goles", pct(cc["mas_25"], 0), f"momio justo <b>{momio(cc['mas_25'])}</b>"),
                ("Ambos anotan", pct(cc["ambos_anotan"], 0), f"momio justo <b>{momio(cc['ambos_anotan'])}</b>"),
            ]), unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            h1, h2 = st.columns(2, gap="large")
            with h1:
                st.markdown("<p class='section-title'>Según quién fue local</p>", unsafe_allow_html=True)
                filas = []
                for etiqueta, reg in ((f"En casa de {eq_a}", cc["a_local"]), (f"En casa de {eq_b}", cc["b_local"]),
                                      ("Total", tot)):
                    filas.append([etiqueta, reg["PJ"], reg["gana_a"], reg["empates"], reg["gana_b"],
                                  "—" if reg["PJ"] == 0 else f"{reg['goles_a']:.2f} – {reg['goles_b']:.2f}"])
                st.markdown(tabla_simple(["Sede", "PJ", f"Gana {eq_a}", "Empate", f"Gana {eq_b}", "Goles por partido"],
                                         filas, ["izq", "", "", "", "", ""], compacta=True), unsafe_allow_html=True)
                st.markdown(f"<p class='section-caption' style='margin-top:0.9rem'>Goles por partido: primero "
                            f"los de {eq_a}, después los de {eq_b}.</p>", unsafe_allow_html=True)
            with h2:
                ultimos = cc["partidos"].head(10)
                st.markdown(f"<p class='section-title'>Últimos {len(ultimos)} enfrentamientos</p>",
                            unsafe_allow_html=True)
                filas = []
                for p in ultimos.itertuples():
                    gl, gv = int(p.goles_local), int(p.goles_visitante)
                    nota_fase = "" if p.fase == "Regular" else f" · {p.fase}"
                    filas.append([f"{p.fecha:%d/%m/%Y}", f"{p.torneo} {p.anio_torneo}{nota_fase}",
                                  (p.eq_local, "gana" if gl > gv else ""), (f"{gl} – {gv}", "gana"),
                                  (p.eq_visitante, "gana" if gv > gl else "")])
                st.markdown(tabla_simple(["Fecha", "Torneo", "Local", "Marcador", "Visitante"], filas,
                                         ["izq", "izq", "", "centro", "izq"]), unsafe_allow_html=True)

    # ======================= Vista 4: contra el mercado =======================
    else:
        mr = H.mercado_resumen(hf)
        st.markdown("<p class='section-title'>Qué tan difícil es ganarle a las casas</p>", unsafe_allow_html=True)
        if mr["partidos"] == 0:
            st.info("No hay momios para estos filtros. Los momios de cierre están disponibles desde la temporada 2012-13.")
        else:
            pa = mr["por_apuesta"]
            st.markdown(
                f"<p class='section-caption'>Con los momios de cierre de {mr['partidos']:,} partidos "
                "(disponibles desde 2012-13). El rendimiento es la ganancia o pérdida por cada $100 apostados, "
                "apostando siempre la misma cantidad. Se muestra con el momio promedio del mercado y, como "
                "nota, con el mejor momio disponible entre las casas.</p>", unsafe_allow_html=True)

            def tile_apuesta(nombre, clave):
                return (f"Apostar siempre {nombre}", f"{pa.loc[clave, 'roi'] * 100:+.1f}%",
                        f"con el mejor momio <b>{pa.loc[clave, 'roi_max'] * 100:+.1f}%</b>")

            st.markdown(tiles_html([
                ("Margen promedio de la casa", pct(mr["margen"]), "lo que se queda la casa en cada partido", True),
                tile_apuesta("al local", "Local"), tile_apuesta("al empate", "Empate"),
                tile_apuesta("al visitante", "Visitante"),
            ]), unsafe_allow_html=True)
            st.markdown(
                "<p class='section-caption' style='margin-top:0.6rem'>Apostar a ciegas pierde dinero en los "
                "tres resultados: es el margen de la casa haciendo su trabajo. Buscar el mejor momio entre "
                "varias casas recupera buena parte de esa pérdida.</p>", unsafe_allow_html=True)

            st.markdown("<hr class='sep'>", unsafe_allow_html=True)

            # ---------- Favoritos contra sorpresas ----------
            st.markdown("<p class='section-title'>Favoritos contra sorpresas</p>", unsafe_allow_html=True)
            st.markdown(
                "<p class='section-caption'>Rendimiento de apostar a ciegas según el rango del momio, juntando "
                "los tres resultados de cada partido. En casi todas las ligas los momios altos rinden peor "
                "que los bajos: las sorpresas pagan menos de lo que deberían.</p>", unsafe_allow_html=True)
            rm = H.roi_por_momio(hf)
            rm = rm[rm.apuestas > 0]
            fig = go.Figure()
            for col, nombre, color in (("roi", "Momio promedio", OLIVO), ("roi_max", "Mejor momio del mercado", AZUL)):
                fig.add_trace(go.Bar(
                    x=list(rm.index), y=rm[col] * 100, name=nombre, width=0.2,
                    marker=dict(color=color, line_width=0),
                    text=[f"{v * 100:+.0f}" for v in rm[col]], textposition="outside",
                    textfont=dict(color=TINTA, size=11), customdata=rm.apuestas,
                    hovertemplate="%{y:+.1f} por cada $100<br>%{customdata:,} apuestas"))
            estilo_grafica(fig, "Ganancia o pérdida por cada $100 apostados, según el momio", altura=400)
            fig.update_layout(barmode="group", bargap=0.45)
            fig.update_yaxes(ticksuffix="", zeroline=True, zerolinecolor=TINTA_3, zerolinewidth=1)
            fig.update_xaxes(title_text="momio decimal de la apuesta", type="category")
            st.plotly_chart(fig, width="stretch")
            with st.expander("Ver los datos en tabla"):
                st.markdown(tabla_simple(
                    ["Momio", "Apuestas", "Acertó", "Probabilidad del mercado", "Rendimiento", "Con el mejor momio"],
                    [[k, f"{int(x.apuestas):,}", pct(x.acierto), pct(x.prob_mercado),
                      f"{x.roi * 100:+.1f}%", f"{x.roi_max * 100:+.1f}%"] for k, x in rm.iterrows()],
                    ["izq", "", "", "", "", ""]), unsafe_allow_html=True)

            st.markdown("<hr class='sep'>", unsafe_allow_html=True)

            # ---------- Rentabilidad por equipo ----------
            st.markdown("<p class='section-title'>Equipos que el mercado ha valorado de más o de menos</p>",
                        unsafe_allow_html=True)
            st.markdown(
                "<p class='section-caption'>Qué habría pasado apostando siempre a que gana cada equipo. "
                "«Diferencia» compara lo que ganó con lo que el mercado esperaba: si es positiva, el equipo "
                "rindió más de lo que decían los momios.</p>", unsafe_allow_html=True)
            k1, k2 = st.columns([2, 3])
            sede_m = k1.radio("Partidos como", ["Total", "Local", "Visitante"], horizontal=True, key="h_sede_m")
            solo_act_m = k2.checkbox("Solo equipos del torneo actual", value=True, key="h_actuales_m")
            re_ = H.roi_por_equipo(hf, sede_m)
            if solo_act_m:
                re_ = re_[re_.index.isin(H.equipos_actuales(hist))]
            vista_re = re_.assign(gana=re_.gana * 100, prob_mercado=re_.prob_mercado * 100,
                                  diferencia=re_.diferencia * 100, roi=re_.roi * 100,
                                  roi_max=re_.roi_max * 100).reset_index()
            st.dataframe(
                vista_re[["equipo", "PJ", "gana", "prob_mercado", "diferencia", "momio", "roi", "roi_max"]],
                hide_index=True, width="stretch", height=35 * (len(vista_re) + 1) + 3,
                column_config={
                    "equipo": st.column_config.TextColumn("Equipo", pinned=True),
                    "PJ": st.column_config.NumberColumn("PJ", help="Partidos con momio"),
                    "gana": st.column_config.NumberColumn("Ganó", format="%.1f%%"),
                    "prob_mercado": st.column_config.NumberColumn("Esperado por el mercado", format="%.1f%%",
                                                                  help="Probabilidad promedio que le daban los momios, sin margen"),
                    "diferencia": st.column_config.NumberColumn("Diferencia", format="%+.1f pp"),
                    "momio": st.column_config.NumberColumn("Momio promedio", format="%.2f"),
                    "roi": st.column_config.NumberColumn("Rendimiento", format="%+.1f%%",
                                                         help="Por cada $100 apostados, con el momio promedio"),
                    "roi_max": st.column_config.NumberColumn("Con el mejor momio", format="%+.1f%%"),
                })
            st.markdown(
                "<div class='nota'><b>Cómo leer esta tabla.</b> Un rendimiento positivo en el pasado no "
                "significa que el equipo siga siendo buena apuesta: las casas ajustan sus momios, y con un "
                "par de cientos de partidos la suerte pesa mucho. Un equipo con pocos partidos puede aparecer "
                "arriba o abajo por dos o tres resultados. Además, el momio de cierre no siempre es el que "
                "estaba disponible cuando se apuesta.</div>", unsafe_allow_html=True)

    st.markdown("<p class='aviso-pie'>BETiTLÁN es una herramienta de análisis. Ningún dato histórico garantiza "
                "un resultado futuro; apuesta solo lo que puedas permitirte perder.</p>", unsafe_allow_html=True)

# --- CONTENIDO PESTAÑA: STATS LAB ---
with tab_lab:
    st.markdown("""
        <h2>Stats lab</h2>
        <p class="intro">El laboratorio de BETiTLÁN: la estadística detrás de las tasas del histórico. Dónde pesa
        la localía en el mapa y qué forma tienen los datos. Cada cifra viene con su tamaño de muestra o su
        incertidumbre, porque en futbol casi todo efecto es pequeño frente al ruido.</p>
    """, unsafe_allow_html=True)

    lab = datos_lab((H.DATA / "partidos.csv").stat().st_mtime)
    l1, l2 = st.columns([3, 2])
    PERIODOS_L = {"Últimos 3 años": 3, "Últimos 5 años": 5, "Últimos 10 años": 10,
                  f"Todo desde {lab.fecha.min():%Y}": None}
    periodo_l = l1.radio("Periodo", list(PERIODOS_L), index=2, horizontal=True, key="l_periodo")
    fase_l = l2.radio("Fase", ["Todas", "Fase regular", "Liguilla"], horizontal=True, key="l_fase")
    lf = H.filtrar(lab, PERIODOS_L[periodo_l], fase_l)

    VISTAS_L = ["Geografía", "Distribuciones"]
    vista_l = st.segmented_control("Vista", VISTAS_L, default=VISTAS_L[0], key="l_vista",
                                   label_visibility="collapsed") or VISTAS_L[0]
    st.markdown(
        f"<p class='section-caption' style='margin-top:0.6rem'>{len(lf):,} partidos entre el "
        f"{lf.fecha.min():%d/%m/%Y} y el {lf.fecha.max():%d/%m/%Y}.</p>" if len(lf) else
        "<p class='section-caption'>No hay partidos con esos filtros.</p>", unsafe_allow_html=True)

    if len(lf) < 100:
        st.info("Con menos de 100 partidos la estadística no es confiable. Amplía el periodo o la fase.")

    # ======================= Vista 1: geografía =======================
    elif vista_l == "Geografía":
        pz = S.plazas(lf)
        ve = S.ventaja_equipos(lf)
        st.markdown("<p class='section-title'>El mapa de la localía</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Cada círculo es una plaza. El <b>tamaño</b> indica qué tan seguido gana "
            "ahí el equipo local y el <b>color</b>, la altitud del estadio. Usa los botones + y − del mapa "
            "para separar las plazas del centro del país y pasa el cursor para ver el detalle de cada equipo.</p>",
            unsafe_allow_html=True)
        g1, g2 = st.columns([3, 2], gap="large")
        with g1:
            escala = (pz.gana - pz.gana.min()) / max(pz.gana.max() - pz.gana.min(), 1e-9)
            fig = go.Figure(go.Scattermap(
                lat=pz.lat, lon=pz.lon, mode="markers+text", text=list(pz.index), textposition="top center",
                textfont=dict(size=11, color=TINTA),
                marker=dict(size=12 + 26 * escala, color=pz.altitud, colorscale=ESCALA_MAPA, cmin=0, cmax=2700,
                            opacity=0.88, colorbar=dict(title=dict(text="altitud (m)", side="right"), thickness=10,
                                                        len=0.6, tickfont=dict(size=10), outlinewidth=0)),
                customdata=datos_hover(pz.altitud.round(0), pz.gana * 100, pz.pts, pz.partidos, pz.equipos),
                hovertemplate="<b>%{text}</b> · %{customdata[0]:,.0f} m<br>Gana el local: %{customdata[1]:.0f}% "
                              "de %{customdata[3]} partidos<br>Puntos por partido: %{customdata[2]:.2f}"
                              "<br><br>%{customdata[4]}<extra></extra>"))
            mapa_base(fig, "Victorias del local por plaza")
            st.plotly_chart(fig, width="stretch", config=CONFIG_MAPA)
        with g2:
            vb = ve.sort_values("ventaja")
            fig = go.Figure(go.Bar(
                y=list(vb.index), x=vb.ventaja, orientation="h", width=0.55,
                marker=dict(color=OLIVO, line_width=0),
                customdata=np.column_stack([vb.pts_local, vb.pts_visita, vb.altitud]),
                hovertemplate="%{y}: %{x:+.2f} puntos por partido<br>en casa %{customdata[0]:.2f} · fuera "
                              "%{customdata[1]:.2f}<br>estadio a %{customdata[2]:,.0f} m<extra></extra>"))
            estilo_grafica(fig, "Cuánto más rinde cada equipo en casa", altura=520, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title_text="puntos por partido en casa menos fuera", rangemode="tozero")
            fig.update_yaxes(showgrid=False, tickfont_size=11)
            st.plotly_chart(fig, width="stretch")
        if len(pz) >= 3 and len(ve) >= 3:
            fuertes = pz[pz.partidos >= 30]
            st.markdown(
                f"<p class='section-caption'>La plaza más difícil para el visitante es <b>{fuertes.index[0]}</b> "
                f"(el local gana {pct(fuertes.gana.iloc[0], 0)}) y la más accesible, <b>{fuertes.index[-1]}</b> "
                f"({pct(fuertes.gana.iloc[-1], 0)}). El equipo que más depende de su estadio es "
                f"<b>{ve.index[0]}</b>: suma {ve.ventaja.iloc[0]:.2f} puntos más por partido en casa que fuera. "
                "Ojo: ganar mucho en casa mezcla localía con calidad de plantel; la gráfica de la derecha "
                "separa las dos cosas al comparar a cada equipo consigo mismo.</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Mapa de viajes de un equipo ----------
        st.markdown("<p class='section-title'>Rutas de un equipo</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Elige un equipo para ver cómo le va en cada plaza que visita, o contra "
            "los rivales de cada plaza cuando juega en casa. El tamaño del círculo es el número de partidos y "
            "el color, los puntos por partido que sumó el equipo elegido.</p>", unsafe_allow_html=True)
        v1, v2 = st.columns([2, 3])
        opciones_l = [e for e in H.equipos_actuales(lab) if e in set(lf.eq_local)] or sorted(set(lf.eq_local))
        eq_ruta = v1.selectbox("Equipo", opciones_l, key="l_equipo",
                               index=opciones_l.index("América") if "América" in opciones_l else 0)
        modo_txt = v2.radio("Partidos", ["Cuando visita", "Cuando recibe"], horizontal=True, key="l_modo")
        origen, rutas = S.viajes_equipo(lf, eq_ruta, "visita" if modo_txt == "Cuando visita" else "recibe")
        if origen is None or rutas.empty:
            st.info("Ese equipo no tiene partidos con estos filtros.")
        else:
            r1, r2 = st.columns([3, 2], gap="large")
            with r1:
                lats, lons = [], []
                for x in rutas.itertuples():
                    lats += [origen["lat"], x.lat, None]
                    lons += [origen["lon"], x.lon, None]
                fig = go.Figure()
                fig.add_trace(go.Scattermap(lat=lats, lon=lons, mode="lines",
                                            line=dict(color="#9AA08A", width=1), hoverinfo="skip"))
                fig.add_trace(go.Scattermap(
                    lat=rutas.lat, lon=rutas.lon, mode="markers",
                    marker=dict(size=10 + 22 * np.sqrt(rutas.partidos / rutas.partidos.max()), color=rutas.pts,
                                colorscale=ESCALA_MAPA, cmin=0, cmax=3, opacity=0.9,
                                colorbar=dict(title=dict(text="puntos por partido", side="right"), thickness=10,
                                              len=0.6, tickfont=dict(size=10), outlinewidth=0)),
                    text=list(rutas.index),
                    customdata=np.column_stack([rutas.partidos, rutas.pts, rutas.gana * 100, rutas.gf, rutas.gc, rutas.km]),
                    hovertemplate="<b>%{text}</b> · %{customdata[5]:,.0f} km<br>%{customdata[0]} partidos · "
                                  "%{customdata[1]:.2f} puntos por partido<br>ganó %{customdata[2]:.0f}% · goles "
                                  "%{customdata[3]:.2f} a favor, %{customdata[4]:.2f} en contra<extra></extra>"))
                fig.add_trace(go.Scattermap(lat=[origen["lat"]], lon=[origen["lon"]], mode="markers+text",
                                            marker=dict(size=13, color=AZUL), text=[f"{eq_ruta} (sede)"],
                                            textposition="bottom center", textfont=dict(size=11, color=TINTA),
                                            hovertemplate=f"Sede de {eq_ruta}: {origen['plaza']}<extra></extra>"))
                mapa_base(fig, f"{eq_ruta}: " + ("plazas que visita" if modo_txt == "Cuando visita"
                                                 else "de dónde llegan sus rivales"))
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, width="stretch", config=CONFIG_MAPA)
            with r2:
                tabla_r = rutas.reset_index().rename(columns={rutas.index.name: "plaza"})
                st.dataframe(
                    tabla_r.assign(gana=tabla_r.gana * 100)[["plaza", "km", "partidos", "pts", "gana"]],
                    hide_index=True, width="stretch", height=min(35 * (len(tabla_r) + 1) + 3, 500),
                    column_config={
                        "plaza": st.column_config.TextColumn("Plaza", pinned=True),
                        "km": st.column_config.NumberColumn("Km", format="%.0f", width="small"),
                        "partidos": st.column_config.NumberColumn("PJ", width="small"),
                        "pts": st.column_config.ProgressColumn("Pts por partido", format="%.2f", min_value=0, max_value=3),
                        "gana": st.column_config.NumberColumn("Ganó", format="%.0f%%", width="small"),
                    })
                st.markdown("<p class='section-caption' style='margin-top:0.7rem'>Con menos de 8 o 10 partidos en "
                            "una plaza, el resultado dice más de la suerte que del lugar.</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Distancia y altitud ----------
        st.markdown("<p class='section-title'>Distancia y altitud</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>A la izquierda, los partidos ordenados por kilómetros de viaje y "
            "repartidos en grupos del mismo tamaño; las barras verticales son el intervalo de confianza al 95%. "
            "A la derecha, quién gana según la zona de altitud de cada equipo.</p>", unsafe_allow_html=True)
        k1, k2 = st.columns(2, gap="large")
        with k1:
            pdist = S.por_distancia(lf)
            fig = go.Figure(go.Scatter(
                x=pdist.km, y=pdist.gana, mode="lines+markers", line=dict(color=OLIVO, width=2),
                marker=dict(size=9, color=OLIVO, line=dict(color="#FFFFFF", width=2)),
                error_y=dict(type="data", array=pdist.ic, color="#A9B56B", thickness=1.5, width=4),
                customdata=np.column_stack([pdist.partidos, pdist.pts_visita]),
                hovertemplate="viaje promedio %{x:,.0f} km<br>gana el local %{y:.1%}<br>visitante: "
                              "%{customdata[1]:.2f} pts por partido<br>%{customdata[0]:,} partidos<extra></extra>"))
            fig.add_hline(y=lf.gana_local.mean(), line=dict(color=TINTA_3, width=1))
            estilo_grafica(fig, f"Victorias del local según el viaje (línea gris: promedio, "
                                f"{pct(lf.gana_local.mean(), 0)})", altura=420, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(tickformat=".0%")
            fig.update_xaxes(title_text="kilómetros de viaje del visitante", tickformat=",")
            st.plotly_chart(fig, width="stretch")
        with k2:
            ma, mn = S.matriz_altitud(lf)
            cortas = ["Baja", "Media", "Alta", "Muy alta"]
            fig = go.Figure(go.Heatmap(
                z=ma.to_numpy() * 100, x=cortas, y=cortas, xgap=2, ygap=2, colorscale=ESCALA_OLIVO, showscale=False,
                text=[[("—" if pd.isna(v) else f"{v * 100:.0f}%<br>n={int(n)}") for v, n in zip(fv, fn)]
                      for fv, fn in zip(ma.to_numpy(), mn.to_numpy())], texttemplate="%{text}",
                hovertemplate="local en zona %{y}, visitante de zona %{x}<br>gana el local %{z:.1f}%<extra></extra>"))
            estilo_grafica(fig, "Victorias del local por zona de altitud", altura=420, leyenda=False)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(title_text="zona del visitante", type="category", showgrid=False)
            fig.update_yaxes(title_text="zona del local", type="category", autorange="reversed", showgrid=False)
            st.plotly_chart(fig, width="stretch")
        st.markdown("<p class='section-caption'>Zonas: baja, menos de 700 m (Monterrey, Tijuana, Mazatlán); media, "
                    "700 a 1,700 m (Guadalajara, Torreón, Juárez); alta, 1,700 a 2,100 m (León, Querétaro, "
                    "Aguascalientes, San Luis); muy alta, más de 2,100 m (Ciudad de México, Toluca, Pachuca, "
                    "Puebla).</p>", unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Altitud vs ventaja y regresión ----------
        st.markdown("<p class='section-title'>¿Cuántos goles valen la altitud y el viaje?</p>", unsafe_allow_html=True)
        q1, q2 = st.columns(2, gap="large")
        with q1:
            if len(ve) >= 5:
                r_alt, p_alt = S.stats.pearsonr(ve.altitud, ve.ventaja)
                m_alt, b_alt = np.polyfit(ve.altitud, ve.ventaja, 1)
                xs = np.array([ve.altitud.min(), ve.altitud.max()])
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=xs, y=m_alt * xs + b_alt, mode="lines",
                                         line=dict(color=TINTA_3, width=1), hoverinfo="skip"))
                # Etiquetas alternadas arriba y abajo: los estadios del altiplano quedan muy juntos
                orden_alt = ve.altitud.rank(method="first").astype(int)
                fig.add_trace(go.Scatter(
                    x=ve.altitud, y=ve.ventaja, mode="markers+text", text=list(ve.index),
                    textposition=["top center" if k % 2 else "bottom center" for k in orden_alt],
                    textfont=dict(size=10, color=TINTA_2),
                    marker=dict(size=10, color=OLIVO, line=dict(color="#FFFFFF", width=2)),
                    hovertemplate="%{text}: estadio a %{x:,.0f} m<br>%{y:+.2f} puntos por partido en casa"
                                  "<extra></extra>"))
                estilo_grafica(fig, f"Altitud del estadio y ventaja en casa (r = {r_alt:.2f}, "
                                    f"{p_txt(p_alt)})", altura=440, leyenda=False)
                fig.update_layout(hovermode="closest")
                fig.update_xaxes(title_text="altitud del estadio (m)", tickformat=",")
                fig.update_yaxes(title_text="puntos por partido en casa menos fuera")
                st.plotly_chart(fig, width="stretch")
                if p_alt < 0.05 and r_alt < 0:
                    lectura_alt = ("La relación es negativa: los equipos que más dependen de su casa no son los "
                                   "de altura sino los más aislados, a los que el rival llega tras un viaje largo.")
                elif p_alt < 0.05:
                    lectura_alt = "A mayor altitud del estadio, más rinde el equipo en casa respecto a fuera."
                else:
                    lectura_alt = ("No hay una relación clara entre la altitud del estadio y cuánto más rinde un "
                                   "equipo en casa.")
                st.markdown(f"<p class='section-caption'>Cada punto es un equipo. {lectura_alt}</p>",
                            unsafe_allow_html=True)
        with q2:
            rg = S.regresion_geografica(lf)

            def celda(tabla, fila):
                c, p = tabla.loc[fila, "coef"], tabla.loc[fila, "p"]
                return (f"{c:+.3f}", "gana" if p < 0.05 else ""), valor_p(p)

            filas = []
            for fila in rg["simple"].index[1:]:
                (c1, p1), (c2, p2) = celda(rg["simple"], fila), celda(rg["control"], fila)
                filas.append([fila, c1, p1, c2, p2])
            st.markdown(tabla_simple(
                ["Factor", "Goles", "p", "Goles, descontando la fuerza de los equipos", "p"], filas,
                ["izq", "", "", "", ""], compacta=True), unsafe_allow_html=True)
            alt_c, via_c = rg["control"].iloc[1], rg["control"].iloc[2]

            def lectura(nombre, fila):
                if fila.p < 0.05:
                    return f"{nombre} conserva un efecto propio de {fila.coef:+.2f} goles"
                return f"{nombre} deja de ser significativa: los pi-ratings ya la traen incorporada"

            st.markdown(
                f"<p class='section-caption' style='margin-top:0.9rem'>Regresión lineal de la diferencia de goles "
                f"sobre {rg['n']:,} partidos; en negritas, los efectos con p menor a 0.05. Al descontar la fuerza "
                f"de los equipos (pi-ratings, que se calculan por separado en casa y fuera), "
                f"{lectura('la altitud', alt_c)}, y {lectura('la distancia', via_c)}. La geografía sola explica "
                f"el {rg['r2_simple'] * 100:.1f}% de la variación del marcador; con la fuerza de los equipos, el "
                f"{rg['r2_control'] * 100:.1f}%.</p>", unsafe_allow_html=True)
        st.markdown("<div class='nota'><b>Sobre las sedes.</b> Cada partido se ubica en la sede que tenía el club "
                    "local en esa fecha. La única mudanza registrada es la del Atlante: Estadio Azteca hasta 2007, "
                    "Cancún de 2007 a 2020 y de vuelta al Azteca. Otros cambios temporales de estadio no están "
                    "registrados; se agregan en <code>SEDES_TEMPORALES</code> de <code>descargar_datos.py</code>.</div>",
                    unsafe_allow_html=True)

    # ======================= Vista 2: distribuciones =======================
    elif vista_l == "Distribuciones":
        st.markdown("<p class='section-title'>¿Los goles siguen una Poisson?</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Casi todos los modelos de marcadores, incluidos los de BETiTLÁN, suponen "
            "que los goles de cada equipo siguen una distribución de Poisson. Las barras son lo observado y los "
            "puntos, lo que predice una Poisson con la misma media. Un índice de dispersión cercano a 1 y un valor "
            "p alto indican que el supuesto se sostiene.</p>", unsafe_allow_html=True)
        p1, p2 = st.columns(2, gap="large")
        for col, columna, nombre, color in ((p1, "goles_local", "Goles del local", OLIVO),
                                            (p2, "goles_visitante", "Goles del visitante", AZUL)):
            aj = S.ajuste_poisson(lf[columna])
            ejes = [str(i) for i in aj["k"][:-1]] + [f"{aj['k'][-1]} o más"]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=ejes, y=aj["obs"], name="Observado", width=0.3,
                                 marker=dict(color=color, line_width=0), hovertemplate="%{y:.1%}"))
            fig.add_trace(go.Scatter(x=ejes, y=aj["esp"], name="Poisson", mode="lines+markers",
                                     line=dict(color=TINTA, width=1.5),
                                     marker=dict(size=8, color=TINTA, line=dict(color="#FFFFFF", width=2)),
                                     hovertemplate="%{y:.1%}"))
            estilo_grafica(fig, nombre, altura=360)
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            fig.update_xaxes(type="category", title_text="goles")
            with col:
                st.plotly_chart(fig, width="stretch")
                st.markdown(tiles_html([
                    ("Media", f"{aj['media']:.2f}", f"varianza {aj['varianza']:.2f}"),
                    ("Índice de dispersión", f"{aj['dispersion']:.2f}", "1.00 = Poisson exacta"),
                    ("Ajuste (ji cuadrada)", p_txt(aj['p']),
                     "no se rechaza la Poisson" if aj["p"] >= 0.05 else "se aparta de la Poisson"),
                ]), unsafe_allow_html=True)

        st.markdown("<hr class='sep'>", unsafe_allow_html=True)

        # ---------- Explorador de histogramas ----------
        st.markdown("<p class='section-title'>Explorador de distribuciones</p>", unsafe_allow_html=True)
        st.markdown(
            "<p class='section-caption'>Elige una variable para ver su forma. Al separarla por grupos, cada curva "
            "muestra la proporción de partidos de ese grupo, así se pueden comparar aunque tengan tamaños "
            "distintos.</p>", unsafe_allow_html=True)
        x1, x2 = st.columns([2, 3])
        var_h = x1.selectbox("Variable", list(S.HISTOGRAMAS), key="l_hist")
        SEPARAR = {"Sin separar": None, "Resultado": "resultado_txt", "Fase": "fase_txt", "Torneo": "torneo"}
        sep_h = x2.radio("Separar por", list(SEPARAR), horizontal=True, key="l_sep")
        columna_h, ancho_h, unidad_h = S.HISTOGRAMAS[var_h]
        centros, grupos_h, n_h = S.histograma(lf, columna_h, ancho_h, SEPARAR[sep_h])
        COLORES_GRUPO = {"Gana el local": OLIVO, "Empate": "#8E937F", "Gana el visitante": AZUL,
                         "Fase regular": OLIVO, "Liguilla": AZUL, "Apertura": OLIVO, "Clausura": AZUL}
        ORDEN_GRUPO = ["Gana el local", "Empate", "Gana el visitante", "Fase regular", "Liguilla", "Apertura", "Clausura"]
        fig = go.Figure()
        if SEPARAR[sep_h] is None:
            fig.add_trace(go.Bar(x=centros, y=grupos_h["Todos los partidos"], width=(ancho_h or 1) * 0.86,
                                 marker=dict(color=OLIVO, line_width=0), hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
        else:
            for nombre in sorted(grupos_h, key=lambda g: ORDEN_GRUPO.index(g) if g in ORDEN_GRUPO else 99):
                fig.add_trace(go.Scatter(
                    x=centros, y=grupos_h[nombre], name=nombre, mode="lines+markers",
                    line=dict(color=COLORES_GRUPO.get(nombre, TINTA_3), width=2),
                    marker=dict(size=7, color=COLORES_GRUPO.get(nombre, TINTA_3), line=dict(color="#FFFFFF", width=1.5)),
                    hovertemplate="%{y:.1%}"))
        estilo_grafica(fig, f"{var_h} ({n_h:,} partidos)", altura=420, leyenda=SEPARAR[sep_h] is not None)
        if SEPARAR[sep_h] is None:
            fig.update_layout(hovermode="closest")
        fig.update_yaxes(tickformat=".0%", rangemode="tozero", title_text="proporción de partidos")
        fig.update_xaxes(title_text=unidad_h)
        st.plotly_chart(fig, width="stretch")
        serie_h = lf[columna_h].dropna().astype(float)
        q10, q50, q90 = serie_h.quantile([0.1, 0.5, 0.9])
        st.markdown(tiles_html([
            ("Media", f"{serie_h.mean():,.2f}", f"mediana {q50:,.2f}"),
            ("Desviación estándar", f"{serie_h.std():,.2f}", f"mínimo {serie_h.min():,.2f} · máximo {serie_h.max():,.2f}"),
            ("Del 10% al 90%", f"{q10:,.2f} a {q90:,.2f}", "ocho de cada diez partidos caen aquí"),
            ("Asimetría", f"{serie_h.skew():+.2f}", "0 = simétrica; positiva = cola hacia la derecha"),
        ]), unsafe_allow_html=True)

    st.markdown("<p class='aviso-pie'>BETiTLÁN es una herramienta de análisis. Ningún dato histórico garantiza "
                "un resultado futuro; apuesta solo lo que puedas permitirte perder.</p>", unsafe_allow_html=True)

with tab_modelos:
    st.markdown("""
        <h2>Selección de Modelos</h2>
        <p class="intro">Comparativa fuera de muestra de los dos motores de BETiTLÁN: <b>pi-ratings + CatBoost</b>
        y <b>Dixon-Coles</b>. Ambos pronostican lo mismo, el marcador y el ganador de cada partido de Liga MX,
        usando únicamente información anterior al partido. Como referencia se incluyen el mercado de apuestas
        (momios de cierre sin el margen de la casa) y la tasa base histórica.</p>
    """, unsafe_allow_html=True)

    # ---------- Validación: se calcula una vez y se guarda en disco ----------
    if not M.RUTA_VALIDACION.exists() or not M.validacion_vigente():
        if M.RUTA_VALIDACION.exists():
            st.info("Hay partidos más recientes que la última validación. Puedes actualizarla para incluirlos.")
            texto_boton = "Actualizar validación"
        else:
            st.info("Todavía no existe la validación de los modelos. Calcularla toma entre uno y dos minutos.")
            texto_boton = "Calcular validación"
        if st.button(texto_boton):
            barra = st.progress(0.0, text="Preparando los datos...")
            M.construir_validacion(progreso=lambda f, t: barra.progress(min(float(f), 1.0), text=t))
            barra.empty()
            st.rerun()

    if not M.RUTA_VALIDACION.exists():
        st.stop()

    val = datos_validacion(M.RUTA_VALIDACION.stat().st_mtime)
    # Todo se compara sobre los mismos partidos: los que tienen momio de cierre
    val = val[val.mk_p1.notna()].sort_values(["fecha", "match_id"]).reset_index(drop=True)

    OPCIONES = {"Último año": 1, "Últimos 3 años": 3, "Últimos 5 años": 5,
                f"Desde {val.fecha.min():%Y}": None}
    periodo = st.radio("Periodo de evaluación", list(OPCIONES), index=3, horizontal=True)
    anios = OPCIONES[periodo]
    corte = val.fecha.max() - pd.DateOffset(years=anios) if anios else val.fecha.min()
    df = val[val.fecha >= corte].reset_index(drop=True)

    met = evaluar(df)
    mejor = min(CONTENDIENTES, key=lambda m: met[m]["Log loss"])
    otro = next(m for m in CONTENDIENTES if m != mejor)

    # ---------- Tarjetas: log loss por modelo ----------
    st.markdown("<p class='section-title'>Pérdida logarítmica del 1X2 (log loss)</p>", unsafe_allow_html=True)
    st.markdown(
        f"<p class='section-caption'>Sobre {len(df):,} partidos pronosticados fuera de muestra "
        f"({df.fecha.min():%d/%m/%Y} — {df.fecha.max():%d/%m/%Y}). Menor es mejor. "
        f"Mejor modelo del periodo: <b>{mejor}</b>.</p>",
        unsafe_allow_html=True,
    )
    cols = st.columns(4)
    for col, nombre in zip(cols, ["Pi-ratings + CatBoost", "Dixon-Coles", "Mercado", "Tasa base"]):
        valor = met[nombre]["Log loss"]
        titulo = nombre if MODELOS[nombre]["tipo"] == "modelo" else f"{nombre} · referencia"
        if nombre == mejor:
            with col.container(key="metrica_mejor"):
                st.metric(titulo, f"{valor:.4f}", delta="Mejor modelo", delta_color="off")
        else:
            col.metric(titulo, f"{valor:.4f}",
                       delta=f"{valor - met[mejor]['Log loss']:+.4f} vs. {MODELOS[mejor]['corto']}",
                       delta_color="inverse")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------- Tabla completa de métricas ----------
    st.markdown("<p class='section-title'>Resumen de métricas</p>", unsafe_allow_html=True)
    st.markdown(tabla_html(met), unsafe_allow_html=True)

    dif = met[otro]["Log loss"] - met[mejor]["Log loss"]
    mz = met["Mezcla 50/50"]["Log loss"]
    if mz < met[mejor]["Log loss"]:
        nota_mezcla = (f"Promediar los dos pronósticos da {mz:.4f}, mejor que cualquiera por separado: "
                       "los modelos se equivocan en partidos distintos.")
    else:
        nota_mezcla = f"Promediar los dos pronósticos da {mz:.4f}; en este periodo la mezcla no supera al mejor modelo."
    st.markdown(
        "<p class='section-caption' style='margin-top:0.9rem'>Está resaltado el mejor de los dos modelos en cada "
        "columna. En Acierto y Marcador exacto mayor es mejor; en las demás, menor es mejor. "
        f"La ventaja de {mejor} en log loss es de {dif:.4f}. {nota_mezcla} "
        "La mezcla, el mercado y la tasa base solo se evalúan en el 1X2, por eso no tienen las tres columnas "
        "de marcador.</p>",
        unsafe_allow_html=True,
    )

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Log loss móvil ----------
    # Un torneo tiene unos 170 partidos. En periodos largos se promedia un año completo:
    # con menos, el ruido de partido a partido tapa la diferencia entre modelos.
    ventana = 170 if anios and anios <= 3 else 340
    st.markdown("<p class='section-title'>Estabilidad del error en el tiempo</p>", unsafe_allow_html=True)
    st.markdown(
        f"<p class='section-caption'>Log loss móvil de {ventana} partidos, "
        f"{'cerca de un torneo completo' if ventana == 170 else 'cerca de un año de competencia'}. "
        "Muestra si la ventaja de un modelo es estable o depende de la época, y qué tan lejos queda cada "
        "uno del mercado. Haz clic en la leyenda para aislar una serie.</p>",
        unsafe_allow_html=True,
    )
    fig_movil = go.Figure()
    for nombre in ["Pi-ratings + CatBoost", "Dixon-Coles", "Mercado"]:
        d = MODELOS[nombre]
        # La media móvil se calcula sobre todo el historial y después se recorta al periodo,
        # para que el inicio de la gráfica no quede vacío.
        serie = pd.Series(perdida_por_partido(val, d["pref"])).rolling(ventana, min_periods=ventana // 2).mean()
        serie = serie[(val.fecha >= corte).to_numpy()]
        fig_movil.add_trace(go.Scatter(
            x=val.fecha[serie.index], y=serie, mode="lines", name=nombre,
            line=dict(color=d["color"], width=2),
            hovertemplate="%{y:.4f}",
        ))
    estilo_grafica(fig_movil, f"Log loss móvil ({ventana} partidos) por modelo", altura=400)
    fig_movil.update_yaxes(tickformat=".2f")
    st.plotly_chart(fig_movil, width="stretch")

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Calibración y concordancia ----------
    st.markdown("<p class='section-title'>Calibración y concordancia</p>", unsafe_allow_html=True)
    pi_p1, dc_p1 = df.pi_p1.to_numpy(), df.dc_p1.to_numpy()
    coinciden = (probs(df, "pi").argmax(1) == probs(df, "dc").argmax(1)).mean() * 100
    correlacion = np.corrcoef(pi_p1, dc_p1)[0, 1]
    gana_pi = (perdida_por_partido(df, "pi") < perdida_por_partido(df, "dc")).mean() * 100
    st.markdown(
        "<p class='section-caption'>A la izquierda, si las probabilidades significan lo que dicen: un modelo "
        "calibrado cae sobre la diagonal. A la derecha, qué tanto se parecen los dos pronósticos partido a "
        f"partido. Eligen el mismo resultado en el {coinciden:.0f}% de los partidos, sus probabilidades de "
        f"victoria local tienen una correlación de {correlacion:.2f}, y pi-ratings le dio más probabilidad al "
        f"resultado real en el {gana_pi:.0f}% de los casos.</p>",
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibración perfecta",
                                     line=dict(color=TINTA_3, width=1), hoverinfo="skip"))
        for nombre in CONTENDIENTES:
            d = MODELOS[nombre]
            t = curva_calibracion(df, d["pref"])
            fig_cal.add_trace(go.Scatter(
                x=t.predicho, y=t.real, mode="lines+markers", name=nombre,
                line=dict(color=d["color"], width=2),
                marker=dict(size=9, color=d["color"], line=dict(color="#FFFFFF", width=2)),
                customdata=t.n,
                hovertemplate="pronosticado %{x:.1%}<br>observado %{y:.1%}<br>%{customdata:,} casos<extra>" + nombre + "</extra>",
            ))
        estilo_grafica(fig_cal, "Probabilidad pronosticada vs. frecuencia observada", altura=440)
        fig_cal.update_layout(hovermode="closest")
        fig_cal.update_xaxes(tickformat=".0%", range=[0, 0.9], title_text="probabilidad pronosticada")
        fig_cal.update_yaxes(tickformat=".0%", range=[0, 0.9], title_text="frecuencia observada")
        st.plotly_chart(fig_cal, width="stretch")
    with c2:
        fig_disp = go.Figure()
        fig_disp.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                      line=dict(color=TINTA_3, width=1), hoverinfo="skip"))
        fig_disp.add_trace(go.Scattergl(
            x=pi_p1, y=dc_p1, mode="markers",
            marker=dict(size=6, color=OLIVO, opacity=0.28),
            customdata=np.column_stack([df.local, df.visitante, df.fecha.dt.strftime("%d/%m/%Y")]),
            hovertemplate="%{customdata[0]} vs %{customdata[1]} · %{customdata[2]}"
                          "<br>pi-ratings %{x:.1%} · Dixon-Coles %{y:.1%}<extra></extra>",
        ))
        estilo_grafica(fig_disp, "Probabilidad de victoria local: un punto por partido", altura=440, leyenda=False)
        fig_disp.update_layout(hovermode="closest")
        fig_disp.update_xaxes(tickformat=".0%", range=[0, 0.9], title_text="pi-ratings + CatBoost")
        fig_disp.update_yaxes(tickformat=".0%", range=[0, 0.9], title_text="Dixon-Coles")
        st.plotly_chart(fig_disp, width="stretch")

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Barras: métrica por métrica ----------
    st.markdown("<p class='section-title'>Comparativa métrica por métrica</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='section-caption'>A la izquierda, cuánto mejora cada pronóstico a la tasa base en las tres "
        "métricas de probabilidad: la barra más alta es la mejor. Se muestra como mejora porcentual porque las "
        "diferencias absolutas son de milésimas y en una barra desde cero no se verían. A la derecha, los "
        "aciertos.</p>",
        unsafe_allow_html=True,
    )
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig_mejora = go.Figure()
        columnas = ["Log loss", "RPS", "Brier"]
        for nombre in ["Pi-ratings + CatBoost", "Dixon-Coles", "Mercado"]:
            mejora = [100 * (1 - met[nombre][c] / met["Tasa base"][c]) for c in columnas]
            fig_mejora.add_trace(go.Bar(
                x=columnas, y=mejora, name=nombre, width=0.13,
                marker=dict(color=MODELOS[nombre]["color"], line_width=0),
                text=[f"{v:.1f}%" for v in mejora], textposition="outside",
                textfont=dict(color=TINTA, size=11),
                hovertemplate="%{y:.2f}%",
            ))
        estilo_grafica(fig_mejora, "Mejora sobre la tasa base (mayor = mejor)", altura=400)
        fig_mejora.update_layout(barmode="group", bargap=0.5)
        fig_mejora.update_yaxes(ticksuffix="%", rangemode="tozero")
        st.plotly_chart(fig_mejora, width="stretch")
    with g2:
        fig_acierto = make_subplots(rows=1, cols=2, subplot_titles=("Acierto 1X2", "Marcador exacto"),
                                    horizontal_spacing=0.12, column_widths=[0.62, 0.38])
        for j, (col, nombres) in enumerate([("Acierto", ["Pi-ratings + CatBoost", "Dixon-Coles", "Mercado", "Tasa base"]),
                                            ("Marcador exacto", CONTENDIENTES)], start=1):
            fig_acierto.add_trace(go.Bar(
                x=[MODELOS[n]["corto"] for n in nombres], y=[met[n][col] for n in nombres], width=0.3,
                marker=dict(color=[MODELOS[n]["color"] for n in nombres], line_width=0),
                text=[f"{met[n][col]:.1f}%" for n in nombres], textposition="outside",
                textfont=dict(color=TINTA, size=11), showlegend=False,
                hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
            ), row=1, col=j)
        estilo_grafica(fig_acierto, "Aciertos (mayor = mejor)", altura=400, leyenda=False)
        fig_acierto.update_layout(hovermode="closest")
        fig_acierto.update_annotations(font_color=TINTA_2, font_size=13, yshift=-14)
        fig_acierto.update_yaxes(ticksuffix="%", rangemode="tozero")
        fig_acierto.update_xaxes(tickfont_size=10, tickangle=0)
        st.plotly_chart(fig_acierto, width="stretch")

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Definición formal de las métricas ----------
    st.markdown("<p class='section-title'>Cómo se calcula cada métrica</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='section-caption'>Donde <b>n</b> es el número de partidos, <b>p<sub>i,j</sub></b> la "
        "probabilidad que el modelo dio al resultado j del partido i, <b>o<sub>i,j</sub></b> vale 1 si ese "
        "resultado ocurrió y 0 si no, <b>r<sub>i</sub></b> es el resultado real, <b>g</b> los goles anotados "
        "y <b>λ̂, μ̂</b> los goles esperados de local y visitante.</p>",
        unsafe_allow_html=True,
    )
    anchos = [1.15, 2.5, 3.0]
    with st.container(border=True, key="tabla_formulas"):
        enc = st.columns(anchos, gap="medium")
        for col, titulo_col in zip(enc, ["Métrica", "Definición", "Qué mide y cuándo importa"]):
            col.markdown(f"<p class='tabla-encabezado'>{titulo_col}</p>", unsafe_allow_html=True)
        for sigla, nombre, formula, lectura in FORMULAS_METRICAS:
            st.markdown("<hr class='fila-sep'>", unsafe_allow_html=True)
            f1, f2, f3 = st.columns(anchos, gap="medium")
            f1.markdown(f"<p class='formula-sigla'>{sigla}</p><p class='formula-nombre'>{nombre}</p>",
                        unsafe_allow_html=True)
            with f2:
                st.latex(formula)
            f3.markdown(f"<p class='formula-lectura'>{lectura}</p>", unsafe_allow_html=True)

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Fichas de los modelos comparados ----------
    st.markdown("<p class='section-title'>Los contendientes</p>", unsafe_allow_html=True)
    st.markdown(
        "<p class='section-caption'>Los hiperparámetros de ambos modelos se eligieron con los torneos "
        "2009-2012, anteriores al periodo evaluado, para no afinar sobre los mismos partidos que se califican.</p>",
        unsafe_allow_html=True,
    )
    fm1, fm2, fm3, fm4 = st.columns(4, gap="medium")
    fm1.markdown(f"""
        <div class="info-card">
            <h4>Pi-ratings + CatBoost</h4>
            <p>Calificaciones pi de local y visitante (Constantinou y Fenton, 2013), actualizadas partido a
            partido, más altitud, viaje, descanso y forma reciente. Dos CatBoost Poisson estiman los goles de
            cada equipo y una corrección de marcadores bajos arma la matriz. Se reentrena antes de cada torneo.</p>
        </div>
    """, unsafe_allow_html=True)
    fm2.markdown(f"""
        <div class="info-card" style="border-left-color:{MODELOS['Dixon-Coles']['color']}">
            <h4>Dixon-Coles (1997)</h4>
            <p>Ataque y defensa por equipo estimados por máxima verosimilitud, con decaimiento temporal
            (ξ = {M.DC_XI}, vida media de {np.log(2) / M.DC_XI:.0f} días) y una ventaja de local propia para cada
            equipo, que absorbe la altitud. Sin variables de contexto. Se reajusta antes de cada jornada.</p>
        </div>
    """, unsafe_allow_html=True)
    fm3.markdown(f"""
        <div class="info-card" style="border-left-color:{MODELOS['Mercado']['color']}">
            <h4>Mercado · referencia</h4>
            <p>Momios de cierre promedio de las casas de apuestas, convertidos a probabilidad y sin el margen
            de la casa. Incorporan alineaciones, lesiones y el dinero de miles de apostadores: es la vara más
            alta contra la que se puede medir un pronóstico.</p>
        </div>
    """, unsafe_allow_html=True)
    fm4.markdown(f"""
        <div class="info-card" style="border-left-color:{MODELOS['Tasa base']['color']}">
            <h4>Tasa base · referencia</h4>
            <p>La frecuencia histórica de victorias locales, empates y victorias visitantes hasta antes de cada
            partido, igual para todos los juegos. Es el piso: un modelo que no la supera no aporta información.</p>
        </div>
    """, unsafe_allow_html=True)

# --- CONTENIDO PESTAÑA: ACERCA DEL AUTOR ---
with tab_autor:
    st.markdown("<h2>Acerca del Autor</h2>", unsafe_allow_html=True)

    perfil_col, texto_col = st.columns([1, 2.4], gap="large")
    with perfil_col:
        if FOTO_AUTOR.exists():
            st.image(str(FOTO_AUTOR), width="stretch")
        else:
            st.markdown("<div class='info-card baja' style='text-align:center;'><p>Fotografía no encontrada<br>"
                        "<code>Diseño/Tu guiso favorito.jpeg</code></p></div>", unsafe_allow_html=True)
    with texto_col:
        st.markdown("""
            <div class="autor-nombre">Cristian A. Materanda</div>
            <div class="autor-rol">Matemático · Lógico Estadístico · Fan de La Máquina del Cruz Azul</div>
            <p class="autor-bio">
                Mi labor profesional es presentar información estratégica obtenida a partir del
                análisis de datos, la modelación estadística y el machine learning, con el objetivo
                de tomar decisiones concluyentemente exitosas en objetivos de negocio.
            </p>
            <div class="contacto-grid">
                <a class="contacto-chip" href="https://www.linkedin.com/in/mlmate" target="_blank">LinkedIn</a>
                <a class="contacto-chip" href="https://www.linkedin.com/in/crismate" target="_blank">LinkedIn ML</a>
                <a class="contacto-chip" href="https://drive.google.com/file/d/1ZUjyahRFct0BQFL-7nzfC3NKsLrb7aU9/view?usp=drive_link" target="_blank">Curriculum Vitae</a>
                <a class="contacto-chip" href="mailto:cm180140@gmail.com">cm180140@gmail.com</a>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr class='sep'>", unsafe_allow_html=True)

    # ---------- Ficha técnica del proyecto ----------
    st.markdown("<p class='section-title'>Sobre este proyecto</p>", unsafe_allow_html=True)
    st.markdown("<p class='section-caption'>BETiTLÁN es una plataforma de pronóstico de marcadores de la Liga MX "
                "que combina calificaciones pi, aprendizaje automático y el modelo clásico de Dixon-Coles.</p>",
                unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3, gap="medium")
    a1.markdown("""
        <div class="info-card">
            <h4>Objetivo</h4>
            <p>Dar a quien apuesta en la Liga MX un pronóstico honesto de cada jornada, con sus probabilidades
            y momios justos, junto con el análisis y la información histórica necesarios para decidir con
            criterio y no por corazonada.</p>
        </div>
    """, unsafe_allow_html=True)
    a2.markdown("""
        <div class="info-card">
            <h4>Metodología</h4>
            <ul>
                <li>Pi-ratings de local y visitante, actualizados partido a partido</li>
                <li>Dos CatBoost Poisson: goles del local y del visitante</li>
                <li>Dixon-Coles con decaimiento temporal y ventaja de local por equipo</li>
                <li>Matriz de marcadores con corrección de resultados bajos</li>
                <li>Validación walk-forward desde 2013, sin fuga de datos</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    a3.markdown("""
        <div class="info-card">
            <h4>Stack Tecnológico</h4>
            <ul>
                <li>CatBoost · SciPy</li>
                <li>pandas · NumPy</li>
                <li>Plotly · Streamlit</li>
                <li>Datos: Transfermarkt y football-data.co.uk</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2, gap="medium")
    b1.markdown("""
        <div class="info-card">
            <h4>Referencias</h4>
            <ul>
                <li>Dixon y Coles (1997). <i>Modelling Association Football Scores and Inefficiencies in the
                Football Betting Market</i>.</li>
                <li>Constantinou y Fenton (2013). <i>Determining the level of ability of football teams by
                dynamic ratings based on the relative discrepancies in scores between adversaries</i>.</li>
                <li>Prokhorenkova et al. (2018). <i>CatBoost: unbiased boosting with categorical features</i>.</li>
                <li>Constantinou y Fenton (2012). <i>Solving the problem of inadequate scoring rules for
                assessing probabilistic football forecast models</i>.</li>
            </ul>
        </div>
    """, unsafe_allow_html=True)
    b2.markdown("""
        <div class="info-card">
            <h4>Aviso</h4>
            <p>Este proyecto tiene fines académicos y demostrativos. Los pronósticos aquí presentados no
            constituyen asesoría ni recomendación de apuesta. Los datos provienen de Transfermarkt y
            football-data.co.uk, y el desempeño histórico no garantiza resultados futuros. Apostar implica
            riesgo de perder dinero: hazlo solo con lo que puedas permitirte perder.</p>
        </div>
    """, unsafe_allow_html=True)

# ==========================================
# 7. Footer
# ==========================================
buho_html = (f"<img class='buho-pie' alt='Martingalo' "
             f"src='data:image/png;base64,{buho_esquina(str(BUHO), BUHO.stat().st_mtime)}'>"
             if BUHO.exists() else "<span></span>")
st.markdown(f"<div class='pie'>{buho_html}<div class='footer-signature'>Martingale Lab</div></div>",
            unsafe_allow_html=True)
