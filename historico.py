"""
BETiTLÁN - cálculos de la pestaña "Histórico Liga MX".

Todo sale de data/partidos.csv. Cada función responde una pregunta de quien va a apostar:
cómo se comporta la liga, cómo le va a cada equipo, qué ha pasado entre dos equipos y
dónde ha estado el valor frente a las casas de apuestas.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

# Nombre con el que la afición conoce a cada club (la clave viene de data/equipos.csv)
NOMBRES = {
    "america": "América", "chivas": "Chivas", "cruz_azul": "Cruz Azul", "pumas": "Pumas",
    "tigres": "Tigres", "monterrey": "Monterrey", "toluca": "Toluca", "pachuca": "Pachuca",
    "leon": "León", "santos": "Santos", "atlas": "Atlas", "puebla": "Puebla", "necaxa": "Necaxa",
    "queretaro": "Querétaro", "tijuana": "Tijuana", "juarez": "Juárez", "san_luis": "San Luis",
    "mazatlan": "Mazatlán", "atlante": "Atlante", "morelia": "Morelia", "veracruz": "Veracruz",
    "chiapas": "Chiapas", "tecos": "Tecos", "leones_negros": "Leones Negros",
    "lobos_buap": "Lobos BUAP", "dorados": "Dorados",
}

# Franquicias distintas que comparten ciudad y clave: se separan por su id de Transfermarkt
# para no mezclar el historial de un club desaparecido con el del actual.
NOMBRES_POR_ID = {12292: "Indios de Juárez", 11693: "San Luis (2005-13)"}

BANDAS_ALTITUD = [-3000, -1500, -750, -250, 250, 750, 1500, 3000]
ETIQUETAS_ALTITUD = ["−1,500 o menos", "−1,500 a −750", "−750 a −250", "−250 a 250",
                     "250 a 750", "750 a 1,500", "1,500 o más"]
BANDAS_MOMIO = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 1000.0]
ETIQUETAS_MOMIO = ["1.01–1.49", "1.50–1.99", "2.00–2.49", "2.50–2.99", "3.00–3.99", "4.00–5.99", "6.00 o más"]


# ============================================================================ datos

def nombres_cortos() -> dict:
    """Nombre corto de cada club por su id de Transfermarkt."""
    eq = pd.read_csv(DATA / "equipos.csv")
    return {**dict(zip(eq.tm_id, eq.clave.map(NOMBRES).fillna(eq.equipo))), **NOMBRES_POR_ID}


def cargar() -> pd.DataFrame:
    """Partidos jugados con marcador, nombres cortos y las columnas de cada mercado de apuestas."""
    df = pd.read_csv(DATA / "partidos.csv", parse_dates=["fecha"])
    df = df.dropna(subset=["goles_local", "goles_visitante"]).sort_values(["fecha", "match_id"])
    corto = nombres_cortos()
    df["eq_local"] = df.local_id.map(corto).fillna(df.local)
    df["eq_visitante"] = df.visitante_id.map(corto).fillna(df.visitante)

    df["goles"] = df.goles_local + df.goles_visitante
    df["gana_local"] = df.resultado.eq("1")
    df["empate"] = df.resultado.eq("X")
    df["gana_visitante"] = df.resultado.eq("2")
    df["mas_25"] = df.goles > 2.5
    df["ambos_anotan"] = (df.goles_local > 0) & (df.goles_visitante > 0)
    return df.reset_index(drop=True)


def filtrar(df: pd.DataFrame, anios: int | None, fase: str) -> pd.DataFrame:
    """Recorta por antigüedad (años hacia atrás desde el último partido) y por fase."""
    if anios:
        df = df[df.fecha >= df.fecha.max() - pd.DateOffset(years=anios)]
    if fase == "Fase regular":
        df = df[df.fase == "Regular"]
    elif fase == "Liguilla":
        df = df[df.fase != "Regular"]            # incluye el play-in
    return df


def equipos_actuales(df: pd.DataFrame) -> list[str]:
    """Equipos que jugaron el torneo más reciente."""
    ultimo = df.loc[df.fecha.idxmax(), ["anio_torneo", "torneo"]]
    act = df[(df.anio_torneo == ultimo.anio_torneo) & (df.torneo == ultimo.torneo)]
    return sorted(set(act.eq_local) | set(act.eq_visitante))


def momio_justo(prob: float) -> float:
    """Momio decimal equivalente a una probabilidad, sin margen."""
    return 1 / prob if prob > 0 else np.nan


# ============================================================================ panorama

def resumen_liga(df: pd.DataFrame) -> dict:
    return {"partidos": len(df),
            "local": df.gana_local.mean(), "empate": df.empate.mean(), "visitante": df.gana_visitante.mean(),
            "goles": df.goles.mean(), "goles_local": df.goles_local.mean(),
            "goles_visitante": df.goles_visitante.mean(),
            "mas_25": df.mas_25.mean(), "ambos_anotan": df.ambos_anotan.mean()}


def tendencia_anual(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("anio_torneo").agg(
        partidos=("match_id", "size"), local=("gana_local", "mean"), empate=("empate", "mean"),
        visitante=("gana_visitante", "mean"), goles=("goles", "mean"),
        mas_25=("mas_25", "mean"), ambos_anotan=("ambos_anotan", "mean"))


def lineas_goles(df: pd.DataFrame) -> pd.DataFrame:
    """Frecuencia de más/menos de cada línea de goles y su momio justo."""
    filas = []
    for linea in (0.5, 1.5, 2.5, 3.5, 4.5):
        mas = (df.goles > linea).mean()
        filas.append({"linea": linea, "mas": mas, "momio_mas": momio_justo(mas),
                      "menos": 1 - mas, "momio_menos": momio_justo(1 - mas)})
    return pd.DataFrame(filas)


def distribucion_goles(df: pd.DataFrame, tope=7) -> pd.Series:
    """Proporción de partidos por total de goles; el último grupo junta `tope` o más."""
    g = df.goles.clip(upper=tope).astype(int)
    return g.value_counts(normalize=True).reindex(range(tope + 1), fill_value=0.0)


def matriz_marcadores(df: pd.DataFrame, tope=5) -> np.ndarray:
    """Frecuencia de cada marcador: renglones = goles del local, columnas = goles del visitante."""
    m = np.zeros((tope + 1, tope + 1))
    gl = df.goles_local.clip(upper=tope).astype(int).to_numpy()
    gv = df.goles_visitante.clip(upper=tope).astype(int).to_numpy()
    np.add.at(m, (gl, gv), 1)
    return m / max(len(df), 1)


def por_altitud(df: pd.DataFrame) -> pd.DataFrame:
    banda = pd.cut(df.dif_altitud, BANDAS_ALTITUD, labels=ETIQUETAS_ALTITUD)
    return df.groupby(banda, observed=False).agg(
        partidos=("match_id", "size"), local=("gana_local", "mean"), empate=("empate", "mean"),
        visitante=("gana_visitante", "mean"), goles_local=("goles_local", "mean"),
        goles_visitante=("goles_visitante", "mean"))


def por_condicion(df: pd.DataFrame) -> pd.DataFrame:
    """Clásicos y liguilla frente al resto: las dos situaciones que más cambian las tasas base."""
    grupos = {"Clásicos": df[df.clasico == 1], "Resto de partidos": df[df.clasico == 0],
              "Liguilla": df[df.fase != "Regular"], "Fase regular": df[df.fase == "Regular"]}
    return pd.DataFrame({k: {"partidos": len(g), "local": g.gana_local.mean(), "empate": g.empate.mean(),
                             "visitante": g.gana_visitante.mean(), "goles": g.goles.mean(),
                             "mas_25": g.mas_25.mean(), "ambos_anotan": g.ambos_anotan.mean()}
                         for k, g in grupos.items() if len(g)}).T


# ============================================================================ equipos

def _vista_equipo(df: pd.DataFrame, sede: str) -> pd.DataFrame:
    """Un renglón por equipo y partido, desde el punto de vista de ese equipo."""
    comunes = ["match_id", "fecha", "goles", "mas_25", "ambos_anotan"]
    casa = df[comunes].assign(equipo=df.eq_local, rival=df.eq_visitante, sede="Local",
                              gf=df.goles_local, gc=df.goles_visitante,
                              momio=df.momio_prom_1, momio_max=df.momio_max_1,
                              inv=1 / df.momio_prom_1)
    fuera = df[comunes].assign(equipo=df.eq_visitante, rival=df.eq_local, sede="Visitante",
                               gf=df.goles_visitante, gc=df.goles_local,
                               momio=df.momio_prom_2, momio_max=df.momio_max_2,
                               inv=1 / df.momio_prom_2)
    suma_inv = (1 / df[["momio_prom_1", "momio_prom_x", "momio_prom_2"]]).sum(axis=1)
    casa["prob_mercado"], fuera["prob_mercado"] = casa.inv / suma_inv, fuera.inv / suma_inv
    v = pd.concat([casa, fuera], ignore_index=True)
    v["gana"], v["empata"], v["pierde"] = v.gf > v.gc, v.gf == v.gc, v.gf < v.gc
    v["puntos"] = 3 * v.gana + v.empata
    return v if sede == "Total" else v[v.sede == sede]


def tabla_equipos(df: pd.DataFrame, sede: str = "Total") -> pd.DataFrame:
    v = _vista_equipo(df, sede)
    t = v.groupby("equipo").agg(
        PJ=("match_id", "size"), gana=("gana", "mean"), empata=("empata", "mean"), pierde=("pierde", "mean"),
        gf=("gf", "mean"), gc=("gc", "mean"), pts=("puntos", "mean"),
        mas_25=("mas_25", "mean"), ambos_anotan=("ambos_anotan", "mean"),
        cero=("gc", lambda s: (s == 0).mean()), sin_gol=("gf", lambda s: (s == 0).mean()))
    return t.sort_values("pts", ascending=False)


def local_vs_visitante(df: pd.DataFrame) -> pd.DataFrame:
    """Puntos por partido de cada equipo en casa y fuera."""
    v = _vista_equipo(df, "Total")
    t = v.groupby(["equipo", "sede"]).puntos.mean().unstack()
    t["PJ"] = v.groupby("equipo").size()
    return t.rename(columns={"Local": "local", "Visitante": "visitante"})


# ============================================================================ cara a cara

def cara_a_cara(df: pd.DataFrame, a: str, b: str) -> dict:
    """Historial directo entre dos equipos, con el desglose según quién fue local."""
    h = df[((df.eq_local == a) & (df.eq_visitante == b)) | ((df.eq_local == b) & (df.eq_visitante == a))]
    h = h.sort_values("fecha", ascending=False)
    a_local = h.eq_local == a
    goles_a = np.where(a_local, h.goles_local, h.goles_visitante)
    goles_b = np.where(a_local, h.goles_visitante, h.goles_local)

    def registro(mask):
        ga, gb = goles_a[mask], goles_b[mask]
        n = int(mask.sum())
        return {"PJ": n, "gana_a": int((ga > gb).sum()), "empates": int((ga == gb).sum()),
                "gana_b": int((ga < gb).sum()), "goles_a": float(ga.mean()) if n else np.nan,
                "goles_b": float(gb.mean()) if n else np.nan}

    todos = np.ones(len(h), bool)
    return {"partidos": h, "total": registro(todos),
            "a_local": registro(a_local.to_numpy()), "b_local": registro(~a_local.to_numpy()),
            "goles": float(h.goles.mean()) if len(h) else np.nan,
            "mas_25": float(h.mas_25.mean()) if len(h) else np.nan,
            "ambos_anotan": float(h.ambos_anotan.mean()) if len(h) else np.nan}


# ============================================================================ contra el mercado

def con_momios(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["momio_prom_1", "momio_prom_x", "momio_prom_2"])


def _apuestas(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por apuesta posible (tres por partido) con su momio, si ganó y su probabilidad implícita."""
    df = con_momios(df)
    suma_inv = (1 / df[["momio_prom_1", "momio_prom_x", "momio_prom_2"]]).sum(axis=1)
    partes = []
    for sufijo, col, nombre in (("1", "gana_local", "Local"), ("x", "empate", "Empate"), ("2", "gana_visitante", "Visitante")):
        partes.append(pd.DataFrame({
            "apuesta": nombre, "momio": df[f"momio_prom_{sufijo}"], "momio_max": df[f"momio_max_{sufijo}"],
            "gano": df[col], "prob_mercado": (1 / df[f"momio_prom_{sufijo}"]) / suma_inv}))
    ap = pd.concat(partes, ignore_index=True)
    ap["ganancia"] = np.where(ap.gano, ap.momio - 1, -1.0)
    ap["ganancia_max"] = np.where(ap.gano, ap.momio_max - 1, -1.0)
    return ap


def mercado_resumen(df: pd.DataFrame) -> dict:
    """Margen de la casa y resultado de apostar siempre lo mismo, por cada $100 apostados."""
    m = con_momios(df)
    ap = _apuestas(df)
    por = ap.groupby("apuesta").agg(roi=("ganancia", "mean"), roi_max=("ganancia_max", "mean"),
                                    acierto=("gano", "mean"), momio=("momio", "mean"))
    return {"partidos": len(m),
            "margen": float(((1 / m[["momio_prom_1", "momio_prom_x", "momio_prom_2"]]).sum(axis=1) - 1).mean()) if len(m) else np.nan,
            "por_apuesta": por}


def roi_por_momio(df: pd.DataFrame) -> pd.DataFrame:
    """Sesgo favorito-sorpresa: rendimiento de apostar a ciegas según el rango del momio."""
    ap = _apuestas(df)
    banda = pd.cut(ap.momio, BANDAS_MOMIO, labels=ETIQUETAS_MOMIO, right=False)
    return ap.groupby(banda, observed=False).agg(
        apuestas=("gano", "size"), acierto=("gano", "mean"), prob_mercado=("prob_mercado", "mean"),
        roi=("ganancia", "mean"), roi_max=("ganancia_max", "mean"))


def roi_por_equipo(df: pd.DataFrame, sede: str = "Total") -> pd.DataFrame:
    """Qué habría pasado apostando siempre a que gana cada equipo, con el momio promedio y con el mejor."""
    v = _vista_equipo(con_momios(df), sede)
    v = v.assign(ganancia=np.where(v.gana, v.momio - 1, -1.0),
                 ganancia_max=np.where(v.gana, v.momio_max - 1, -1.0))
    t = v.groupby("equipo").agg(PJ=("match_id", "size"), gana=("gana", "mean"),
                                prob_mercado=("prob_mercado", "mean"), momio=("momio", "mean"),
                                roi=("ganancia", "mean"), roi_max=("ganancia_max", "mean"))
    t["diferencia"] = t.gana - t.prob_mercado
    return t.sort_values("roi", ascending=False)
