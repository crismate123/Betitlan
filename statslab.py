"""
BETiTLÁN - cálculos de la pestaña "Stats lab".

Estadística a fondo sobre los partidos de Liga MX: geografía de la localía (sedes, viajes,
altitud), distribuciones, correlaciones y pruebas de hipótesis. Parte del frame que entrega
historico.cargar() y le agrega coordenadas, pi-ratings y forma reciente.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import historico as H
import modelos as M

# Sedes de una misma zona metropolitana se tratan como una sola plaza
PLAZA = {"Zapopan": "Guadalajara", "Guadalupe, NL": "Monterrey", "San Nicolás, NL": "Monterrey"}

ZONAS_ALTITUD = [-1, 700, 1700, 2100, 5000]
ETIQUETAS_ZONA = ["Baja (menos de 700 m)", "Media (700 a 1,700 m)", "Alta (1,700 a 2,100 m)", "Muy alta (más de 2,100 m)"]

# Variables conocidas ANTES del partido y variables de resultado, con el nombre que ve el usuario
PREVIAS = {
    "Fuerza relativa (pi-ratings)": "pi_dif_esperada",
    "Probabilidad del mercado para el local": "prob_mercado_local",
    "Forma del local (puntos, últimos 5)": "forma_pts5_local",
    "Forma del visitante (puntos, últimos 5)": "forma_pts5_visitante",
    "Diferencia de altitud": "dif_altitud",
    "Altitud del estadio": "altitud_local",
    "Distancia de viaje": "distancia_km",
    "Descanso del local": "descanso_local",
    "Descanso del visitante": "descanso_visitante",
    "Clásico": "clasico",
    "Visitante con partido internacional previo": "intl_prev7_visitante",
}
RESULTADOS = {
    "Diferencia de goles": "dif_goles",
    "Goles totales": "goles",
    "Goles del local": "goles_local",
    "Goles del visitante": "goles_visitante",
    "Gana el local": "gana_local_n",
}

# Variables del explorador de histogramas: columna, ancho de barra (None = valores enteros) y unidad
HISTOGRAMAS = {
    "Diferencia de goles (local − visitante)": ("dif_goles", None, "goles"),
    "Goles totales": ("goles", None, "goles"),
    "Goles del local": ("goles_local", None, "goles"),
    "Goles del visitante": ("goles_visitante", None, "goles"),
    "Probabilidad del mercado para el local": ("prob_mercado_local", 0.05, "probabilidad"),
    "Momio del local": ("momio_prom_1", 0.25, "momio decimal"),
    "Fuerza relativa (pi-ratings)": ("pi_dif_esperada", 0.25, "goles esperados de diferencia"),
    "Distancia de viaje": ("distancia_km", 200, "km"),
    "Diferencia de altitud": ("dif_altitud", 250, "m"),
    "Descanso del visitante": ("descanso_visitante", None, "días"),
    "Hora de inicio": ("hora", None, "hora local"),
}


# ============================================================================ datos

def preparar(hist: pd.DataFrame) -> pd.DataFrame:
    """Agrega al histórico coordenadas, plazas, pi-ratings, forma reciente y resultado previo."""
    df = hist.copy()
    if "lat_local" in df.columns:
        # partidos.csv ya trae la sede vigente en la fecha de cada partido (con mudanzas)
        for lado in ("local", "visitante"):
            df[f"plaza_{lado}"] = df[f"ciudad_{lado}"].replace(PLAZA)
    else:
        eq = pd.read_csv(H.DATA / "equipos.csv").set_index("tm_id")
        for lado in ("local", "visitante"):
            info = eq.reindex(df[f"{lado}_id"])
            df[f"lat_{lado}"], df[f"lon_{lado}"] = info.lat.to_numpy(), info.lon.to_numpy()
            df[f"plaza_{lado}"] = info.ciudad.replace(PLAZA).to_numpy()

    # Pi-ratings y forma: los mismos que usa el modelo, calculados solo con partidos anteriores
    var = M.construir_variables(M.cargar_partidos())
    cols = ["match_id", "pi_dif_esperada", "forma_pts5_local", "forma_pts5_visitante",
            "descanso_local", "descanso_visitante"]
    df = df.merge(var[cols], on="match_id", how="left")

    inv = 1 / df[["momio_prom_1", "momio_prom_x", "momio_prom_2"]]
    df["prob_mercado_local"] = inv.momio_prom_1 / inv.sum(axis=1)
    df["dif_goles"] = df.goles_local - df.goles_visitante
    df["gana_local_n"] = df.gana_local.astype(float)
    df["hora"] = pd.to_numeric(df.hora_mx.str[:2], errors="coerce")
    df["resultado_txt"] = df.resultado.map({"1": "Gana el local", "X": "Empate", "2": "Gana el visitante"})
    df["fase_txt"] = np.where(df.fase == "Regular", "Fase regular", "Liguilla")
    df["pts_local"] = np.select([df.gana_local, df.empate], [3, 1], 0)
    df["pts_visitante"] = np.select([df.gana_visitante, df.empate], [3, 1], 0)

    # Resultado del partido anterior de cada equipo (3, 1 o 0 puntos)
    largo = pd.concat([
        df[["match_id", "fecha"]].assign(equipo=df.local_id, pts=df.pts_local, lado="local"),
        df[["match_id", "fecha"]].assign(equipo=df.visitante_id, pts=df.pts_visitante, lado="visitante"),
    ]).sort_values(["equipo", "fecha", "match_id"])
    largo["previo"] = largo.groupby("equipo").pts.shift()
    for lado in ("local", "visitante"):
        df = df.merge(largo.loc[largo.lado == lado, ["match_id", "previo"]]
                      .rename(columns={"previo": f"previo_{lado}"}), on="match_id", how="left")
    return df


def _ic_proporcion(p, n, z=1.96):
    """Mitad del intervalo de confianza al 95% de una proporción."""
    return z * np.sqrt(np.clip(p * (1 - p), 0, None) / np.maximum(n, 1))


# ============================================================================ geografía

def plazas(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por plaza (ciudad sede) con su rendimiento como local."""
    g = df.groupby("plaza_local")
    t = g.agg(lat=("lat_local", "mean"), lon=("lon_local", "mean"), altitud=("altitud_local", "mean"),
              partidos=("match_id", "size"), gana=("gana_local", "mean"), empata=("empate", "mean"),
              pts=("pts_local", "mean"), gf=("goles_local", "mean"), gc=("goles_visitante", "mean"))
    por_equipo = (df.groupby(["plaza_local", "eq_local"])
                  .agg(pj=("match_id", "size"), gana=("gana_local", "mean")).reset_index())
    t["equipos"] = por_equipo.sort_values("pj", ascending=False).groupby("plaza_local").apply(
        lambda x: "<br>".join(f"{r.eq_local}: gana {r.gana:.0%} de {r.pj}" for r in x.itertuples()))
    return t.sort_values("gana", ascending=False)


def ventaja_equipos(df: pd.DataFrame, minimo=20) -> pd.DataFrame:
    """Rendimiento de cada equipo en casa y fuera, con la altitud y plaza de su estadio."""
    casa = df.groupby("eq_local").agg(pj_local=("match_id", "size"), pts_local=("pts_local", "mean"),
                                      gana_local=("gana_local", "mean"), altitud=("altitud_local", "mean"),
                                      plaza=("plaza_local", "first"))
    fuera = df.groupby("eq_visitante").agg(pj_visita=("match_id", "size"), pts_visita=("pts_visitante", "mean"),
                                           gana_visita=("gana_visitante", "mean"))
    t = casa.join(fuera, how="inner")
    t = t[(t.pj_local >= minimo) & (t.pj_visita >= minimo)]
    t["ventaja"] = t.pts_local - t.pts_visita
    return t.sort_values("ventaja", ascending=False)


def viajes_equipo(df: pd.DataFrame, equipo: str, modo: str):
    """Rendimiento de un equipo por plaza. modo='visita': a dónde viaja; modo='recibe': de dónde lo visitan."""
    if modo == "visita":
        d = df[df.eq_visitante == equipo]
        grupo, lat, lon, pts, gf, gc = "plaza_local", "lat_local", "lon_local", "pts_visitante", "goles_visitante", "goles_local"
        base = d[["lat_visitante", "lon_visitante", "plaza_visitante"]]
    else:
        d = df[df.eq_local == equipo]
        grupo, lat, lon, pts, gf, gc = "plaza_visitante", "lat_visitante", "lon_visitante", "pts_local", "goles_local", "goles_visitante"
        base = d[["lat_local", "lon_local", "plaza_local"]]
    if d.empty:
        return None, pd.DataFrame()
    origen = {"lat": float(base.iloc[:, 0].mean()), "lon": float(base.iloc[:, 1].mean()), "plaza": base.iloc[0, 2]}
    t = d.groupby(grupo).agg(lat=(lat, "mean"), lon=(lon, "mean"), partidos=("match_id", "size"),
                             pts=(pts, "mean"), gf=(gf, "mean"), gc=(gc, "mean"), km=("distancia_km", "mean"))
    t["gana"] = d.groupby(grupo)[pts].apply(lambda s: (s == 3).mean())
    return origen, t.sort_values("km")


def por_distancia(df: pd.DataFrame, grupos=8) -> pd.DataFrame:
    """Resultado según la distancia de viaje, en grupos con el mismo número de partidos."""
    d = df[df.distancia_km > 0]
    banda = pd.qcut(d.distancia_km, grupos, duplicates="drop")
    t = d.groupby(banda, observed=True).agg(km=("distancia_km", "mean"), partidos=("match_id", "size"),
                                            gana=("gana_local", "mean"), pts_visita=("pts_visitante", "mean"),
                                            dif=("dif_goles", "mean"))
    t["ic"] = _ic_proporcion(t.gana, t.partidos)
    return t.reset_index(drop=True)


def matriz_altitud(df: pd.DataFrame):
    """Victorias del local según la zona de altitud de cada equipo. Devuelve (% gana local, partidos)."""
    zl = pd.cut(df.altitud_local, ZONAS_ALTITUD, labels=ETIQUETAS_ZONA)
    zv = pd.cut(df.altitud_visitante, ZONAS_ALTITUD, labels=ETIQUETAS_ZONA)
    gana = df.groupby([zl, zv], observed=False).gana_local.mean().unstack()
    n = df.groupby([zl, zv], observed=False).size().unstack()
    return gana, n


def _mco(y, X, nombres):
    """Mínimos cuadrados ordinarios con errores estándar clásicos."""
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    gl = len(y) - X.shape[1]
    se = np.sqrt(np.diag(resid @ resid / gl * np.linalg.inv(X.T @ X)))
    t = beta / se
    return pd.DataFrame({"coef": beta, "ee": se, "p": 2 * stats.t.sf(np.abs(t), gl)},
                        index=["Constante"] + nombres), 1 - resid.var() / y.var(), len(y)


def regresion_geografica(df: pd.DataFrame) -> dict:
    """¿Cuántos goles valen la altitud y el viaje? Con y sin controlar por la fuerza de los equipos."""
    d = df.dropna(subset=["dif_goles", "dif_altitud", "distancia_km", "pi_dif_esperada"])
    y = d.dif_goles.to_numpy(float)
    geo = np.column_stack([d.dif_altitud / 1000, d.distancia_km / 1000])
    nombres = ["Altitud a favor del local (por cada 1,000 m)", "Viaje del visitante (por cada 1,000 km)"]
    simple, r2_s, n = _mco(y, geo, nombres)
    control, r2_c, _ = _mco(y, np.column_stack([geo, d.pi_dif_esperada]),
                            nombres + ["Fuerza relativa (pi-ratings)"])
    return {"simple": simple, "control": control, "r2_simple": r2_s, "r2_control": r2_c, "n": n}


# ============================================================================ distribuciones

def ajuste_poisson(serie: pd.Series, tope=6) -> dict:
    """Compara los goles observados con una Poisson de la misma media."""
    x = serie.dropna().to_numpy()
    media, var = x.mean(), x.var(ddof=1)
    k = np.arange(tope + 1)
    obs = np.array([(x == i).sum() for i in k[:-1]] + [(x >= tope).sum()], float)
    esp = np.append(stats.poisson.pmf(k[:-1], media), stats.poisson.sf(tope - 1, media)) * len(x)
    chi2 = ((obs - esp) ** 2 / esp).sum()
    return {"k": k, "obs": obs / len(x), "esp": esp / len(x), "media": media, "varianza": var,
            "dispersion": var / media, "p": float(stats.chi2.sf(chi2, tope - 1)), "n": len(x)}


def histograma(df: pd.DataFrame, columna: str, ancho, separar: str | None):
    """Frecuencias relativas por barra. Devuelve (centros, {grupo: frecuencias}, n)."""
    d = df.dropna(subset=[columna])
    x = d[columna].to_numpy(float)
    if ancho is None:                                  # variable entera: una barra por valor
        lo, hi = np.percentile(x, [0.5, 99.5])
        bordes = np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.5, 1)
    else:
        lo, hi = np.percentile(x, [0.5, 99.5])
        bordes = np.arange(np.floor(lo / ancho) * ancho, np.ceil(hi / ancho) * ancho + ancho, ancho)
    centros = (bordes[:-1] + bordes[1:]) / 2
    if not separar:
        return centros, {"Todos los partidos": np.histogram(x, bordes)[0] / len(x)}, len(x)
    grupos = {}
    for nombre, g in d.groupby(separar, sort=False):
        grupos[nombre] = np.histogram(g[columna].to_numpy(float), bordes)[0] / len(g)
    return centros, grupos, len(x)


# ============================================================================ correlaciones

def matriz_correlacion(df: pd.DataFrame, columnas: dict) -> pd.DataFrame:
    """Correlación de Spearman entre variables (por rangos: no la distorsionan los valores extremos)."""
    d = df[list(columnas.values())].astype(float)
    c = d.corr(method="spearman")
    c.index, c.columns = list(columnas), list(columnas)
    return c


def correlacion_con(df: pd.DataFrame, objetivo: str) -> pd.DataFrame:
    """Qué tanto anticipa cada variable previa al partido una variable de resultado."""
    filas = []
    for nombre, col in PREVIAS.items():
        d = df[[col, objetivo]].dropna().astype(float)
        if len(d) < 30 or d[col].nunique() < 2:
            continue
        rho, p = stats.spearmanr(d[col], d[objetivo])
        ee = 1 / np.sqrt(len(d) - 3)                    # error estándar de Fisher
        filas.append({"variable": nombre, "rho": rho, "p": p, "n": len(d),
                      "lo": np.tanh(np.arctanh(rho) - 1.96 * ee), "hi": np.tanh(np.arctanh(rho) + 1.96 * ee)})
    return pd.DataFrame(filas).sort_values("rho", key=np.abs, ascending=False).reset_index(drop=True)


def relacion(df: pd.DataFrame, x: str, y: str, grupos=10) -> dict:
    """Relación entre dos variables: promedios por grupo de x, recta de ajuste y correlaciones."""
    d = df[[x, y]].dropna().astype(float)
    if d[x].nunique() <= grupos:
        banda = d[x]
    else:
        banda = pd.qcut(d[x], grupos, duplicates="drop")
    t = d.groupby(banda, observed=True).agg(x=(x, "mean"), y=(y, "mean"), n=(y, "size"), de=(y, "std"))
    t["ic"] = 1.96 * t.de / np.sqrt(t.n)
    r, p = stats.pearsonr(d[x], d[y])
    rho, _ = stats.spearmanr(d[x], d[y])
    m, b = np.polyfit(d[x], d[y], 1)
    return {"grupos": t.reset_index(drop=True), "r": r, "rho": rho, "p": p, "n": len(d),
            "pendiente": m, "ordenada": b, "xmin": d[x].min(), "xmax": d[x].max()}


METRICAS_PERSISTENCIA = {
    "Puntos por partido": "pts", "Goles a favor": "gf", "Goles en contra": "gc",
    "Partidos con más de 2.5 goles": "mas_25", "Partidos en que ambos anotan": "ambos", "Empates": "empates",
}


def persistencia(df: pd.DataFrame, minimo=12):
    """¿Lo que hizo un equipo en un torneo se repite en el siguiente? Solo fase regular.
    Devuelve (pares torneo/torneo siguiente, correlación por métrica)."""
    d = df[df.fase == "Regular"]
    largo = pd.concat([
        d.assign(equipo=d.eq_local, pts=d.pts_local, gf=d.goles_local, gc=d.goles_visitante),
        d.assign(equipo=d.eq_visitante, pts=d.pts_visitante, gf=d.goles_visitante, gc=d.goles_local),
    ])
    largo["orden"] = largo.anio_torneo * 2 + (largo.torneo == "Apertura")   # Clausura va antes que Apertura
    t = largo.groupby(["equipo", "orden"]).agg(
        pj=("match_id", "size"), pts=("pts", "mean"), gf=("gf", "mean"), gc=("gc", "mean"),
        mas_25=("mas_25", "mean"), ambos=("ambos_anotan", "mean"), empates=("empate", "mean"),
        torneo=("torneo", "first"), anio=("anio_torneo", "first")).reset_index()
    t = t[t.pj >= minimo]
    sig = t.assign(orden=t.orden - 1)                    # el torneo siguiente, alineado con el actual
    pares = t.merge(sig, on=["equipo", "orden"], suffixes=("", "_sig"))
    filas = []
    for nombre, col in METRICAS_PERSISTENCIA.items():
        if len(pares) >= 10:
            r, p = stats.pearsonr(pares[col], pares[f"{col}_sig"])
            filas.append({"metrica": nombre, "r": r, "p": p, "n": len(pares)})
    return pares, pd.DataFrame(filas)


# ============================================================================ pruebas de hipótesis

def _dos_proporciones(a: pd.Series, b: pd.Series) -> dict | None:
    """Prueba z de dos proporciones: diferencia A − B, intervalo al 95% y valor p."""
    na, nb = len(a), len(b)
    if na < 30 or nb < 30:
        return None
    pa, pb = a.mean(), b.mean()
    conj = (a.sum() + b.sum()) / (na + nb)
    ee0 = np.sqrt(conj * (1 - conj) * (1 / na + 1 / nb))
    ee = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    z = (pa - pb) / ee0 if ee0 > 0 else 0.0
    return {"pa": pa, "pb": pb, "na": na, "nb": nb, "dif": pa - pb,
            "lo": pa - pb - 1.96 * ee, "hi": pa - pb + 1.96 * ee, "p": float(2 * stats.norm.sf(abs(z)))}


def pruebas(df: pd.DataFrame) -> pd.DataFrame:
    """Creencias comunes sobre la Liga MX puestas a prueba: cada una compara dos grupos de partidos."""
    mitad = df.fecha.min() + (df.fecha.max() - df.fecha.min()) / 2
    casos = [
        ("La altitud favorece al local", "gana el local", "gana_local",
         "Local 1,500 m o más arriba", df.dif_altitud >= 1500, "Resto", df.dif_altitud < 1500, ""),
        ("Los viajes largos pesan al visitante", "gana el local", "gana_local",
         "Viaje de más de 1,500 km", df.distancia_km > 1500, "Viaje de menos de 500 km",
         (df.distancia_km < 500) & (df.distancia_km > 0), ""),
        ("El visitante con poco descanso rinde menos", "gana el local", "gana_local",
         "Visitante con 3 días o menos", df.dias_descanso_visitante <= 3, "Visitante con 6 días o más",
         df.dias_descanso_visitante >= 6, ""),
        ("Jugar torneo internacional entre semana desgasta", "gana el local", "gana_local",
         "Visitante jugó internacional en la semana", df.intl_prev7_visitante > 0, "No jugó",
         df.intl_prev7_visitante == 0,
         "Los equipos que juegan torneos internacionales son los más fuertes: el desgaste se mezcla con la calidad."),
        ("Los clásicos se empatan más", "empate", "empate",
         "Clásicos", df.clasico == 1, "Resto", df.clasico == 0, ""),
        ("En liguilla hay menos goles", "más de 2.5 goles", "mas_25",
         "Liguilla", df.fase != "Regular", "Fase regular", df.fase == "Regular", ""),
        ("El Apertura tiene más goles que el Clausura", "más de 2.5 goles", "mas_25",
         "Apertura", df.torneo == "Apertura", "Clausura", df.torneo == "Clausura", ""),
        ("Los partidos de noche tienen más goles", "más de 2.5 goles", "mas_25",
         "Inicio a las 19 h o después", df.hora >= 19, "Inicio antes de las 19 h", df.hora < 19, ""),
        ("El local que viene de ganar vuelve a ganar", "gana el local", "gana_local",
         "Local ganó su partido anterior", df.previo_local == 3, "Local perdió su partido anterior",
         df.previo_local == 0,
         "Los equipos buenos ganan más seguido, antes y después: la diferencia refleja calidad, no una racha."),
        ("La ventaja de local se está perdiendo", "gana el local", "gana_local",
         "Segunda mitad del periodo", df.fecha >= mitad, "Primera mitad del periodo", df.fecha < mitad, ""),
    ]
    filas = []
    for hipotesis, medida, col, na, ma, nb, mb, nota in casos:
        r = _dos_proporciones(df.loc[ma.fillna(False), col].astype(float), df.loc[mb.fillna(False), col].astype(float))
        if r:
            filas.append({"hipotesis": hipotesis, "medida": medida, "grupo_a": na, "grupo_b": nb, "nota": nota, **r})
    t = pd.DataFrame(filas)
    if len(t):
        t["veredicto"] = np.select([t.p < 0.01, t.p < 0.05], ["Señal clara", "Indicio"], "Sin evidencia")
    return t
