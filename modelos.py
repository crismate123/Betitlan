"""
BETiTLÁN - motores de pronóstico y validación fuera de muestra.

Dos modelos sobre los mismos partidos de Liga MX:

  1. Pi-ratings + CatBoost   calificaciones pi (Constantinou y Fenton, 2013) más contexto,
                             con dos CatBoost Poisson (goles del local y del visitante).
  2. Dixon-Coles             máxima verosimilitud ponderada en el tiempo (Dixon y Coles, 1997),
                             con ventaja de local por equipo.

`construir_validacion()` corre la validación walk-forward de ambos y deja un renglón por
partido en data/validacion_modelos.csv, que es lo que lee la app.

Uso:
  python modelos.py            # genera data/validacion_modelos.csv
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"
RUTA_VALIDACION = DATA / "validacion_modelos.csv"

MAX_GOLES = 10          # tamaño de la matriz de marcadores
DESDE_EVAL = 2013       # primer año evaluado (desde aquí hay momios de cierre)

# Hiperparámetros. Se eligieron con los torneos 2009-2012, anteriores al periodo evaluado,
# para que la comparación de 2013 en adelante sea limpia (ver afinar_hiperparametros()).
PI_LAMBDA = 0.035       # velocidad de aprendizaje del pi-rating
PI_GAMMA = 0.5          # contagio entre la calificación de local y la de visitante
DC_XI = 0.0018          # decaimiento temporal por día de Dixon-Coles
DC_HOME_POR_EQUIPO = True
DC_REG = 2.0            # penalización ridge sobre ataque, defensa y ventaja de local

# Árboles pequeños y muy regularizados: con 2,000-7,000 partidos y tanto ruido, un CatBoost
# profundo memoriza. La versión de profundidad 6 y 400 árboles quedó PEOR que la tasa base en
# 2009-2012 (1.105 de log loss contra 1.054 de esta configuración).
# one_hot_max_size=40 trata a los equipos como indicadoras: con 28 equipos da el mismo
# resultado que los estadísticos de categoría y entrena unas 30 veces más rápido.
PARAMS_CATBOOST = dict(iterations=150, learning_rate=0.03, depth=3, l2_leaf_reg=30.0,
                       one_hot_max_size=40, max_ctr_complexity=1, border_count=64,
                       boosting_type="Plain", random_seed=7, verbose=0, thread_count=-1,
                       allow_writing_files=False)

VARIABLES = [
    "pi_local_casa", "pi_local_fuera", "pi_visit_casa", "pi_visit_fuera",
    "exp_local", "exp_visit", "pi_dif_esperada",
    "forma_pts5_local", "forma_gf5_local", "forma_gc5_local",
    "sede_pts5_local", "sede_gf5_local", "sede_gc5_local",
    "forma_pts5_visitante", "forma_gf5_visitante", "forma_gc5_visitante",
    "sede_pts5_visitante", "sede_gf5_visitante", "sede_gc5_visitante",
    "partidos_previos_local", "partidos_previos_visitante",
    "descanso_local", "descanso_visitante",
    "intl_prev7_local", "intl_prev7_visitante", "intl_prox4_local", "intl_prox4_visitante",
    "altitud_local", "altitud_visitante", "dif_altitud", "distancia_km", "clasico",
    "jornada", "mes", "torneo", "fase", "local", "visitante",
]
CATEGORICAS = ["torneo", "fase", "local", "visitante"]


# ============================================================================ datos

def cargar_partidos() -> pd.DataFrame:
    """Partidos jugados con marcador, en orden cronológico."""
    df = pd.read_csv(DATA / "partidos.csv", parse_dates=["fecha"])
    df = df.dropna(subset=["goles_local", "goles_visitante"])
    df = df.sort_values(["fecha", "hora_mx", "match_id"], na_position="first").reset_index(drop=True)
    df["y"] = df.resultado.map({"1": 0, "X": 1, "2": 2}).astype(int)
    return df


# ============================================================================ marcadores

def matrices_marcador(lam_l, lam_v, rho=0.0, maxg=MAX_GOLES):
    """Matriz de marcadores (n, maxg+1, maxg+1) con corrección Dixon-Coles y sus prob. 1X2."""
    lam_l, lam_v = np.atleast_1d(lam_l).astype(float), np.atleast_1d(lam_v).astype(float)
    rho = np.broadcast_to(np.asarray(rho, float), lam_l.shape)
    g = np.arange(maxg + 1)
    m = (poisson.pmf(g[None, :], lam_l[:, None])[:, :, None] *
         poisson.pmf(g[None, :], lam_v[:, None])[:, None, :])
    m[:, 0, 0] *= 1 - lam_l * lam_v * rho
    m[:, 0, 1] *= 1 + lam_l * rho
    m[:, 1, 0] *= 1 + lam_v * rho
    m[:, 1, 1] *= 1 - rho
    m = np.clip(m, 1e-12, None)
    m /= m.sum((1, 2), keepdims=True)
    p1 = (m * np.tril(np.ones((maxg + 1, maxg + 1)), -1)).sum((1, 2))   # local anota más
    px = np.einsum("nii->n", m)
    return np.column_stack([p1, px, 1 - p1 - px]), m


def _resumen_marcador(matrices, gl, gv):
    """Marcador más probable y probabilidad que el modelo le dio al marcador que ocurrió."""
    n, k, _ = matrices.shape
    modal = matrices.reshape(n, -1).argmax(1)
    gl_c = np.clip(gl.astype(int), 0, k - 1)
    gv_c = np.clip(gv.astype(int), 0, k - 1)
    return modal // k, modal % k, matrices[np.arange(n), gl_c, gv_c]


def _tau(x, y, lam, mu, rho):
    t = np.ones(len(x))
    s = (x == 0) & (y == 0); t[s] = 1 - lam[s] * mu[s] * rho
    s = (x == 0) & (y == 1); t[s] = 1 + lam[s] * rho
    s = (x == 1) & (y == 0); t[s] = 1 + mu[s] * rho
    s = (x == 1) & (y == 1); t[s] = 1 - rho
    return t


def ajustar_rho(lam, mu, gl, gv):
    """Rho de Dixon-Coles por máxima verosimilitud, dados los goles esperados."""
    mejor, mejor_ll = 0.0, -np.inf
    for rho in np.arange(-0.25, 0.2501, 0.005):
        ll = np.log(np.clip(_tau(gl, gv, lam, mu, rho), 1e-10, None)).sum()
        if ll > mejor_ll:
            mejor, mejor_ll = float(rho), ll
    return mejor


# ============================================================================ pi-ratings

def expectativa(r, b=10.0, c=3.0):
    """Convierte una calificación pi a goles esperados."""
    return np.sign(r) * (b ** (np.abs(r) / c) - 1.0)


def calcular_pi_ratings(df, lam=PI_LAMBDA, gamma=PI_GAMMA, c=3.0) -> pd.DataFrame:
    """Calificaciones PREVIAS a cada partido. `df` debe venir en orden cronológico.
    Los partidos sin marcador reciben calificación pero no actualizan."""
    rat = defaultdict(lambda: [0.0, 0.0])        # equipo -> [rating de local, rating de visitante]
    n = len(df)
    sal = {k: np.zeros(n) for k in ("pi_local_casa", "pi_local_fuera", "pi_visit_casa",
                                    "pi_visit_fuera", "exp_local", "exp_visit", "pi_dif_esperada")}
    for i, (loc, vis, gl, gv) in enumerate(zip(df.local_id.to_numpy(), df.visitante_id.to_numpy(),
                                               df.goles_local.to_numpy(), df.goles_visitante.to_numpy())):
        rl, rv = rat[loc], rat[vis]
        e_loc, e_vis = expectativa(rl[0]), expectativa(rv[1])
        sal["pi_local_casa"][i], sal["pi_local_fuera"][i] = rl[0], rl[1]
        sal["pi_visit_casa"][i], sal["pi_visit_fuera"][i] = rv[0], rv[1]
        sal["exp_local"][i], sal["exp_visit"][i] = e_loc, e_vis
        sal["pi_dif_esperada"][i] = e_loc - e_vis
        if np.isnan(gl) or np.isnan(gv):
            continue
        error = (gl - gv) - (e_loc - e_vis)
        ajuste = c * np.log10(1.0 + abs(error)) * lam * np.sign(error)
        rl[0] += ajuste
        rl[1] += ajuste * gamma
        rv[1] -= ajuste
        rv[0] -= ajuste * gamma
    return pd.DataFrame(sal, index=df.index)


def construir_variables(df: pd.DataFrame, lam=PI_LAMBDA, gamma=PI_GAMMA) -> pd.DataFrame:
    """Agrega pi-ratings y forma reciente. Todo se calcula con información previa al partido."""
    df = df.reset_index(drop=True)
    df = pd.concat([df, calcular_pi_ratings(df, lam, gamma)], axis=1)

    largo = pd.concat([
        df.assign(equipo=df.local_id, sede="local", gf=df.goles_local, gc=df.goles_visitante),
        df.assign(equipo=df.visitante_id, sede="visita", gf=df.goles_visitante, gc=df.goles_local),
    ])[["match_id", "fecha", "equipo", "sede", "gf", "gc"]].sort_values(["equipo", "fecha", "match_id"])
    largo["pts"] = np.select([largo.gf > largo.gc, largo.gf == largo.gc], [3.0, 1.0], 0.0)
    largo.loc[largo.gf.isna(), "pts"] = np.nan

    g = largo.groupby("equipo", sort=False)
    for col in ("pts", "gf", "gc"):
        largo[f"forma_{col}5"] = g[col].transform(lambda s: s.shift().rolling(5, min_periods=1).mean())
    largo["partidos_previos"] = g.cumcount()
    gs = largo.groupby(["equipo", "sede"], sort=False)
    for col in ("pts", "gf", "gc"):
        largo[f"sede_{col}5"] = gs[col].transform(lambda s: s.shift().rolling(5, min_periods=1).mean())

    cols = [c for c in largo.columns if c.startswith(("forma_", "sede_"))] + ["partidos_previos"]
    for sede, sufijo in (("local", "local"), ("visita", "visitante")):
        bloque = largo[largo.sede == sede].set_index("match_id")[cols]
        bloque.columns = [f"{c}_{sufijo}" for c in bloque.columns]
        df = df.merge(bloque, left_on="match_id", right_index=True, how="left")

    df["descanso_local"] = df.dias_descanso_local.clip(upper=30)      # >30 días = ascenso, no descanso
    df["descanso_visitante"] = df.dias_descanso_visitante.clip(upper=30)
    df["mes"] = df.fecha.dt.month
    df["jornada"] = df.jornada.fillna(-1)
    for c in CATEGORICAS:
        df[c] = df[c].astype(str)
    return df


def validar_pi(partidos: pd.DataFrame, desde=DESDE_EVAL, hasta=None, params=None, variables=None,
               progreso=None) -> pd.DataFrame:
    """Walk-forward por torneo: CatBoost se reentrena antes de cada torneo con todo lo anterior.
    Las calificaciones pi sí se actualizan partido a partido."""
    from catboost import CatBoostRegressor, Pool

    params = {**PARAMS_CATBOOST, **(params or {})}
    variables = variables or VARIABLES
    cats = [c for c in CATEGORICAS if c in variables]
    tabla = construir_variables(partidos)
    periodos = tabla[tabla.anio_torneo >= desde]
    if hasta is not None:
        periodos = periodos[periodos.anio_torneo <= hasta]
    periodos = (periodos[["anio_torneo", "torneo"]].drop_duplicates()
                .sort_values(["anio_torneo", "torneo"], ascending=[True, False]))
    salida = []
    for k, (anio, torneo) in enumerate(periodos.itertuples(index=False), 1):
        prueba = tabla[(tabla.anio_torneo == anio) & (tabla.torneo == torneo)]
        entrena = tabla[tabla.fecha < prueba.fecha.min()]
        if len(entrena) < 500:
            continue
        X = entrena[variables]
        m_l = CatBoostRegressor(loss_function="Poisson", **params).fit(
            X, entrena.goles_local, cat_features=cats)
        m_v = CatBoostRegressor(loss_function="Poisson", **params).fit(
            X, entrena.goles_visitante, cat_features=cats)
        pool_tr = Pool(X, cat_features=cats)
        rho = ajustar_rho(np.clip(m_l.predict(pool_tr), .05, 6), np.clip(m_v.predict(pool_tr), .05, 6),
                          entrena.goles_local.to_numpy(), entrena.goles_visitante.to_numpy())

        pool_te = Pool(prueba[variables], cat_features=cats)
        lam_l = np.clip(m_l.predict(pool_te), .05, 6)
        lam_v = np.clip(m_v.predict(pool_te), .05, 6)
        probs, mats = matrices_marcador(lam_l, lam_v, rho)
        ml, mv, p_real = _resumen_marcador(mats, prueba.goles_local.to_numpy(), prueba.goles_visitante.to_numpy())
        salida.append(pd.DataFrame({
            "match_id": prueba.match_id.to_numpy(),
            "pi_p1": probs[:, 0], "pi_px": probs[:, 1], "pi_p2": probs[:, 2],
            "pi_lam_l": lam_l, "pi_lam_v": lam_v, "pi_marc_l": ml, "pi_marc_v": mv,
            "pi_p_marcador": p_real}))
        if progreso:
            progreso(k / len(periodos), f"Pi-ratings + CatBoost: {torneo} {anio}")
    return pd.concat(salida, ignore_index=True)


# ============================================================================ Dixon-Coles

def ajustar_dc(df, n_equipos, xi=DC_XI, fecha_ref=None, home_por_equipo=DC_HOME_POR_EQUIPO,
               reg=DC_REG, p0=None):
    """Máxima verosimilitud ponderada de Dixon-Coles con gradiente analítico.

    lambda_local = exp(ataque_local + defensa_visitante + ventaja), mu_visit = exp(ataque_visit + defensa_local)
    Cada partido pesa exp(-xi * días hasta fecha_ref). `df` necesita las columnas ih, ia (índices de equipo).
    """
    N = n_equipos
    fecha_ref = fecha_ref if fecha_ref is not None else df.fecha.max()
    w = np.exp(-xi * (fecha_ref - df.fecha).dt.days.to_numpy())
    x, y = df.goles_local.to_numpy(float), df.goles_visitante.to_numpy(float)
    ih, ia = df.ih.to_numpy(), df.ia.to_numpy()
    nh = N if home_por_equipo else 1
    s00, s01, s10, s11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)

    def objetivo(p):
        att = p[:N] - p[:N].mean()                 # centrado: quita la indeterminación ataque/defensa
        dfs, gam, rho = p[N:2 * N], p[2 * N:2 * N + nh], p[-1]
        g = gam[ih] if home_por_equipo else gam[0]
        lam = np.exp(att[ih] + dfs[ia] + g)
        mu = np.exp(att[ia] + dfs[ih])

        tau = np.ones(len(x))
        d_lam, d_mu, d_rho = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))   # derivadas de tau
        tau[s00] = 1 - lam[s00] * mu[s00] * rho
        d_lam[s00] = d_mu[s00] = -lam[s00] * mu[s00] * rho
        d_rho[s00] = -lam[s00] * mu[s00]
        tau[s01] = 1 + lam[s01] * rho; d_lam[s01] = lam[s01] * rho; d_rho[s01] = lam[s01]
        tau[s10] = 1 + mu[s10] * rho;  d_mu[s10] = mu[s10] * rho;   d_rho[s10] = mu[s10]
        tau[s11] = 1 - rho;            d_rho[s11] = -1.0
        tau = np.clip(tau, 1e-10, None)

        ll = np.log(tau) + x * np.log(lam) - lam + y * np.log(mu) - mu
        gam_c = gam - gam.mean()
        f = -(w * ll).sum() + reg * (att @ att + dfs @ dfs + gam_c @ gam_c)

        A = w * (x - lam + d_lam / tau)            # d ll / d log(lambda)
        B = w * (y - mu + d_mu / tau)              # d ll / d log(mu)
        G_att = np.bincount(ih, A, N) + np.bincount(ia, B, N) - 2 * reg * att
        G_def = np.bincount(ia, A, N) + np.bincount(ih, B, N) - 2 * reg * dfs
        G_gam = (np.bincount(ih, A, N) if home_por_equipo else np.array([A.sum()])) - 2 * reg * gam_c
        grad = -np.concatenate([G_att - G_att.mean(), G_def, G_gam, [(w * d_rho / tau).sum()]])
        return f, grad

    if p0 is None or len(p0) != 2 * N + nh + 1:
        p0 = np.concatenate([np.zeros(2 * N), np.full(nh, 0.25), [-0.05]])
    limites = [(-3, 3)] * (2 * N) + [(-1.5, 1.5)] * nh + [(-0.3, 0.3)]
    r = minimize(objetivo, p0, jac=True, method="L-BFGS-B", bounds=limites, options={"maxiter": 500})
    return {"att": r.x[:N] - r.x[:N].mean(), "def": r.x[N:2 * N], "gamma": r.x[2 * N:2 * N + nh],
            "rho": float(r.x[-1]), "home_por_equipo": home_por_equipo, "p": r.x,
            "converge": bool(r.success), "nll": float(r.fun)}


def lambdas_dc(modelo, ih, ia):
    g = modelo["gamma"][ih] if modelo["home_por_equipo"] else modelo["gamma"][0]
    return (np.exp(modelo["att"][ih] + modelo["def"][ia] + g),
            np.exp(modelo["att"][ia] + modelo["def"][ih]))


def indexar_equipos(df: pd.DataFrame):
    ids = sorted(set(df.local_id) | set(df.visitante_id))
    idx = {e: i for i, e in enumerate(ids)}
    return df.assign(ih=df.local_id.map(idx), ia=df.visitante_id.map(idx)), len(ids)


def validar_dc(partidos: pd.DataFrame, desde=DESDE_EVAL, hasta=None, xi=DC_XI,
               home_por_equipo=DC_HOME_POR_EQUIPO, reg=DC_REG, progreso=None) -> pd.DataFrame:
    """Walk-forward por jornada: el modelo se reajusta antes de cada bloque de partidos
    (fechas consecutivas) usando solo lo jugado antes de ese bloque."""
    df, N = indexar_equipos(partidos)
    prueba = df[df.anio_torneo >= desde]
    if hasta is not None:
        prueba = prueba[prueba.anio_torneo <= hasta]
    fechas = prueba.fecha.drop_duplicates().sort_values()
    bloque_de = dict(zip(fechas, (fechas.diff().dt.days.fillna(99) > 1).cumsum()))   # hueco > 1 día = jornada nueva
    grupos = prueba.groupby(prueba.fecha.map(bloque_de), sort=True)

    salida, p0 = [], None
    for k, (_, bloque) in enumerate(grupos, 1):
        inicio = bloque.fecha.min()
        entrena = df[df.fecha < inicio]
        m = ajustar_dc(entrena, N, xi=xi, fecha_ref=inicio, home_por_equipo=home_por_equipo, reg=reg, p0=p0)
        p0 = m["p"]                                     # arranque en caliente: el ajuste casi no cambia
        lam_l, lam_v = lambdas_dc(m, bloque.ih.to_numpy(), bloque.ia.to_numpy())
        probs, mats = matrices_marcador(lam_l, lam_v, m["rho"])
        ml, mv, p_real = _resumen_marcador(mats, bloque.goles_local.to_numpy(), bloque.goles_visitante.to_numpy())
        salida.append(pd.DataFrame({
            "match_id": bloque.match_id.to_numpy(),
            "dc_p1": probs[:, 0], "dc_px": probs[:, 1], "dc_p2": probs[:, 2],
            "dc_lam_l": lam_l, "dc_lam_v": lam_v, "dc_marc_l": ml, "dc_marc_v": mv,
            "dc_p_marcador": p_real}))
        if progreso and k % 10 == 0:
            progreso(k / grupos.ngroups, f"Dixon-Coles: jornada del {inicio:%d/%m/%Y}")
    return pd.concat(salida, ignore_index=True)


# ============================================================================ validación conjunta

def construir_validacion(desde=DESDE_EVAL, progreso=None, guardar=True) -> pd.DataFrame:
    """Un renglón por partido evaluado, con el pronóstico de ambos modelos, el mercado y la tasa base."""
    partidos = cargar_partidos()

    # Tasa base: frecuencia histórica de 1/X/2 hasta antes de cada partido
    previos = np.arange(len(partidos))
    base = {f"base_p{s}": (pd.Series((partidos.y == k).astype(float)).cumsum().shift(fill_value=0)
                           / np.maximum(previos, 1)).to_numpy()
            for k, s in enumerate(("1", "x", "2"))}

    val = partidos[["match_id", "fecha", "temporada", "torneo", "anio_torneo", "fase", "jornada",
                    "local", "visitante", "goles_local", "goles_visitante", "y",
                    "momio_prom_1", "momio_prom_x", "momio_prom_2"]].assign(**base)
    val = val[val.anio_torneo >= desde]

    pi = validar_pi(partidos, desde, progreso=(lambda f, t: progreso(0.5 * f, t)) if progreso else None)
    dc = validar_dc(partidos, desde, progreso=(lambda f, t: progreso(0.5 + 0.5 * f, t)) if progreso else None)
    val = val.merge(pi, on="match_id").merge(dc, on="match_id").reset_index(drop=True)

    inv = 1 / val[["momio_prom_1", "momio_prom_x", "momio_prom_2"]]
    val[["mk_p1", "mk_px", "mk_p2"]] = inv.div(inv.sum(axis=1), axis=0).to_numpy()   # sin el margen de la casa
    for s in ("1", "x", "2"):                                                         # mezcla 50/50 de los dos modelos
        val[f"mz_p{s}"] = (val[f"pi_p{s}"] + val[f"dc_p{s}"]) / 2

    if guardar:
        val.to_csv(RUTA_VALIDACION, index=False, encoding="utf-8-sig")
    return val


def cargar_validacion() -> pd.DataFrame:
    return pd.read_csv(RUTA_VALIDACION, parse_dates=["fecha"])


def validacion_vigente() -> bool:
    """True si la validación ya incluye el último partido jugado.

    Se compara por contenido y no por fecha de modificación de los archivos: al clonar el repositorio
    (Streamlit Cloud, GitHub Actions) todos los archivos quedan con la misma hora y esa comparación
    dejaría de tener sentido."""
    if not RUTA_VALIDACION.exists():
        return False
    validados = pd.read_csv(RUTA_VALIDACION, usecols=["fecha"], parse_dates=["fecha"]).fecha.max()
    jugados = pd.read_csv(DATA / "partidos.csv", usecols=["fecha", "goles_local"], parse_dates=["fecha"])
    return validados >= jugados.dropna(subset=["goles_local"]).fecha.max()


# ============================================================================ pronóstico

def cargar_proximos() -> pd.DataFrame:
    """Partidos por jugar, en orden cronológico."""
    df = pd.read_csv(DATA / "proximos.csv", parse_dates=["fecha"])
    return df.sort_values(["fecha", "hora_mx", "match_id"], na_position="first").reset_index(drop=True)


def pronosticar() -> pd.DataFrame:
    """Pronóstico de todos los partidos por jugar con los dos modelos, entrenados con todo lo jugado.
    Devuelve los goles esperados y el rho de cada modelo; las matrices de marcadores se arman
    después con matrices_marcador()."""
    from catboost import CatBoostRegressor, Pool

    jugados, futuro = cargar_partidos(), cargar_proximos()
    if futuro.empty:
        return futuro
    todo = pd.concat([jugados, futuro.assign(goles_local=np.nan, goles_visitante=np.nan)], ignore_index=True)

    # --- Pi-ratings + CatBoost
    tabla = construir_variables(todo)
    ent, pre = tabla[tabla.goles_local.notna()], tabla[tabla.goles_local.isna()]
    X = ent[VARIABLES]
    m_l = CatBoostRegressor(loss_function="Poisson", **PARAMS_CATBOOST).fit(X, ent.goles_local, cat_features=CATEGORICAS)
    m_v = CatBoostRegressor(loss_function="Poisson", **PARAMS_CATBOOST).fit(X, ent.goles_visitante, cat_features=CATEGORICAS)
    pool_ent = Pool(X, cat_features=CATEGORICAS)
    rho_pi = ajustar_rho(np.clip(m_l.predict(pool_ent), .05, 6), np.clip(m_v.predict(pool_ent), .05, 6),
                         ent.goles_local.to_numpy(), ent.goles_visitante.to_numpy())
    pool_pre = Pool(pre[VARIABLES], cat_features=CATEGORICAS)

    # --- Dixon-Coles, con el decaimiento medido desde el primer partido por jugar
    idx, N = indexar_equipos(todo)
    dc = ajustar_dc(idx[idx.goles_local.notna()], N, fecha_ref=futuro.fecha.min())
    por_jugar = idx[idx.goles_local.isna()].set_index("match_id").reindex(pre.match_id)
    dc_l, dc_v = lambdas_dc(dc, por_jugar.ih.to_numpy(), por_jugar.ia.to_numpy())

    extra = pre[["match_id", "pi_local_casa", "pi_visit_fuera", "pi_dif_esperada",
                 "forma_pts5_local", "forma_pts5_visitante"]].assign(
        pi_lam_l=np.clip(m_l.predict(pool_pre), .05, 6), pi_lam_v=np.clip(m_v.predict(pool_pre), .05, 6),
        pi_rho=rho_pi, dc_lam_l=dc_l, dc_lam_v=dc_v, dc_rho=dc["rho"])
    return futuro.merge(extra, on="match_id")


def matriz_modelo(fila, modelo: str) -> np.ndarray:
    """Matriz de marcadores de un partido pronosticado. modelo: 'pi', 'dc' o 'mz' (promedio de ambas)."""
    if modelo == "mz":
        return (matriz_modelo(fila, "pi") + matriz_modelo(fila, "dc")) / 2
    return matrices_marcador(fila[f"{modelo}_lam_l"], fila[f"{modelo}_lam_v"], fila[f"{modelo}_rho"])[1][0]


def mercados(m: np.ndarray) -> dict:
    """Probabilidades de los mercados de apuestas más comunes a partir de una matriz de marcadores."""
    k = m.shape[0]
    gl, gv = np.indices(m.shape)
    total = gl + gv
    orden = np.argsort(m, axis=None)[::-1]
    return {"p1": float(m[gl > gv].sum()), "px": float(m[gl == gv].sum()), "p2": float(m[gl < gv].sum()),
            "goles_l": float((m.sum(1) * np.arange(k)).sum()), "goles_v": float((m.sum(0) * np.arange(k)).sum()),
            "mas_15": float(m[total > 1.5].sum()), "mas_25": float(m[total > 2.5].sum()),
            "mas_35": float(m[total > 3.5].sum()),
            "ambos": float(m[(gl > 0) & (gv > 0)].sum()),
            "marcadores": [(int(i // k), int(i % k), float(m.flat[i])) for i in orden[:5]]}


# ============================================================================ métricas

def rps(probs, y):
    """Ranked probability score para 1X2, en el orden local, empate, visitante."""
    return (((np.cumsum(probs, 1)[:, :2] - np.cumsum(np.eye(3)[y], 1)[:, :2]) ** 2).sum(1)).mean() / 2


def metricas_1x2(probs, y) -> dict:
    probs = np.clip(np.asarray(probs, float), 1e-12, 1)
    probs = probs / probs.sum(1, keepdims=True)
    y = np.asarray(y, int)
    return {"Log loss": float(-np.log(probs[np.arange(len(y)), y]).mean()),
            "RPS": float(rps(probs, y)),
            "Brier": float(((probs - np.eye(3)[y]) ** 2).sum(1).mean()),
            "Acierto": float((probs.argmax(1) == y).mean() * 100)}


def metricas_marcador(val: pd.DataFrame, pref: str) -> dict:
    gl, gv = val.goles_local.to_numpy(), val.goles_visitante.to_numpy()
    return {"Marcador exacto": float(((val[f"{pref}_marc_l"] == gl) & (val[f"{pref}_marc_v"] == gv)).mean() * 100),
            "LL marcador": float(-np.log(np.clip(val[f"{pref}_p_marcador"], 1e-12, 1)).mean()),
            "MAE goles": float((np.abs(val[f"{pref}_lam_l"] - gl).mean() + np.abs(val[f"{pref}_lam_v"] - gv).mean()) / 2)}


# ============================================================================ afinación (uso ocasional)

def afinar_hiperparametros(desde=2009, hasta=2012):
    """Elige los hiperparámetros con torneos ANTERIORES al periodo evaluado.
    Imprime la tabla; los valores ganadores se fijan a mano en las constantes de arriba."""
    partidos = cargar_partidos()
    previos = partidos[partidos.anio_torneo <= hasta]

    print(f"Pi-ratings: RMSE de la diferencia de goles esperada, {desde}-{hasta}")
    real = previos.goles_local - previos.goles_visitante
    filtro = (previos.anio_torneo >= desde).to_numpy()
    filas = []
    for lam in (0.02, 0.03, 0.035, 0.045, 0.06, 0.08):
        for gam in (0.3, 0.5, 0.7, 0.9):
            err = (real - calcular_pi_ratings(previos, lam, gam).pi_dif_esperada)[filtro]
            filas.append({"lambda": lam, "gamma": gam, "rmse": float(np.sqrt((err ** 2).mean()))})
    print(pd.DataFrame(filas).sort_values("rmse").head(5).round(4).to_string(index=False))

    print(f"\nDixon-Coles: log loss walk-forward, {desde}-{hasta}")
    filas = []
    for xi in (0.0005, 0.001, 0.0018, 0.0025, 0.0035):
        for hpe in (False, True):
            for reg in (0.0, 2.0, 5.0):
                v = validar_dc(previos, desde, hasta, xi=xi, home_por_equipo=hpe, reg=reg)
                y = previos.set_index("match_id").y.reindex(v.match_id).to_numpy()
                m = metricas_1x2(v[["dc_p1", "dc_px", "dc_p2"]].to_numpy(), y)
                filas.append({"xi": xi, "por_equipo": hpe, "reg": reg, "log_loss": m["Log loss"], "rps": m["RPS"]})
    print(pd.DataFrame(filas).sort_values("log_loss").round(4).to_string(index=False))


if __name__ == "__main__":
    import sys
    import time

    if "--afinar" in sys.argv:
        afinar_hiperparametros()
        sys.exit()

    t0 = time.time()
    val = construir_validacion(progreso=lambda f, t: print(f"  {f * 100:5.1f}%  {t}", flush=True))
    print(f"\n{len(val):,} partidos validados en {time.time() - t0:.0f}s -> {RUTA_VALIDACION}")
    y = val.y.to_numpy()
    con = val.mk_p1.notna().to_numpy()
    for nombre, pref in (("Pi-ratings + CatBoost", "pi"), ("Dixon-Coles", "dc"), ("Mezcla 50/50", "mz"),
                         ("Mercado", "mk"), ("Tasa base", "base")):
        m = metricas_1x2(val.loc[con, [f"{pref}_p1", f"{pref}_px", f"{pref}_p2"]].to_numpy(), y[con])
        print(f"  {nombre:<22} log loss {m['Log loss']:.4f} | RPS {m['RPS']:.4f} | acierto {m['Acierto']:.1f}%")
