"""
BETiTLÁN - Descarga y arma la base de datos de Liga MX.

Pasos:
  1. football-data.co.uk -> resultados + momios de cierre (2012/13 en adelante)
  2. Transfermarkt       -> historial completo (liga + liguilla) y calendario de TODAS
                            las competencias de cada club (descanso, Concachampions, Leagues Cup)
  3. Próximos partidos   -> Transfermarkt (siempre) + API-Football (opcional, con API key)

Salidas en data/:
  partidos.csv   partidos jugados, listos para pi ratings / CatBoost
  proximos.csv   partidos por jugar, con las mismas variables de contexto
  equipos.csv    catálogo de equipos (EDITABLE: ciudad, lat, lon, altitud; no se sobrescribe)
  raw/           datos crudos de cada fuente
  cache/         HTML de Transfermarkt (las temporadas cerradas no se vuelven a descargar)

Uso:
  python descargar_datos.py                 # historial desde 2005
  python descargar_datos.py --desde 2010
  python descargar_datos.py --refrescar     # vuelve a descargar la temporada actual

API-Football (opcional): define la variable de entorno API_FOOTBALL_KEY.
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
import time
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup

RAIZ = Path(__file__).resolve().parent
DATA = RAIZ / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"

TZ_MX = ZoneInfo("America/Mexico_City")
TZ_TM = ZoneInfo("Europe/Berlin")   # Transfermarkt muestra las horas en hora de Europa central
TZ_FD = ZoneInfo("Europe/London")   # football-data usa hora del Reino Unido

FD_URL = "https://www.football-data.co.uk/new/MEX.csv"
TM_BASE = "https://www.transfermarkt.com"
API_FOOTBALL_URL = "https://v3.football.api-sports.io/fixtures"
API_FOOTBALL_LIGA_MX = 262

# Competencias de Transfermarkt que forman la Liga MX: código -> (torneo, fase)
TM_LIGA = {
    "MEXA": ("Apertura", "Regular"),
    "MEX1": ("Clausura", "Regular"),
    "POMX": ("Apertura", "Liguilla"),
    "POME": ("Clausura", "Liguilla"),
}
TM_PAGINAS_LIGA = {"MEXA": "liga-mx-apertura", "MEX1": "liga-mx-clausura"}

PAUSA_SEG = 2.5                      # entre peticiones a Transfermarkt, para no ser bloqueados
CACHE_HORAS_TEMPORADA_ACTUAL = 6

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/128.0 Safari/537.36"),
    "Accept-Language": "en-US,en;q=0.9",
}

# clave, palabras clave (se buscan en el nombre normalizado de Transfermarkt), ciudad, lat, lon, altitud (m)
# Ubicación = ciudad donde juega de local. El orden importa: lo más específico va primero.
# Si un equipo no se reconoce, queda vacío en data/equipos.csv para llenarlo a mano.
CLUBES = [
    ("tecos",         ["tecos"],                       "Zapopan",           20.713, -103.410, 1580),
    ("leones_negros", ["leones negros", "udeg"],       "Guadalajara",       20.705, -103.328, 1560),
    ("atlas",         ["atlas"],                       "Guadalajara",       20.705, -103.328, 1560),
    ("chivas",        ["chivas", "guadalajara"],       "Zapopan",           20.682, -103.463, 1570),
    ("america",       ["america"],                     "Ciudad de México",  19.303,  -99.150, 2240),
    ("cruz_azul",     ["cruz azul"],                   "Ciudad de México",  19.383,  -99.178, 2240),
    ("pumas",         ["pumas", "unam"],               "Ciudad de México",  19.332,  -99.192, 2270),
    ("toluca",        ["toluca"],                      "Toluca",            19.287,  -99.667, 2660),
    ("pachuca",       ["pachuca"],                     "Pachuca",           20.105,  -98.756, 2400),
    ("lobos_buap",    ["lobos", "buap"],               "Puebla",            19.004,  -98.211, 2150),
    ("puebla",        ["puebla"],                      "Puebla",            19.078,  -98.162, 2135),
    ("queretaro",     ["queretaro", "gallos blancos"], "Querétaro",         20.578, -100.366, 1820),
    ("leon",          ["leon"],                        "León",              21.115, -101.657, 1815),
    ("santos",        ["santos"],                      "Torreón",           25.627, -103.380, 1130),
    ("monterrey",     ["monterrey", "rayados"],        "Guadalupe, NL",     25.669, -100.245,  540),
    ("tigres",        ["tigres", "uanl"],              "San Nicolás, NL",   25.722, -100.312,  510),
    ("tijuana",       ["tijuana", "xolos"],            "Tijuana",           32.506, -116.997,   50),
    ("juarez",        ["juarez", "indios"],            "Ciudad Juárez",     31.741, -106.468, 1140),
    ("mazatlan",      ["mazatlan"],                    "Mazatlán",          23.244, -106.420,   10),
    ("morelia",       ["morelia", "monarcas"],         "Morelia",           19.717, -101.233, 1920),
    ("necaxa",        ["necaxa"],                      "Aguascalientes",    21.881, -102.275, 1880),
    ("san_luis",      ["san luis"],                    "San Luis Potosí",   22.141, -100.945, 1860),
    ("veracruz",      ["veracruz", "tiburones"],       "Veracruz",          19.175,  -96.137,   10),
    ("chiapas",       ["chiapas", "jaguares"],         "Tuxtla Gutiérrez",  16.757,  -93.130,  530),
    ("dorados",       ["dorados", "sinaloa"],          "Culiacán",          24.786, -107.402,   40),
    ("atlante",       ["atlante"],                     "Ciudad de México",  19.303,  -99.150, 2240),  # Estadio Azteca
]

# Mudanzas: (clave, desde, hasta, ciudad, lat, lon, altitud). Entre esas fechas el club jugó de local
# en otra sede que la de CLUBES / data/equipos.csv, y las distancias y altitudes se calculan con ella.
SEDES_TEMPORALES = [
    ("atlante", "2007-07-01", "2020-12-31", "Cancún", 21.144, -86.848, 10),
]

CLASICOS = [
    {"america", "chivas"},      # Clásico Nacional
    {"america", "pumas"},       # Clásico Capitalino
    {"america", "cruz_azul"},   # Clásico Joven
    {"tigres", "monterrey"},    # Clásico Regio
    {"chivas", "atlas"},        # Clásico Tapatío
]

MOMIOS_FD = {
    "PSCH": "momio_pin_1", "PSCD": "momio_pin_x", "PSCA": "momio_pin_2",
    "AvgCH": "momio_prom_1", "AvgCD": "momio_prom_x", "AvgCA": "momio_prom_2",
    "MaxCH": "momio_max_1", "MaxCD": "momio_max_x", "MaxCA": "momio_max_2",
    "B365CH": "momio_b365_1", "B365CD": "momio_b365_x", "B365CA": "momio_b365_2",
    "BFECH": "momio_bfe_1", "BFECD": "momio_bfe_x", "BFECA": "momio_bfe_2",
}

RE_FECHA = re.compile(r"(\d{2})/(\d{2})/(\d{4}|\d{2})\b")
RE_HORA = re.compile(r"(\d{1,2}):(\d{2})\s*(AM|PM)", re.I)
RE_MARCADOR = re.compile(r"(\d+)\s*:\s*(\d+)")
RE_VEREIN = re.compile(r"/verein/(\d+)")


# ----------------------------------------------------------------------------- utilidades

def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", texto.lower()).strip()


def ubicar_club(texto: str):
    t = f" {normalizar(texto)} "
    for clave, palabras, ciudad, lat, lon, alt in CLUBES:
        if any(f" {p} " in t for p in palabras):
            return clave, ciudad, lat, lon, alt
    return None, None, None, None, None


def distancia_km(lat1, lon1, lat2, lon2) -> float:
    if any(pd.isna(v) for v in (lat1, lon1, lat2, lon2)):
        return float("nan")
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return round(2 * 6371 * asin(sqrt(a)), 1)


def temporada_actual(hoy: datetime) -> int:
    """Temporada Transfermarkt: saison_id Y = Apertura Y (jul-dic) + Clausura Y+1 (ene-may)."""
    return hoy.year if hoy.month >= 7 else hoy.year - 1


def a_hora_mx(fecha: pd.Timestamp, hh: int, mm: int, tz_origen: ZoneInfo) -> datetime:
    return datetime(fecha.year, fecha.month, fecha.day, hh, mm, tzinfo=tz_origen).astimezone(TZ_MX)


def guardar(df: pd.DataFrame, ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for col in df.columns:
        if col.startswith("fecha") and pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].dt.strftime("%Y-%m-%d")
    df.to_csv(ruta, index=False, encoding="utf-8-sig")


class Descargador:
    """HTTP con pausa, reintentos y caché en disco para Transfermarkt."""

    def __init__(self, refrescar: bool):
        self.sesion = requests.Session()
        self.sesion.headers.update(HEADERS)
        self.refrescar = refrescar
        self._ultimo = 0.0

    def get(self, url: str, pausar: bool = True, **kw) -> requests.Response | None:
        for intento in range(4):
            if pausar:
                espera = PAUSA_SEG - (time.time() - self._ultimo)
                if espera > 0:
                    time.sleep(espera)
                self._ultimo = time.time()
            try:
                r = self.sesion.get(url, timeout=30, **kw)
            except requests.RequestException as e:
                print(f"   ! error de red ({e}); reintentando...")
                time.sleep(5 * (intento + 1))
                continue
            if r.status_code == 200:
                return r
            if r.status_code in (403, 429, 500, 502, 503, 504):
                print(f"   ! HTTP {r.status_code} en {url}; reintentando...")
                time.sleep(15 * (intento + 1))
                continue
            print(f"   ! HTTP {r.status_code} en {url}; se omite")
            return None
        print(f"   ! no se pudo descargar {url}")
        return None

    def html_tm(self, ruta: str, volatil: bool) -> str | None:
        archivo = CACHE / (re.sub(r"[^A-Za-z0-9]+", "_", ruta.strip("/")) + ".html")
        if archivo.exists():
            edad_h = (time.time() - archivo.stat().st_mtime) / 3600
            if not volatil or (not self.refrescar and edad_h < CACHE_HORAS_TEMPORADA_ACTUAL):
                return archivo.read_text(encoding="utf-8")
        r = self.get(TM_BASE + ruta)
        if r is None:
            return archivo.read_text(encoding="utf-8") if archivo.exists() else None
        archivo.parent.mkdir(parents=True, exist_ok=True)
        archivo.write_text(r.text, encoding="utf-8")
        return r.text


# ----------------------------------------------------------------------------- paso 1

def paso1_football_data(d: Descargador) -> pd.DataFrame:
    print("\n[1/3] football-data.co.uk (resultados + momios de cierre)")
    r = d.get(FD_URL, pausar=False)
    if r is None:
        print("   ! no se pudo descargar; se continúa sin momios")
        return pd.DataFrame()
    guardar_bytes = RAW / "football_data_mex.csv"
    guardar_bytes.parent.mkdir(parents=True, exist_ok=True)
    guardar_bytes.write_bytes(r.content)

    try:
        fd = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
    except UnicodeDecodeError:
        fd = pd.read_csv(io.BytesIO(r.content), encoding="latin-1")
    fd = fd.dropna(subset=["Home", "Away", "HG", "AG"]).reset_index(drop=True)

    fechas = pd.to_datetime(fd["Date"], dayfirst=True, format="mixed")
    fechas_mx = []
    for f, h in zip(fechas, fd.get("Time", pd.Series([None] * len(fd)))):
        m = re.match(r"^(\d{1,2}):(\d{2})$", str(h))
        if m:
            fechas_mx.append(pd.Timestamp(a_hora_mx(f, int(m[1]), int(m[2]), TZ_FD).date()))
        else:
            fechas_mx.append(f.normalize())

    salida = pd.DataFrame({
        "fd_fila": fd.index,
        "saison": fd["Season"].astype(str).str[:4].astype(int),
        "fecha_fd": fechas_mx,
        "fd_local": fd["Home"].str.strip(),
        "fd_visitante": fd["Away"].str.strip(),
        "fd_goles_local": fd["HG"].astype(int),
        "fd_goles_visitante": fd["AG"].astype(int),
    })
    for col, nuevo in MOMIOS_FD.items():
        if col in fd.columns:
            salida[nuevo] = pd.to_numeric(fd[col], errors="coerce")
    print(f"   {len(salida)} partidos, temporadas {salida.saison.min()}-{salida.saison.max() + 1}")
    return salida


# ----------------------------------------------------------------------------- paso 2

def clubes_de_liga(html: str) -> dict[int, tuple[str, str]]:
    """Clubes de una página 'gesamtspielplan' de liga: {tm_id: (nombre, slug)}."""
    soup = BeautifulSoup(html, "lxml")
    clubes = {}
    for tr in soup.select("div.box table tr"):
        if not tr.select_one("a[href*='spielbericht']"):
            continue
        for a in tr.select("a[href*='/verein/']"):
            m = RE_VEREIN.search(a["href"])
            if m and a.get("title"):
                slug = a["href"].strip("/").split("/")[0]
                clubes.setdefault(int(m[1]), (a["title"].strip(), slug))
    return clubes


def leer_marcador(texto: str) -> dict:
    t = texto.lower()
    m = RE_MARCADOR.search(t)
    penales = "pens" in t or "i.e." in t
    prorroga = "aet" in t or "n.v." in t
    if not m:
        return {"jugado": False, "goles_local": None, "goles_visitante": None, "penales": 0, "prorroga": 0}
    if penales:
        # Transfermarkt muestra el marcador de la tanda, no el del partido: se deja vacío
        return {"jugado": True, "goles_local": None, "goles_visitante": None, "penales": 1, "prorroga": 1}
    return {"jugado": True, "goles_local": int(m[1]), "goles_visitante": int(m[2]),
            "penales": 0, "prorroga": int(prorroga)}


def partidos_de_club(html: str, club_id: int) -> list[dict]:
    """Todos los partidos oficiales de un club en una temporada (todas las competencias)."""
    soup = BeautifulSoup(html, "lxml")
    filas = []
    for box in soup.select("div.box"):
        enc = box.select_one("h2 a[href*='/wettbewerb/'], .content-box-headline a[href*='/wettbewerb/']")
        if not enc:
            continue
        m_comp = re.search(r"/wettbewerb/([A-Z0-9]+)", enc["href"])
        if not m_comp:
            continue
        codigo, competicion = m_comp[1], enc.get_text(" ", strip=True)

        for tr in box.select("table tbody tr"):
            a_res = tr.select_one("a[href*='spielbericht']")
            celdas = tr.find_all("td", recursive=False)
            if not a_res or len(celdas) < 5:
                continue
            m_id = re.search(r"spielbericht/(\d+)", a_res["href"])
            texto = tr.get_text(" ", strip=True)
            m_f = RE_FECHA.search(texto)
            rival = next((a for a in tr.select("a[href*='/verein/']") if RE_VEREIN.search(a["href"])), None)
            if not (m_id and m_f and rival):
                continue

            anio = int(m_f[3]) + (2000 if len(m_f[3]) == 2 else 0)
            fecha = pd.Timestamp(anio, int(m_f[2]), int(m_f[1]))
            hora_mx = None
            m_h = RE_HORA.search(texto)
            if m_h:
                hh = int(m_h[1]) % 12 + (12 if m_h[3].upper() == "PM" else 0)
                dt = a_hora_mx(fecha, hh, int(m_h[2]), TZ_TM)
                fecha, hora_mx = pd.Timestamp(dt.date()), dt.strftime("%H:%M")

            condicion = next((c.get_text(strip=True) for c in celdas
                              if c.get_text(strip=True) in ("H", "A")), None)
            nombre_rival = next((a.get_text(" ", strip=True) for a in tr.select("a[href*='/verein/']")
                                 if a.get_text(strip=True)), "")
            nombre_rival = re.sub(r"\s*\(\d+\.\)\s*", " ", nombre_rival).strip()

            filas.append({
                "match_id": int(m_id[1]),
                "codigo": codigo,
                "competicion": competicion,
                "ronda": celdas[0].get_text(" ", strip=True),
                "club_id": club_id,
                "rival_id": int(RE_VEREIN.search(rival["href"])[1]),
                "rival_nombre": nombre_rival,
                "rival_slug": rival["href"].strip("/").split("/")[0],
                "condicion": condicion,
                "fecha": fecha,
                "hora_mx": hora_mx,
                **leer_marcador(a_res.get_text(" ", strip=True)),
            })
    return filas


def paso2_transfermarkt(d: Descargador, desde: int, actual: int):
    print(f"\n[2/3] Transfermarkt (temporadas {desde}-{desde + 1} a {actual}-{actual + 1})")
    print("   La primera corrida tarda ~20 min por la pausa entre peticiones; después usa el caché.")
    filas, nombres = [], {}
    for saison in range(desde, actual + 1):
        volatil = saison >= actual
        clubes = {}
        for codigo, slug in TM_PAGINAS_LIGA.items():
            html = d.html_tm(f"/{slug}/gesamtspielplan/wettbewerb/{codigo}/saison_id/{saison}", volatil)
            if html:
                clubes.update(clubes_de_liga(html))
        print(f"   {saison}-{saison + 1}: {len(clubes)} clubes", end="", flush=True)
        for cid, (nombre, slug) in clubes.items():
            nombres.setdefault(cid, (nombre, slug))
            html = d.html_tm(f"/{slug}/spielplan/verein/{cid}/saison_id/{saison}", volatil)
            if html:
                for f in partidos_de_club(html, cid):
                    f["saison"] = saison
                    filas.append(f)
            print(".", end="", flush=True)
        print()

    crudo = pd.DataFrame(filas)
    if crudo.empty:
        sys.exit("   ! Transfermarkt no devolvió partidos. Revisa tu conexión o si te bloquearon (HTTP 403).")
    guardar(crudo, RAW / "tm_partidos_por_club.csv")

    for r in crudo.drop_duplicates("rival_id").itertuples():
        nombres.setdefault(r.rival_id, (r.rival_nombre, r.rival_slug))

    # Calendario de todas las competencias (para descanso y partidos internacionales)
    calendario = crudo[["club_id", "match_id", "fecha", "codigo", "competicion"]].drop_duplicates(["club_id", "match_id"])
    guardar(calendario, RAW / "tm_calendario_clubes.csv")

    # Partidos de Liga MX, un renglón por partido
    liga = crudo[crudo.codigo.isin(TM_LIGA)].copy()
    liga["es_local"] = liga.condicion.eq("H")
    liga = liga.sort_values("es_local", ascending=False).drop_duplicates("match_id")
    liga["local_id"] = liga.club_id.where(liga.es_local, liga.rival_id)
    liga["visitante_id"] = liga.rival_id.where(liga.es_local, liga.club_id)

    liga["torneo"] = liga.codigo.map(lambda c: TM_LIGA[c][0])
    liga["anio_torneo"] = liga.saison + (liga.torneo == "Clausura").astype(int)
    liga["temporada"] = liga.saison.map(lambda s: f"{s}-{str(s + 1)[2:]}")
    es_regular = liga.codigo.map(lambda c: TM_LIGA[c][1] == "Regular")
    es_playin = liga.ronda.str.contains(r"prelim|play|reclass|repech|qualif", case=False, regex=True)
    liga["fase"] = "Liguilla"
    liga.loc[es_playin, "fase"] = "Play-in"
    liga.loc[es_regular, "fase"] = "Regular"
    liga["jornada"] = pd.to_numeric(liga.ronda.where(es_regular), errors="coerce").astype("Int64")
    liga = liga.drop(columns=["club_id", "rival_id", "rival_nombre", "rival_slug", "condicion", "es_local"])
    return liga, calendario, nombres


# ----------------------------------------------------------------------------- equipos y contexto

def construir_equipos(nombres: dict[int, tuple[str, str]]) -> pd.DataFrame:
    ruta = DATA / "equipos.csv"
    columnas = ["tm_id", "equipo", "clave", "ciudad", "lat", "lon", "altitud_m"]
    previo = pd.read_csv(ruta, encoding="utf-8-sig") if ruta.exists() else pd.DataFrame(columns=columnas)
    conocidos = set(previo.tm_id.astype(int))
    nuevos = []
    for cid, (nombre, slug) in sorted(nombres.items()):
        if cid in conocidos:
            continue
        clave, ciudad, lat, lon, alt = ubicar_club(f"{nombre} {slug.replace('-', ' ')}")
        nuevos.append({"tm_id": cid, "equipo": nombre, "clave": clave, "ciudad": ciudad,
                       "lat": lat, "lon": lon, "altitud_m": alt})
    equipos = pd.concat([previo, pd.DataFrame(nuevos, columns=columnas)], ignore_index=True)
    equipos["tm_id"] = equipos.tm_id.astype(int)
    guardar(equipos, ruta)
    return equipos


def agregar_contexto(liga: pd.DataFrame, calendario: pd.DataFrame, equipos: pd.DataFrame) -> pd.DataFrame:
    fechas_todas = {c: sorted(g.drop_duplicates()) for c, g in calendario.groupby("club_id").fecha}
    otras = calendario[~calendario.codigo.isin(TM_LIGA)]
    fechas_otras = {c: sorted(g) for c, g in otras.groupby("club_id").fecha}

    def descanso(club, fecha):
        arr = fechas_todas.get(club, [])
        i = bisect_left(arr, fecha)
        return (fecha - arr[i - 1]).days if i > 0 else None

    def contar(club, desde, hasta):
        arr = fechas_otras.get(club, [])
        return bisect_right(arr, hasta) - bisect_left(arr, desde)

    un_dia = timedelta(days=1)
    for lado in ("local", "visitante"):
        ids, fechas = liga[f"{lado}_id"], liga.fecha
        liga[f"dias_descanso_{lado}"] = [descanso(c, f) for c, f in zip(ids, fechas)]
        liga[f"intl_prev7_{lado}"] = [contar(c, f - 7 * un_dia, f - un_dia) for c, f in zip(ids, fechas)]
        liga[f"intl_prox4_{lado}"] = [contar(c, f + un_dia, f + 4 * un_dia) for c, f in zip(ids, fechas)]

    eq = equipos.set_index("tm_id")
    for lado in ("local", "visitante"):
        info = eq.reindex(liga[f"{lado}_id"])
        liga[lado] = info.equipo.values
        liga[f"clave_{lado}"] = info.clave.values
        liga[f"altitud_{lado}"] = info.altitud_m.values
        liga[f"ciudad_{lado}"] = info.ciudad.values
        liga[f"lat_{lado}"] = info.lat.values
        liga[f"lon_{lado}"] = info.lon.values
        # Sede vigente en la fecha del partido, si el club estaba mudado
        for clave, desde, hasta, ciudad, lat, lon, alt in SEDES_TEMPORALES:
            mudado = ((liga[f"clave_{lado}"] == clave)
                      & liga.fecha.between(pd.Timestamp(desde), pd.Timestamp(hasta))).to_numpy()
            # Columna por columna: asignarlas juntas, con texto y números, les cambia el tipo a todas
            for col, valor in (("ciudad", ciudad), ("lat", lat), ("lon", lon), ("altitud", float(alt))):
                liga.loc[mudado, f"{col}_{lado}"] = valor
    liga["dif_altitud"] = liga.altitud_local - liga.altitud_visitante
    liga["distancia_km"] = [distancia_km(a, b, c, e) for a, b, c, e in
                            zip(liga.lat_visitante, liga.lon_visitante, liga.lat_local, liga.lon_local)]
    liga["clasico"] = [int({a, b} in CLASICOS) for a, b in zip(liga.clave_local, liga.clave_visitante)]
    return liga.drop(columns=[c for c in liga.columns if c.startswith("_")])


# ----------------------------------------------------------------------------- unir football-data

def mapear_equipos(liga: pd.DataFrame, fd: pd.DataFrame) -> pd.DataFrame:
    """Agrega a football-data los ids de Transfermarkt de cada equipo, por votación:
    misma fecha ±1 día y mismo marcador."""
    jugados = liga.dropna(subset=["goles_local", "goles_visitante"])
    indice = defaultdict(list)
    for r in jugados.itertuples():
        indice[(r.fecha, int(r.goles_local), int(r.goles_visitante))].append((r.local_id, r.visitante_id))

    votos = defaultdict(Counter)
    for r in fd.itertuples():
        candidatos = set()
        for dd in (-1, 0, 1):
            candidatos.update(indice.get((r.fecha_fd + timedelta(days=dd), r.fd_goles_local, r.fd_goles_visitante), []))
        if len(candidatos) == 1:
            loc, vis = candidatos.pop()
            votos[(r.saison, r.fd_local)][loc] += 1
            votos[(r.saison, r.fd_visitante)][vis] += 1

    por_nombre = defaultdict(Counter)
    for (_, nombre), c in votos.items():
        por_nombre[nombre].update(c)

    def mapear(saison, nombre):
        if votos.get((saison, nombre)):
            return votos[(saison, nombre)].most_common(1)[0][0]
        return por_nombre[nombre].most_common(1)[0][0] if por_nombre.get(nombre) else None

    fd = fd.copy()
    fd["local_id"] = [mapear(s, n) for s, n in zip(fd.saison, fd.fd_local)]
    fd["visitante_id"] = [mapear(s, n) for s, n in zip(fd.saison, fd.fd_visitante)]
    sin_mapa = sorted(set(fd.fd_local[fd.local_id.isna()]) | set(fd.fd_visitante[fd.visitante_id.isna()]))
    if sin_mapa:
        print(f"   ! nombres de football-data sin equivalencia: {sin_mapa}")
    return fd


def unir_football_data(liga: pd.DataFrame, fd: pd.DataFrame) -> pd.DataFrame:
    """Pega a cada partido los momios y el marcador de football-data."""
    if fd.empty:
        return liga

    fd = mapear_equipos(liga, fd)
    mapa = (pd.concat([fd[["fd_local", "local_id"]].set_axis(["football_data", "tm_id"], axis=1),
                       fd[["fd_visitante", "visitante_id"]].set_axis(["football_data", "tm_id"], axis=1)])
            .dropna().drop_duplicates().sort_values("football_data"))
    guardar(mapa, RAW / "mapa_nombres_football_data.csv")

    fd = fd.dropna(subset=["local_id", "visitante_id"]).astype({"local_id": int, "visitante_id": int})
    cruce = liga[["match_id", "local_id", "visitante_id", "fecha"]].merge(fd, on=["local_id", "visitante_id"])
    cruce["_dif"] = (cruce.fecha - cruce.fecha_fd).abs().dt.days
    cruce = (cruce[cruce._dif <= 1].sort_values("_dif")
             .drop_duplicates("match_id").drop_duplicates("fd_fila"))
    print(f"   football-data: {len(cruce)} de {len(fd)} partidos unidos con Transfermarkt")

    columnas = ["match_id", "fd_goles_local", "fd_goles_visitante"] + [c for c in MOMIOS_FD.values() if c in cruce]
    liga = liga.merge(cruce[columnas], on="match_id", how="left")

    distinto = liga.goles_local.notna() & liga.fd_goles_local.notna() & (
        (liga.goles_local != liga.fd_goles_local) | (liga.goles_visitante != liga.fd_goles_visitante))
    if distinto.any():
        print(f"   ! {int(distinto.sum())} partidos con marcador distinto entre fuentes "
              "(se deja el de Transfermarkt; revisa columnas fd_goles_*)")
    # Liguilla definida en penales: Transfermarkt no da el marcador del partido; se toma el de football-data
    faltan = liga.goles_local.isna() & liga.fd_goles_local.notna()
    liga.loc[faltan, "goles_local"] = liga.loc[faltan, "fd_goles_local"]
    liga.loc[faltan, "goles_visitante"] = liga.loc[faltan, "fd_goles_visitante"]
    return liga


# ----------------------------------------------------------------------------- paso 3

def paso3_api_football(d: Descargador) -> None:
    clave = os.environ.get("API_FOOTBALL_KEY")
    if not clave:
        print("   API-Football: sin API_FOOTBALL_KEY, se omite (los próximos partidos salen de Transfermarkt)")
        return
    r = d.get(API_FOOTBALL_URL, pausar=False, headers={"x-apisports-key": clave},
              params={"league": API_FOOTBALL_LIGA_MX, "next": 30})
    if r is None:
        return
    datos = r.json()
    if datos.get("errors"):
        print(f"   ! API-Football respondió: {datos['errors']}")
        return
    filas = [{
        "fixture_id": x["fixture"]["id"],
        "fecha_utc": x["fixture"]["date"],
        "ronda": x["league"]["round"],
        "local": x["teams"]["home"]["name"],
        "visitante": x["teams"]["away"]["name"],
        "estadio": (x["fixture"].get("venue") or {}).get("name"),
        "arbitro": x["fixture"].get("referee"),
    } for x in datos.get("response", [])]
    guardar(pd.DataFrame(filas), RAW / "apifootball_proximos.csv")
    print(f"   API-Football: {len(filas)} próximos partidos -> data/raw/apifootball_proximos.csv")


# ----------------------------------------------------------------------------- main

COLUMNAS = [
    "match_id", "fecha", "hora_mx", "temporada", "torneo", "anio_torneo", "fase", "ronda", "jornada",
    "local_id", "local", "visitante_id", "visitante", "goles_local", "goles_visitante", "resultado",
    "penales", "prorroga",
    "dias_descanso_local", "dias_descanso_visitante",
    "intl_prev7_local", "intl_prev7_visitante", "intl_prox4_local", "intl_prox4_visitante",
    "altitud_local", "altitud_visitante", "dif_altitud", "distancia_km", "clasico",
    "ciudad_local", "lat_local", "lon_local", "ciudad_visitante", "lat_visitante", "lon_visitante",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="BETiTLÁN: descarga de datos de Liga MX")
    p.add_argument("--desde", type=int, default=2005, help="primera temporada (año de inicio del Apertura)")
    p.add_argument("--refrescar", action="store_true", help="vuelve a descargar la temporada actual")
    args = p.parse_args()

    hoy = pd.Timestamp(datetime.now(TZ_MX).date())
    actual = temporada_actual(hoy)
    d = Descargador(args.refrescar)

    fd = paso1_football_data(d)
    liga, calendario, nombres = paso2_transfermarkt(d, args.desde, actual)
    equipos = construir_equipos(nombres)
    liga = agregar_contexto(liga, calendario, equipos)
    liga = unir_football_data(liga, fd)

    gl, gv = liga.goles_local, liga.goles_visitante
    liga["resultado"] = None
    liga.loc[gl > gv, "resultado"] = "1"
    liga.loc[gl < gv, "resultado"] = "2"
    liga.loc[(gl == gv) | (liga.penales == 1), "resultado"] = "X"
    liga[["goles_local", "goles_visitante"]] = liga[["goles_local", "goles_visitante"]].astype("Int64")

    momios = [c for c in MOMIOS_FD.values() if c in liga]
    columnas = COLUMNAS + momios + [c for c in ("fd_goles_local", "fd_goles_visitante") if c in liga]
    liga = liga.sort_values(["fecha", "hora_mx", "match_id"], na_position="first")

    jugados = liga[liga.jugado][columnas]
    proximos = liga[~liga.jugado & (liga.fecha >= hoy)][columnas].drop(
        columns=["goles_local", "goles_visitante", "resultado", "penales", "prorroga"]
        + [c for c in ("fd_goles_local", "fd_goles_visitante") if c in columnas])
    guardar(jugados, DATA / "partidos.csv")
    guardar(proximos, DATA / "proximos.csv")

    print("\n[3/3] Próximos partidos")
    print(f"   Transfermarkt: {len(proximos)} partidos -> data/proximos.csv")
    paso3_api_football(d)

    # ----- resumen
    print("\nResumen data/partidos.csv")
    resumen = jugados.groupby(["temporada", "torneo", "fase"]).size().unstack("fase", fill_value=0)
    print(resumen.to_string())
    sin_goles = jugados.goles_local.isna().sum()
    if sin_goles:
        print(f"\n   ! {sin_goles} partidos sin marcador (liguilla en penales sin dato en football-data)")
    if momios:
        desde_fd = jugados[jugados.fecha >= fd.fecha_fd.min()]
        print(f"   Momios Pinnacle desde 2012: {desde_fd.momio_pin_1.notna().mean():.0%} de los partidos")
    faltan_ubic = equipos[equipos.lat.isna()]
    if not faltan_ubic.empty:
        print("\n   ! Equipos sin ubicación (llénalos en data/equipos.csv y vuelve a correr):")
        for r in faltan_ubic.itertuples():
            print(f"     {r.tm_id}  {r.equipo}")
    print("\nListo.")


if __name__ == "__main__":
    main()
