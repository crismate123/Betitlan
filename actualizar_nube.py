"""
BETiTLÁN - Actualización ligera, la que corre en GitHub Actions.

Transfermarkt no entrega sus páginas a los servidores de GitHub, así que ahí no se puede reconstruir la
base con descargar_datos.py. Este script parte de los CSV que ya están en data/ y solo les agrega lo nuevo
que publica football-data.co.uk:

  - resultados y momios de cierre de los partidos recién jugados -> partidos.csv
  - próximos partidos, cuando ya los publicó                     -> proximos.csv

Es un complemento, no un sustituto. football-data no distingue jornada ni fase, no incluye otras
competencias (los días de descanso de un partido que no estaba en el calendario cuentan solo Liga MX) y
publica el calendario con pocos días de anticipación. Al correr descargar_datos.py en un equipo propio, la
base se reconstruye completa y lo agregado aquí se reemplaza por el dato de Transfermarkt.

Uso:
  python actualizar_nube.py
"""
from __future__ import annotations

import io
import re
import sys
from datetime import datetime

import pandas as pd

import descargar_datos as D

FD_PROXIMOS_URL = "https://www.football-data.co.uk/new_league_fixtures.csv"
DIAS_MISMO_PARTIDO = 3       # tolerancia de fecha para reconocer un partido ya registrado
DIAS_REPROGRAMADO = 60       # cuánto se pudo mover un partido respecto al calendario guardado
JORNADAS = 17                # partidos por equipo en la fase regular


def equivalencias(partidos: pd.DataFrame, fd: pd.DataFrame) -> dict[str, int]:
    """Nombre de football-data -> id de Transfermarkt, según las temporadas más recientes de cada nombre."""
    m = D.mapear_equipos(partidos, fd)
    pares = pd.concat([m[["saison", "fd_local", "local_id"]].set_axis(["saison", "nombre", "id"], axis=1),
                       m[["saison", "fd_visitante", "visitante_id"]].set_axis(["saison", "nombre", "id"], axis=1)]
                      ).dropna()
    pares = pares[pares.saison >= pares.groupby("nombre").saison.transform("max") - 2]
    return pares.groupby("nombre").id.agg(lambda s: int(s.mode().iloc[0])).to_dict()


def buscar(df: pd.DataFrame, local: int, visitante: int, fecha: pd.Timestamp, dias: int):
    """Índice del partido más cercano a `fecha` entre los mismos equipos y con la misma localía, o None."""
    c = df[(df.local_id == local) & (df.visitante_id == visitante)]
    dif = (c.fecha - fecha).abs()
    return dif.idxmin() if len(c) and dif.min() <= pd.Timedelta(days=dias) else None


def partido_nuevo(partidos: pd.DataFrame, local: int, visitante: int, fecha: pd.Timestamp, hora) -> dict:
    """Datos básicos de un partido que no estaba en el calendario. La fase se deduce: si los dos equipos
    ya completaron su fase regular, es liguilla."""
    torneo = "Apertura" if fecha.month >= 7 else "Clausura"
    saison = fecha.year if torneo == "Apertura" else fecha.year - 1
    reg = partidos[(partidos.anio_torneo == fecha.year) & (partidos.torneo == torneo) & (partidos.fase == "Regular")]
    jugados = [int(((reg.local_id == e) | (reg.visitante_id == e)).sum()) for e in (local, visitante)]
    fase = "Liguilla" if min(jugados) >= JORNADAS else "Regular"
    return {"match_id": -int(f"{fecha:%Y%m%d}{local % 10000:04d}"),    # negativo: id provisional, no de Transfermarkt
            "fecha": fecha, "hora_mx": hora, "temporada": f"{saison}-{str(saison + 1)[2:]}", "torneo": torneo,
            "anio_torneo": fecha.year, "fase": fase, "ronda": "Liguilla" if fase == "Liguilla" else "Por confirmar",
            "local_id": local, "visitante_id": visitante, "codigo": "MEXA" if torneo == "Apertura" else "MEX1"}


def con_contexto(filas: list[dict], partidos: pd.DataFrame, proximos: pd.DataFrame, equipos) -> pd.DataFrame:
    """Altitud, viaje, descanso y clásico de los partidos nuevos, con las mismas reglas que la descarga completa."""
    nuevos = pd.DataFrame(filas)
    base = pd.concat([partidos[["match_id", "fecha", "local_id", "visitante_id"]],
                      proximos[["match_id", "fecha", "local_id", "visitante_id"]],
                      nuevos[["match_id", "fecha", "local_id", "visitante_id"]]])
    calendario = pd.concat([base.rename(columns={lado: "club_id"})[["club_id", "match_id", "fecha"]]
                            for lado in ("local_id", "visitante_id")]).assign(codigo="MEXA")
    return D.agregar_contexto(nuevos, calendario, equipos)


def leer_calendario_fd(d: D.Descargador) -> pd.DataFrame:
    """Próximos partidos de Liga MX que ya publicó football-data, con fecha y hora de México."""
    r = d.get(FD_PROXIMOS_URL, pausar=False)
    vacio = pd.DataFrame(columns=["local", "visitante", "fecha", "hora"])
    if r is None:
        print("   ! no se pudo leer el calendario de football-data")
        return vacio
    df = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig", encoding_errors="replace")
    filas = []
    for x in df[df.Country.astype(str).str.strip() == "Mexico"].itertuples():
        fecha = pd.to_datetime(x.Date, dayfirst=True)
        m = re.match(r"^(\d{1,2}):(\d{2})$", str(x.Time))
        hora = None
        if m:
            dt = D.a_hora_mx(fecha, int(m[1]), int(m[2]), D.TZ_FD)
            fecha, hora = pd.Timestamp(dt.date()), dt.strftime("%H:%M")
        filas.append({"local": x.Home.strip(), "visitante": x.Away.strip(), "fecha": fecha, "hora": hora})
    return pd.DataFrame(filas) if filas else vacio


def actualizar(partidos, proximos, equipos, fd, calendario, hoy):
    """Devuelve (partidos, proximos) con lo nuevo de football-data. No toca los partidos ya registrados."""
    ids = equivalencias(partidos, fd)
    columnas_p, columnas_q = list(partidos.columns), list(proximos.columns)

    # ---------- Resultados nuevos
    agregados, sin_calendario = [], []
    # Solo se revisa desde un mes antes del último partido: lo anterior ya lo concilió la descarga completa
    recientes = fd[fd.fecha_fd >= partidos.fecha.max() - pd.Timedelta(days=30)].sort_values("fecha_fd")
    for x in recientes.itertuples():
        local, visitante = ids.get(x.fd_local), ids.get(x.fd_visitante)
        if local is None or visitante is None:
            print(f"   ! equipo sin equivalencia, se omite: {x.fd_local} vs {x.fd_visitante}")
            continue
        if buscar(partidos, local, visitante, x.fecha_fd, DIAS_MISMO_PARTIDO) is not None:
            continue
        gl, gv = x.fd_goles_local, x.fd_goles_visitante
        resultado = {"goles_local": gl, "goles_visitante": gv, "fd_goles_local": gl, "fd_goles_visitante": gv,
                     "resultado": "1" if gl > gv else "2" if gl < gv else "X", "penales": 0, "prorroga": 0,
                     **{c: getattr(x, c) for c in D.MOMIOS_FD.values() if c in columnas_p and hasattr(x, c)}}
        i = buscar(proximos, local, visitante, x.fecha_fd, DIAS_REPROGRAMADO)
        if i is not None:
            agregados.append({**proximos.loc[i].to_dict(), **resultado, "fecha": x.fecha_fd})
            proximos = proximos.drop(index=i)
        else:
            sin_calendario.append((local, visitante, x.fecha_fd, resultado))
    if sin_calendario:
        # La fase y el descanso dependen de lo ya jugado, así que cuentan también los partidos de esta corrida
        previos = pd.concat([partidos, pd.DataFrame(agregados, columns=columnas_p)]) if agregados else partidos
        filas = []
        for local, visitante, fecha, resultado in sin_calendario:
            fila = {**partido_nuevo(previos, local, visitante, fecha, None), **resultado}
            previos = pd.concat([previos, pd.DataFrame([fila]).reindex(columns=columnas_p)])
            filas.append(fila)
        previos = previos[~previos.match_id.isin([x["match_id"] for x in filas])]
        agregados += con_contexto(filas, previos, proximos, equipos).to_dict("records")
    if agregados:
        nuevos = pd.DataFrame(agregados).reindex(columns=columnas_p)
        partidos = pd.concat([partidos, nuevos], ignore_index=True).sort_values(
            ["fecha", "hora_mx", "match_id"], na_position="first", ignore_index=True)
        for x in nuevos.sort_values("fecha").itertuples():
            print(f"   + {x.fecha:%d/%m/%Y} {x.local} {int(x.goles_local)}-{int(x.goles_visitante)} {x.visitante}")

    # ---------- Calendario
    por_agregar = []
    for x in calendario[calendario.fecha >= hoy].itertuples():
        local, visitante = ids.get(x.local), ids.get(x.visitante)
        if local is None or visitante is None:
            print(f"   ! equipo sin equivalencia, se omite: {x.local} vs {x.visitante}")
            continue
        if buscar(partidos, local, visitante, x.fecha, DIAS_MISMO_PARTIDO) is not None:
            continue                                             # ya se jugó
        i = buscar(proximos, local, visitante, x.fecha, DIAS_REPROGRAMADO)
        if i is None:
            por_agregar.append(partido_nuevo(partidos, local, visitante, x.fecha, x.hora))
        else:
            proximos.loc[i, "fecha"] = x.fecha                    # puede haberse reprogramado
            if x.hora:
                proximos.loc[i, "hora_mx"] = x.hora
    if por_agregar:
        nuevos = con_contexto(por_agregar, partidos, proximos, equipos).reindex(columns=columnas_q)
        proximos = nuevos if proximos.empty else pd.concat([proximos, nuevos], ignore_index=True)
        print(f"   + {len(por_agregar)} partidos por jugar")
    proximos = proximos[proximos.fecha >= hoy].sort_values(["fecha", "hora_mx"], na_position="first")
    return partidos, proximos


def leer(ruta) -> pd.DataFrame:
    df = pd.read_csv(ruta, encoding="utf-8-sig", dtype={"resultado": str, "ronda": str, "hora_mx": str})
    df["fecha"] = pd.to_datetime(df.fecha)
    return df


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    partidos, proximos = leer(D.DATA / "partidos.csv"), leer(D.DATA / "proximos.csv")
    equipos = pd.read_csv(D.DATA / "equipos.csv", encoding="utf-8-sig")
    antes_p, antes_q = len(partidos), proximos.copy()
    d = D.Descargador(refrescar=False)
    fd = D.paso1_football_data(d)
    if fd.empty:
        sys.exit("   ! football-data no respondió: no hay nada que actualizar.")
    hoy = pd.Timestamp(datetime.now(D.TZ_MX).date())
    partidos, proximos = actualizar(partidos, proximos, equipos, fd, leer_calendario_fd(d), hoy)

    # Solo se escribe lo que cambió, para no generar commits vacíos
    if len(partidos) > antes_p:
        enteras = ["goles_local", "goles_visitante", "jornada", "penales", "prorroga"]
        partidos[enteras] = partidos[enteras].astype("Int64")
        D.guardar(partidos, D.DATA / "partidos.csv")
    if not proximos.reset_index(drop=True).equals(antes_q):
        D.guardar(proximos, D.DATA / "proximos.csv")
    print(f"\npartidos.csv: {len(partidos) - antes_p} nuevos (último: {partidos.fecha.max():%d/%m/%Y}) | "
          f"proximos.csv: {len(proximos)} por jugar")


if __name__ == "__main__":
    main()
