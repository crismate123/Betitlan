# BETiTLÁN

Pronóstico de marcadores y ganadores de la Liga MX. Por Materanda · Martingalo Lab.

La app combina dos modelos:

- **Pi-ratings + CatBoost**: calificaciones pi de local y visitante (Constantinou y Fenton, 2013) más
  contexto (altitud, viaje, descanso, forma), con dos CatBoost Poisson para los goles de cada equipo.
- **Dixon-Coles** (1997): ataque y defensa por equipo con decaimiento temporal y ventaja de local
  propia de cada club.

## Pestañas

| Pestaña | Qué tiene |
|---|---|
| Pronóstico de jornada | Probabilidades 1X2, marcador, goles y momios justos de cada partido por jugar; calculadora de valor |
| Selección de modelos | Validación walk-forward desde 2013 contra el mercado y la tasa base |
| Histórico Liga MX | Tasas base, equipos, cara a cara y rentabilidad contra el mercado |
| Stats lab | Geografía de la localía, distribuciones, correlaciones y pruebas de hipótesis |
| Acerca del autor | Autor y ficha técnica |

## Ejecutar en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Datos

Los CSV de `data/` vienen de Transfermarkt y football-data.co.uk, y se actualizan por dos vías:

- **Automática** (`actualizar_nube.py`, lunes y jueves en GitHub Actions): agrega resultados y momios nuevos
  de football-data, revalida los modelos y sube los cambios.
- **Completa** (`actualizar.bat`, desde un equipo propio): reconstruye todo desde Transfermarkt, con jornadas,
  fases, calendario y otras competencias. Conviene correrla al menos al inicio de cada torneo y de la liguilla,
  porque Transfermarkt no responde a los servidores de GitHub.

## Archivos

| Archivo | Para qué |
|---|---|
| `app.py` | La app de Streamlit |
| `modelos.py` | Pi-ratings, CatBoost, Dixon-Coles, validación y pronóstico |
| `historico.py` | Cálculos de la pestaña Histórico |
| `statslab.py` | Cálculos de la pestaña Stats lab |
| `descargar_datos.py` | Descarga completa de la base de datos |
| `actualizar_nube.py` | Actualización ligera, la que corre en GitHub |
| `actualizar.bat` | Actualización completa y subida a GitHub con doble clic |

Herramienta de análisis con fines académicos. Ningún pronóstico garantiza un resultado; apuesta solo lo
que puedas permitirte perder.
