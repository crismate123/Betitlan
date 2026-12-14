@echo off
rem BETiTLAN: reconstruye la base completa desde Transfermarkt, valida los modelos y sube los datos a GitHub.
rem Se corre desde un equipo propio porque Transfermarkt no responde a los servidores de GitHub.
cd /d "%~dp0"
set CODIGO=0
echo Actualizacion del %DATE% %TIME%
git pull --rebase --autostash || goto :error
python descargar_datos.py --refrescar || goto :error
python modelos.py || goto :error
git add data/partidos.csv data/proximos.csv data/equipos.csv data/validacion_modelos.csv
git diff --cached --quiet && (echo Los datos ya estaban al dia. & goto :fin)
git commit -m "Datos de Liga MX actualizados" || goto :error
git push || goto :error
echo.
echo Listo: datos subidos. La app se actualiza sola en un par de minutos.
goto :fin
:error
set CODIGO=1
echo.
echo Algo fallo. Revisa el mensaje de arriba; no se subio nada incompleto.
:fin
if not "%1"=="/auto" pause
exit /b %CODIGO%
