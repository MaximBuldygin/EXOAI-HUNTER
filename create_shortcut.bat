@echo off
cd /d "%~dp0"
echo Creating Desktop shortcut PlanetHunter AI...

powershell -NoProfile -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\PlanetHunter AI.lnk'); $s.TargetPath = '%~dp0PlanetHunter.exe'; $s.WorkingDirectory = '%~dp0'; $s.Description = 'PlanetHunter AI'; $s.IconLocation = 'shell32.dll,13'; $s.Save()"

echo.
echo [DONE] Shortcut PlanetHunter AI created on Desktop!
pause
