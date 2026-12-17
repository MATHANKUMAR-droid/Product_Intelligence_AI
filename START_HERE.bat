@echo off
set "ROOT=%~dp0"
start "Product Intelligence AI - Backend" powershell -NoExit -ExecutionPolicy Bypass -File "%ROOT%run_backend.ps1"
start "Product Intelligence AI - Frontend" powershell -NoExit -ExecutionPolicy Bypass -File "%ROOT%run_frontend.ps1"
echo Waiting for the frontend server to start. Keep both PowerShell windows open.
powershell -NoProfile -Command "$limit=(Get-Date).AddMinutes(5); do { Start-Sleep -Seconds 2; $ready=Test-NetConnection 127.0.0.1 -Port 5173 -InformationLevel Quiet -WarningAction SilentlyContinue } until ($ready -or (Get-Date) -gt $limit); if ($ready) { Start-Process 'http://localhost:5173' } else { Write-Host 'Frontend is not ready yet. Check the Frontend PowerShell window for errors.' }"
