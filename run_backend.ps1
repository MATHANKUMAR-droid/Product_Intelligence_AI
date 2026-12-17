$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location (Join-Path $root 'backend')

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        throw 'Python was not found. Install Python 3.10 or newer and enable it in PATH.'
    }
}
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip. Check your internet connection.' }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed.' }
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
