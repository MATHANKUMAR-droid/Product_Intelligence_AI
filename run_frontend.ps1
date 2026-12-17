$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location (Join-Path $root 'frontend')
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw 'Node.js and npm were not found. Install the current Node.js LTS release, then reopen this window.'
}
if (-not (Test-Path 'node_modules')) {
    npm install
    if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
}
npm run dev -- --host 127.0.0.1
