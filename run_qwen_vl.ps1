$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root ".venv\\Scripts\\python.exe"
$ModelCache = Join-Path $Root ".hf-cache"
$LocalAppData = Join-Path $Root ".localappdata"

if (-not (Test-Path $Python)) {
    throw "Python environment not found at $Python"
}

$CertBundle = & $Python -c "import certifi; print(certifi.where())"
$null = New-Item -ItemType Directory -Force -Path $ModelCache, $LocalAppData
$env:HF_HOME = $ModelCache
$env:TRANSFORMERS_CACHE = Join-Path $ModelCache "transformers"
$env:LOCALAPPDATA = $LocalAppData
$env:APPDATA = $LocalAppData
$env:SSL_CERT_FILE = $CertBundle
$env:REQUESTS_CA_BUNDLE = $CertBundle

& $Python (Join-Path $Root "scripts\\chat_qwen_vl.py") @args
