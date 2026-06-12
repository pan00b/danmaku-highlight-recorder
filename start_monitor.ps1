$ErrorActionPreference = "Stop"
$projectDirectory = Split-Path -Parent $MyInvocation.MyCommand.Path
$url = "http://localhost:8503"

if (Get-NetTCPConnection -LocalPort 8503 -State Listen -ErrorAction SilentlyContinue) {
    Start-Process $url
    exit 0
}

$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (Test-Path -LiteralPath $bundledPython) {
    $python = $bundledPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python was not found. Install Python and run: pip install -r requirements.txt"
    }
    $python = $pythonCommand.Source
}

$logDirectory = Join-Path $env:TEMP "danmaku-highlight-recorder"
New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$stdout = Join-Path $logDirectory "streamlit.out.log"
$stderr = Join-Path $logDirectory "streamlit.err.log"

Start-Process `
    -FilePath $python `
    -ArgumentList @(
        "-m", "streamlit", "run", "app.py",
        "--server.port", "8503",
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false"
    ) `
    -WorkingDirectory $projectDirectory `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr | Out-Null

for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Milliseconds 500
    if (Get-NetTCPConnection -LocalPort 8503 -State Listen -ErrorAction SilentlyContinue) {
        Start-Process $url
        exit 0
    }
}

throw "The app did not start. Check $stderr"
