[CmdletBinding()]
param(
    [ValidateRange(1, 65535)]
    [int]$Port = 8501,

    [string]$AppPath = 'app.py'
)

$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    Write-Error 'Виртуальное окружение не найдено. Восстановите .venv по инструкции в ENVIRONMENT.md.' -ErrorAction Continue
    exit 1
}

$launch = 'import asyncio; from streamlit.web.cli import main; asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()); main()'

Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -c $launch run $AppPath --server.fileWatcherType none --server.port $Port
    $exitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

exit $exitCode
