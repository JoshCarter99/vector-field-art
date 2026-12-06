$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$studioUv = Join-Path $PSScriptRoot '.tools/bin/uv.exe'
if (-not (Test-Path -LiteralPath $studioUv)) {
    $installedUv = Get-Command uv -ErrorAction SilentlyContinue
    if ($installedUv) {
        $studioUv = $installedUv.Source
    } else {
        Write-Host 'Installing the local project environment manager...'
        python -m pip install --target (Join-Path $PSScriptRoot '.tools') uv
        if ($LASTEXITCODE -ne 0) { throw 'Could not install uv. Install Python 3.12 or uv, then try again.' }
    }
}

& $studioUv sync --locked
if ($LASTEXITCODE -ne 0) { throw 'Environment setup failed. See the message above.' }
Write-Host 'Opening Vector / Form. Press Ctrl+C in this window to stop the studio.'
& (Join-Path $PSScriptRoot '.venv/Scripts/python.exe') -m streamlit run app.py --server.address localhost --server.port 8501 --server.headless false
if ($LASTEXITCODE -ne 0) { throw 'The studio could not start. Check whether port 8501 is already in use.' }
