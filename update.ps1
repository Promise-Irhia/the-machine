# Updates your installed copy from a new the-machine zip. Your .env, memories and workspace are never touched.
# Run from the project folder:   .\update.ps1                (uses the newest the-machine*.zip in Downloads)
#                                .\update.ps1 -Zip C:\path\the-machine-v0.5.zip
param([string]$Zip = "")
$ErrorActionPreference = "Stop"
$dest = $PSScriptRoot
if (-not $Zip) {
    $found = Get-ChildItem "$env:USERPROFILE\Downloads\the-machine*.zip" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $found) { Write-Host "No the-machine*.zip in Downloads. Pass -Zip <path>."; exit 1 }
    $Zip = $found.FullName
}
Write-Host "Updating from $Zip"
$tmp = Join-Path $env:TEMP "machine-update-tmp"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
Expand-Archive -Path $Zip -DestinationPath $tmp -Force
robocopy "$tmp\the-machine" $dest /E /XD .venv data workspace __pycache__ /XF .env | Out-Null
if ($LASTEXITCODE -ge 8) { Write-Host "Copy failed (robocopy code $LASTEXITCODE)."; exit 1 }
Remove-Item $tmp -Recurse -Force
if (Test-Path "$dest\.venv\Scripts\python.exe") {
    & "$dest\.venv\Scripts\python.exe" -m pip install -q -r "$dest\requirements.txt"
}
Write-Host "Updated. Start it with:  python run.py --voice"
