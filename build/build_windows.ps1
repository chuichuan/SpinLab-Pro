# SpinLab Pro 2.0 — Local Windows x64 Build Script (PowerShell)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

Write-Host "=== 1. Installing Python desktop build dependencies ===" -ForegroundColor Cyan
python -m pip install --upgrade pip
python -m pip install -r requirements-desktop.txt

Write-Host "=== 2. Downloading portable FFmpeg for Windows x64 ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "$Root\bin" | Out-Null
if (-not (Test-Path "$Root\bin\ffmpeg.exe")) {
    $ffZip = "$env:TEMP\ffmpeg-essentials.zip"
    Invoke-WebRequest -Uri "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip" -OutFile $ffZip
    Expand-Archive -Path $ffZip -DestinationPath "$env:TEMP\ffmpeg_extract" -Force
    $ffBin = Get-ChildItem -Path "$env:TEMP\ffmpeg_extract" -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
    $fpBin = Get-ChildItem -Path "$env:TEMP\ffmpeg_extract" -Recurse -Filter "ffprobe.exe" | Select-Object -First 1
    Copy-Item $ffBin.FullName "$Root\bin\ffmpeg.exe" -Force
    Copy-Item $fpBin.FullName "$Root\bin\ffprobe.exe" -Force
}

Write-Host "=== 3. Building Portable Windows EXE (fast startup) ===" -ForegroundColor Cyan
pyinstaller --noconfirm --clean build\SpinLabPro2_portable.spec

Write-Host "=== 4. Running Frozen EXE Self-Test ===" -ForegroundColor Cyan
$env:SPINLAB_SELFTEST_LOG = "$Root\dist\selftest_portable.log"
$p = Start-Process -FilePath "$Root\dist\SpinLabPro2\SpinLabPro2.exe" -ArgumentList "--self-test" -Wait -PassThru
Get-Content $env:SPINLAB_SELFTEST_LOG
if ($p.ExitCode -ne 0) { throw "Portable EXE self-test failed with code $($p.ExitCode)" }

Write-Host "=== 5. Building Single-File Standalone EXE ===" -ForegroundColor Cyan
pyinstaller --noconfirm --clean build\SpinLabPro2_single.spec

Write-Host "=== Done! Outputs in dist\ ===" -ForegroundColor Green
