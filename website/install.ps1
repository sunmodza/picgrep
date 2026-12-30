# picgrep one-line installer for Windows (PowerShell) — includes @bundle/starter packs
# Usage: irm https://sunmodza.github.io/picgrep/install.ps1 | iex
# Set $env:PICGREP_NO_STARTER = "1" to skip downloading starter ONNX models.
$ErrorActionPreference = "Stop"

$Repo = "sunmodza/picgrep"
$Target = "x86_64-pc-windows-msvc"
$Archive = "picgrep-$Target.zip"
$Url = "https://github.com/$Repo/releases/latest/download/$Archive"
$InstallDir = if ($env:PICGREP_INSTALL_DIR) { $env:PICGREP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "picgrep\bin" }

Write-Host "Installing picgrep ($Target)..." -ForegroundColor Cyan
$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("picgrep-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
    $ZipPath = Join-Path $TmpDir $Archive
    try {
        Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing
    } catch {
        Write-Warning "Prebuilt binary download failed from $Url"
        Write-Host "Fallback (Rust Cargo): cargo install --git https://github.com/$Repo picgrep-cli" -ForegroundColor Yellow
        throw
    }

    Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $BinPath = Join-Path $InstallDir "picgrep.exe"
    Copy-Item (Join-Path $TmpDir "picgrep.exe") $BinPath -Force

    # Add to User PATH if missing
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (-not $UserPath) { $UserPath = "" }
    $Parts = $UserPath -split ";" | Where-Object { $_ -ne "" }
    if ($Parts -notcontains $InstallDir) {
        $NewPath = ($Parts + $InstallDir) -join ";"
        [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
        $env:Path = "$InstallDir;$env:Path"
        Write-Host "Added $InstallDir to your User PATH." -ForegroundColor Green
    }

    Write-Host "Installed: $BinPath" -ForegroundColor Green
    & $BinPath --version

    if ($env:PICGREP_NO_STARTER -ne "1") {
        Write-Host ""
        Write-Host "Installing verified @bundle/starter packs (core/quality, core/color, YOLOX-S, RapidOCR)..." -ForegroundColor Cyan
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & $BinPath install @bundle/starter
        $starterCode = $LASTEXITCODE
        $ErrorActionPreference = $prevPref
        if ($starterCode -ne 0) {
            Write-Warning "Starter pack download failed (offline or blocked). Binary is ready; models will auto-install on first query."
        }
    }

    Write-Host ""
    Write-Host "Ready! Try:" -ForegroundColor Cyan
    Write-Host '  picgrep -r "cat{2} on sofa -dog" ./photos'
    Write-Host '  picgrep -r "-blur person text:/INV-\d+/" ./docs'
} finally {
    Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
