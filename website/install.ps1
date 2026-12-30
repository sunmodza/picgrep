# picgrep one-line installer for Windows (PowerShell) — includes bundled ONNX Runtime + @bundle/starter
# Usage: irm https://sunmodza.github.io/picgrep/install.ps1 | iex
# Set $env:PICGREP_NO_STARTER = "1" to skip downloading starter ONNX models.
$ErrorActionPreference = "Stop"

$Repo = "sunmodza/picgrep"
$Target = "x86_64-pc-windows-msvc"
$Archive = "picgrep-$Target.zip"
$Url = "https://github.com/$Repo/releases/latest/download/$Archive"
$InstallDir = if ($env:PICGREP_INSTALL_DIR) { $env:PICGREP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "picgrep\bin" }
$PicgrepHome = if ($env:PICGREP_HOME) { $env:PICGREP_HOME } else { Join-Path $env:USERPROFILE ".picgrep" }
$RuntimeDir = Join-Path $PicgrepHome "runtime"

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
    $FoundBin = Get-ChildItem -Path $TmpDir -Recurse -Filter "picgrep.exe" | Select-Object -First 1
    Copy-Item $FoundBin.FullName $BinPath -Force

    # Install bundled ONNX Runtime DLLs (v1.20.1+) into ~/.picgrep/runtime/ and next to picgrep.exe
    $OrtDlls = Get-ChildItem -Path $TmpDir -Recurse -Filter "onnxruntime*.dll"
    if ($OrtDlls.Count -gt 0) {
        New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
        foreach ($dll in $OrtDlls) {
            Copy-Item $dll.FullName (Join-Path $RuntimeDir $dll.Name) -Force
            Copy-Item $dll.FullName (Join-Path $InstallDir $dll.Name) -Force
        }
        Write-Host "Installed bundled ONNX Runtime ($($OrtDlls.Count) DLLs) to $RuntimeDir" -ForegroundColor Green
    }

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
    Write-Host '  picgrep -r --similar ./ref.jpg --top 10 ./photos'
} finally {
    Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
