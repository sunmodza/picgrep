# picgrep one-line installer & updater for Windows (PowerShell)
# Usage: irm https://sunmodza.github.io/picgrep/install.ps1 | iex
# Optional env vars:
#   $env:PICGREP_VERSION    = "v0.2.1"  (pin a specific release tag)
#   $env:PICGREP_FORCE      = "1"       (reinstall even if already up to date)
#   $env:PICGREP_NO_STARTER = "1"       (skip downloading @bundle/starter models)
# In a script block, so that `irm | iex` leaves the preferences and functions of the calling session alone.
& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    } catch {}

    $Repo = "sunmodza/picgrep"
    $Target = "x86_64-pc-windows-msvc"
    $Archive = "picgrep-$Target.zip"
    $InstallDir = if ($env:PICGREP_INSTALL_DIR) { $env:PICGREP_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "picgrep\bin" }
    $PicgrepHome = if ($env:PICGREP_HOME) { $env:PICGREP_HOME } else { Join-Path $env:USERPROFILE ".picgrep" }
    $RuntimeDir = Join-Path $PicgrepHome "runtime"
    $BinPath = Join-Path $InstallDir "picgrep.exe"

    function Replace-FileSafe {
        param(
            [Parameter(Mandatory = $true)][string]$Source,
            [Parameter(Mandatory = $true)][string]$Destination
        )
        $destDir = Split-Path -Parent $Destination
        if ($destDir -and -not (Test-Path $destDir)) {
            New-Item -ItemType Directory -Force -Path $destDir | Out-Null
        }
        # Clean up any leftover .old files from a previous in-use update
        $oldPattern = "$Destination.old*"
        Get-ChildItem -Path $oldPattern -ErrorAction SilentlyContinue | ForEach-Object {
            Remove-Item $_.FullName -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path $Destination) {
            try {
                Copy-Item -Path $Source -Destination $Destination -Force -ErrorAction Stop
                return
            } catch {
                # Windows allows renaming an in-use .exe/.dll even when overwriting fails
                $backup = "$Destination.old.$([Guid]::NewGuid().ToString('N').Substring(0, 8))"
                Move-Item -Path $Destination -Destination $backup -Force
                Copy-Item -Path $Source -Destination $Destination -Force
                Remove-Item -Path $backup -Force -ErrorAction SilentlyContinue
                return
            }
        }
        Copy-Item -Path $Source -Destination $Destination -Force
    }

    # Returns PATH with the entry appended, or unchanged when it is there already, as text or through a variable.
    function Add-PathEntry {
        param([string]$PathValue, [string]$Entry)
        $parts = @($PathValue -split ";" | Where-Object { $_ -ne "" })
        $known = @($parts | ForEach-Object { [Environment]::ExpandEnvironmentVariables($_).TrimEnd("\") })
        if ($known -contains $Entry.TrimEnd("\")) { return $PathValue }
        return ($parts + $Entry) -join ";"
    }

    function Get-InstalledVersion {
        param([string]$ExePath)
        if (-not (Test-Path $ExePath)) { return $null }
        # Text on stderr alone must not count as a failure.
        $ErrorActionPreference = "Continue"
        try {
            # Not piped into Select-Object -First: that can stop the program early and lose its exit code.
            $out = @(& $ExePath --version 2>$null)
            if ($LASTEXITCODE -ne 0) { return $null }
            if ("$out" -match '(\d+\.\d+\.\d+[^\s]*)') { return $Matches[1] }
        } catch {}
        return $null
    }

    # Resolve target release tag
    $Tag = $env:PICGREP_VERSION
    if ($Tag -and -not $Tag.StartsWith("v")) { $Tag = "v$Tag" }
    if (-not $Tag) {
        try {
            $headers = @{ "User-Agent" = "picgrep-installer" }
            $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $headers -UseBasicParsing
            $Tag = $release.tag_name
        } catch {
            $Tag = "latest"
        }
    }

    $CurrentVersion = Get-InstalledVersion $BinPath
    $TargetVersion = if ($Tag -ne "latest") { $Tag.TrimStart("v") } else { $null }

    if ($CurrentVersion -and $TargetVersion -and ($CurrentVersion -eq $TargetVersion) -and ($env:PICGREP_FORCE -ne "1")) {
        Write-Host "picgrep $CurrentVersion is already installed and up to date ($BinPath)." -ForegroundColor Green
        Write-Host "Tip: run 'picgrep update --force' or set `$env:PICGREP_FORCE='1' to reinstall." -ForegroundColor DarkGray
        return
    }

    if ($CurrentVersion -and $TargetVersion) {
        Write-Host "Updating picgrep $CurrentVersion -> $TargetVersion ($Target)..." -ForegroundColor Cyan
    } elseif ($CurrentVersion) {
        Write-Host "Updating picgrep ($CurrentVersion -> latest, $Target)..." -ForegroundColor Cyan
    } else {
        Write-Host "Installing picgrep ($Target)..." -ForegroundColor Cyan
    }

    if ($Tag -eq "latest") {
        $Url = "https://github.com/$Repo/releases/latest/download/$Archive"
        $SumsUrl = "https://github.com/$Repo/releases/latest/download/SHA256SUMS.txt"
    } else {
        $Url = "https://github.com/$Repo/releases/download/$Tag/$Archive"
        $SumsUrl = "https://github.com/$Repo/releases/download/$Tag/SHA256SUMS.txt"
    }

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

        # Every release publishes SHA256SUMS.txt, so an archive that cannot be checked is never installed.
        $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"
        try {
            Invoke-WebRequest -Uri $SumsUrl -OutFile $SumsPath -UseBasicParsing
        } catch {
            Write-Warning "Could not download $SumsUrl, so the archive cannot be verified. Nothing was installed."
            Write-Host "If this release was published a moment ago, try again in a minute." -ForegroundColor Yellow
            throw
        }
        $expectedLine = Get-Content $SumsPath | Where-Object { $_ -match "\s+\*?$([regex]::Escape($Archive))$" } | Select-Object -First 1
        if (-not $expectedLine) { throw "No SHA-256 entry for $Archive in SHA256SUMS.txt. Nothing was installed." }
        $expectedHash = ($expectedLine.Trim() -split "\s+")[0].ToLowerInvariant()
        $actualHash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash) {
            throw "SHA-256 mismatch for $Archive! Expected $expectedHash, got $actualHash. Nothing was installed."
        }
        Write-Host "Verified SHA-256 checksum." -ForegroundColor DarkGray

        Expand-Archive -Path $ZipPath -DestinationPath $TmpDir -Force
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        $FoundBin = Get-ChildItem -Path $TmpDir -Recurse -Filter "picgrep.exe" | Select-Object -First 1
        if (-not $FoundBin) { throw "picgrep.exe not found in downloaded archive." }
        # Start the new binary before it replaces a working one.
        if (-not (Get-InstalledVersion $FoundBin.FullName)) {
            throw "The downloaded picgrep.exe does not start on this system. Nothing was changed. Fallback (Rust Cargo): cargo install --git https://github.com/$Repo picgrep-cli"
        }
        Replace-FileSafe -Source $FoundBin.FullName -Destination $BinPath

        # Install bundled ONNX Runtime DLLs into ~/.picgrep/runtime/ and next to picgrep.exe
        $OrtDlls = Get-ChildItem -Path $TmpDir -Recurse -Filter "onnxruntime*.dll"
        if ($OrtDlls.Count -gt 0) {
            New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
            foreach ($dll in $OrtDlls) {
                Replace-FileSafe -Source $dll.FullName -Destination (Join-Path $RuntimeDir $dll.Name)
                Replace-FileSafe -Source $dll.FullName -Destination (Join-Path $InstallDir $dll.Name)
            }
            Write-Host "Installed bundled ONNX Runtime ($($OrtDlls.Count) DLLs) to $RuntimeDir" -ForegroundColor Green
        }

        # Add to User PATH if missing
        # Straight from the registry: [Environment] expands entries such as %USERPROFILE%\bin and would write them back expanded.
        $EnvKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey("Environment")
        try {
            $UserPath = [string]$EnvKey.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
            $NewPath = Add-PathEntry -PathValue $UserPath -Entry $InstallDir
            if ($NewPath -ne $UserPath) {
                $EnvKey.SetValue("Path", $NewPath, [Microsoft.Win32.RegistryValueKind]::ExpandString)
                # A registry write is silent. Removing a variable that does not exist tells running programs to reload PATH.
                [Environment]::SetEnvironmentVariable("PICGREP_INSTALL_BROADCAST", $null, "User")
                Write-Host "Added $InstallDir to your User PATH." -ForegroundColor Green
            }
        } finally {
            $EnvKey.Close()
        }
        if (($env:Path -split ";") -notcontains $InstallDir) {
            $env:Path = "$InstallDir;$env:Path"
        }

        Write-Host "Installed: $BinPath" -ForegroundColor Green
        & $BinPath --version

        $PacksDir = Join-Path $PicgrepHome "packages"
        $StarterPresent = (Test-Path (Join-Path $PacksDir "yolo\coco\manifest.yaml")) -and (Test-Path (Join-Path $PacksDir "ocr\rapid\manifest.yaml"))
        if ($env:PICGREP_NO_STARTER -ne "1" -and (-not $StarterPresent -or $env:PICGREP_FORCE -eq "1")) {
            Write-Host ""
            Write-Host "Installing verified @bundle/starter packs (core/quality, core/color, YOLOX-S, RapidOCR)..." -ForegroundColor Cyan
            $prevPref = $ErrorActionPreference
            $ErrorActionPreference = "Continue"
            & $BinPath install '@bundle/starter'
            $starterCode = $LASTEXITCODE
            $ErrorActionPreference = $prevPref
            if ($starterCode -ne 0) {
                Write-Warning "Starter pack download failed (offline or blocked). Binary is ready; models will auto-install on first query."
            }
        } elseif ($StarterPresent) {
            Write-Host "Starter packs already installed (skipped re-download)." -ForegroundColor DarkGray
        }

        Write-Host ""
        Write-Host "Ready! Update anytime with: picgrep update" -ForegroundColor Cyan
        Write-Host '  picgrep -r "cat{2} on sofa -dog" ./photos'
        Write-Host '  picgrep -r "-blur text:/INV-\d+/" ./docs'
        Write-Host '  picgrep -r --similar ./ref.jpg --top 10 ./photos'
    } finally {
        Remove-Item $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
