# Runs website/install.ps1 against a local server with stub archives, through iex as users do.
# Nothing outside a temporary folder and a temporary registry key changes.
# $env:PICGREP_TEST_ARCHIVE = <archive> also installs a real archive.
$ErrorActionPreference = "Stop"
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Work = Join-Path ([IO.Path]::GetTempPath()) ("picgrep-test-" + [Guid]::NewGuid().ToString("N"))
$Archive = "picgrep-x86_64-pc-windows-msvc.zip"
$Release = Join-Path $Work "site\sunmodza\picgrep\releases\download\v9.9.9"
$Api = Join-Path $Work "site\repos\sunmodza\picgrep\releases"
$KeyName = "Software\picgrep-test-" + [Guid]::NewGuid().ToString("N")
$script:Failed = 0
$script:Case = 0
$RealUserPath = (Get-Item "HKCU:\Environment").GetValue("Path", "", "DoNotExpandEnvironmentNames")
$SavedEnv = @{}
foreach ($name in "Path", "PICGREP_HOME", "PICGREP_INSTALL_DIR", "PICGREP_VERSION", "PICGREP_FORCE", "PICGREP_NO_STARTER", "STUB_LOG", "STUB_BROKEN", "ORT_DYLIB_PATH") {
    $SavedEnv[$name] = [Environment]::GetEnvironmentVariable($name)
}

function Check([string]$Name, [bool]$Ok) {
    if ($Ok) { Write-Host "ok   $Name"; return }
    Write-Host "FAIL $Name"
    Write-Host ($script:Log | Out-String)
    Write-Host "error: $script:Problem"
    $script:Failed = 1
}

function Publish-Stub([string]$Exe) {
    $script:Case++
    $script:Dir = Join-Path $Work "case-$script:Case"
    $pack = Join-Path $script:Dir "pack"
    New-Item -ItemType Directory -Force $pack | Out-Null
    Copy-Item $Exe (Join-Path $pack "picgrep.exe")
    Set-Content (Join-Path $pack "onnxruntime.dll") "library"
    Compress-Archive -Path "$pack\*" -DestinationPath (Join-Path $Release $Archive) -Force
    Publish-Sum (Get-FileHash (Join-Path $Release $Archive)).Hash.ToLower() $Archive
    $env:PICGREP_HOME = Join-Path $script:Dir "home"
    $env:PICGREP_INSTALL_DIR = Join-Path $script:Dir "bin"
    $env:STUB_LOG = Join-Path $script:Dir "args.txt"
    $env:PICGREP_VERSION = $env:PICGREP_FORCE = $env:PICGREP_NO_STARTER = $null
    $script:Bin = Join-Path $env:PICGREP_INSTALL_DIR "picgrep.exe"
}

function Publish-Sum([string]$Hash, [string]$Name) {
    [IO.File]::WriteAllText((Join-Path $Release "SHA256SUMS.txt"), "$Hash  $Name`n")
}

function Install-Old {
    New-Item -ItemType Directory -Force $env:PICGREP_INSTALL_DIR | Out-Null
    Copy-Item $OldExe $script:Bin
}

function Invoke-Installer {
    $script:Problem = $null
    try { $script:Log = @(Invoke-Expression $Installer *>&1 | ForEach-Object { "$_" }) } catch { $script:Problem = "$_"; $script:Log = @() }
}

function Get-StubArgs { if (Test-Path $env:STUB_LOG) { @(Get-Content $env:STUB_LOG) } else { @() } }
function Test-OldOnly { (@(Get-ChildItem $env:PICGREP_INSTALL_DIR).Name -join ",") -eq "picgrep.exe" -and (& $script:Bin --version) -eq "picgrep 1.0.0" }

New-Item -ItemType Directory -Force $Release, $Api | Out-Null
$server = $null
try {
    Set-Content (Join-Path $Api "latest") '{ "tag_name": "v9.9.9" }'
    $urlFile = Join-Path $Work "url.txt"
    $server = Start-Process node -ArgumentList "`"$PSScriptRoot\serve.mjs`"", "`"$Work\site`"" -RedirectStandardOutput $urlFile -PassThru -WindowStyle Hidden
    for ($i = 0; $i -lt 100 -and -not (Get-Content $urlFile -ErrorAction SilentlyContinue); $i++) { Start-Sleep -Milliseconds 100 }
    $url = (Get-Content $urlFile | Select-Object -First 1).Trim()

    $source = [IO.File]::ReadAllText((Join-Path $Repo "website\install.ps1"))
    $Installer = $source.Replace('https://api.github.com', $url).Replace('https://github.com/$Repo/releases', "$url/`$Repo/releases")
    $Installer = $Installer.Replace('CreateSubKey("Environment")', "CreateSubKey(`"$KeyName`")")
    if (([regex]::Matches($Installer, [regex]::Escape($url))).Count -ne 5) { throw "the test does not redirect every download" }
    if (-not $Installer.Contains($KeyName) -or $Installer -match 'SetEnvironmentVariable\("Path"') { throw "the test would change the real user PATH" }

    # Stub programs that report a version and record their arguments.
    $csc = Join-Path $env:WINDIR "Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    $stubs = @{}
    foreach ($stub in @(@("new", "9.9.9", 0), @("old", "1.0.0", 0), @("broken", "9.9.9", 1))) {
        $name, $version, $code = $stub
        $cs = Join-Path $Work "$name.cs"
        Set-Content $cs "class P { static int Main(string[] a) { if (a.Length == 1 && a[0] == `"--version`") { System.Console.WriteLine(`"picgrep $version`"); return $code; } System.IO.File.AppendAllText(System.Environment.GetEnvironmentVariable(`"STUB_LOG`"), string.Join(`" `", a) + `"\n`"); return 0; } }"
        $stubs[$name] = Join-Path $Work "$name.exe"
        & $csc /nologo "/out:$($stubs[$name])" $cs
        if ($LASTEXITCODE -ne 0) { throw "csc failed" }
    }
    $OldExe = $stubs.old

    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($KeyName)
    $key.SetValue("Path", "%USERPROFILE%\tools;C:\other", "ExpandString")

    Publish-Stub $stubs.new
    $ErrorActionPreference = "Continue"
    $ProgressPreference = "Continue"
    Invoke-Installer
    Check "iex leaves the preferences of the session alone" ($ErrorActionPreference -eq "Continue" -and $ProgressPreference -eq "Continue")
    Check "iex leaves no functions behind" (-not (Get-Command Replace-FileSafe -ErrorAction SilentlyContinue))
    $ErrorActionPreference = "Stop"
    Check "fresh install" (-not $script:Problem -and (& $script:Bin --version) -eq "picgrep 9.9.9")
    Check "says that the checksum was verified" ($script:Log -contains "Verified SHA-256 checksum.")
    Check "installs the runtime library" (Test-Path (Join-Path $env:PICGREP_HOME "runtime\onnxruntime.dll"))
    Check "installs the starter packs" ((Get-StubArgs) -contains "install @bundle/starter")
    Check "suggests the invoice query without person" (-not ($script:Log -match "person text:"))
    $path = $key.GetValue("Path", "", "DoNotExpandEnvironmentNames")
    Check "adds itself to PATH and keeps variables" ($path -eq "%USERPROFILE%\tools;C:\other;$env:PICGREP_INSTALL_DIR" -and $key.GetValueKind("Path") -eq "ExpandString")
    Check "the running session finds picgrep" (($env:Path -split ";") -contains $env:PICGREP_INSTALL_DIR)
    Invoke-Installer
    Check "second run changes nothing" ([bool]($script:Log -match "already installed and up to date"))

    Publish-Stub $stubs.new
    Install-Old
    $key.SetValue("Path", "%USERPROFILE%\tools;%PICGREP_INSTALL_DIR%\", "ExpandString")
    foreach ($pack in "yolo\coco", "ocr\rapid") {
        New-Item -ItemType Directory -Force (Join-Path $env:PICGREP_HOME "packages\$pack") | Out-Null
        Set-Content (Join-Path $env:PICGREP_HOME "packages\$pack\manifest.yaml") "id: x"
    }
    Invoke-Installer
    Check "update" (-not $script:Problem -and (& $script:Bin --version) -eq "picgrep 9.9.9")
    Check "does not install present starter packs again" ($script:Log -match "Starter packs already installed" -and (Get-StubArgs).Count -eq 0)
    Check "finds itself in PATH through a variable" ($key.GetValue("Path", "", "DoNotExpandEnvironmentNames") -eq "%USERPROFILE%\tools;%PICGREP_INSTALL_DIR%\")

    Publish-Stub $stubs.new
    Install-Old
    Remove-Item (Join-Path $Release "SHA256SUMS.txt")
    Invoke-Installer
    Check "missing SHA256SUMS.txt is refused and the old binary stays" ($script:Problem -and (Test-OldOnly))

    Publish-Stub $stubs.new
    Publish-Sum ("0" * 64) "other.zip"
    Invoke-Installer
    Check "an archive without a checksum is refused" ($script:Problem -like "No SHA-256 entry*" -and -not (Test-Path $script:Bin))

    Publish-Stub $stubs.new
    Publish-Sum ("0" * 64) $Archive
    Invoke-Installer
    Check "a wrong checksum is refused" ($script:Problem -like "SHA-256 mismatch*" -and -not (Test-Path $script:Bin))

    Publish-Stub $stubs.broken
    Install-Old
    Invoke-Installer
    Check "a binary that does not start is refused and the old binary stays" ($script:Problem -like "*does not start*" -and (Test-OldOnly))

    if ($env:PICGREP_TEST_ARCHIVE) {
        Publish-Stub $stubs.new
        Copy-Item $env:PICGREP_TEST_ARCHIVE (Join-Path $Release $Archive) -Force
        Publish-Sum (Get-FileHash (Join-Path $Release $Archive)).Hash.ToLower() $Archive
        $env:PICGREP_NO_STARTER = "1"
        $env:ORT_DYLIB_PATH = $null
        Invoke-Installer
        Check "real archive" (-not $script:Problem)
        $script:Log = @(& $script:Bin doctor)
        $library = Join-Path $env:PICGREP_HOME "runtime\onnxruntime.dll"
        Check "uses the installed runtime" ($script:Log -match [regex]::Escape($library) -and $script:Log -match "ONNX Runtime init: OK")
    }

    $now = (Get-Item "HKCU:\Environment").GetValue("Path", "", "DoNotExpandEnvironmentNames")
    Check "the real user PATH did not change" ($now -ceq $RealUserPath)
} finally {
    if ($server) { Stop-Process -Id $server.Id -ErrorAction SilentlyContinue }
    if ($key) { $key.Close() }
    [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKeyTree($KeyName, $false)
    foreach ($name in $SavedEnv.Keys) { [Environment]::SetEnvironmentVariable($name, $SavedEnv[$name]) }
    Remove-Item -LiteralPath $Work -Recurse -Force -ErrorAction SilentlyContinue
}
exit $script:Failed
