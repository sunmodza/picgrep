<#
Runs tasks T1 to T7+ and the 1,000-image table of docs/COMPARISON.md.

The script downloads no datasets and no competitor tools. Supply them under -DataRoot:
  coco128_raw\coco128\images\train2017   COCO128 photos
  coco128_raw\coco128\labels\train2017   COCO128 YOLO labels
  coco_bench_suite\qa_invoice_120         120 photos, matches named 04_person_inv_*
  coco_bench_suite\ecommerce_120          120 photos, matches named 04_prod_sale_*
  bench_suite\playwright_120              120 screenshots, matches named 03_top_err500_*
  bench_suite\scale_1000                  1,000 different JPEGs
  vgbench_t6_sim65                        65 photos with img_000.jpg and five dup_* copies

The published numbers are the median of three runs of this script.
#>
param(
  [string]$DataRoot = (Join-Path $PSScriptRoot "data"),
  [string]$Picgrep = (Join-Path $PSScriptRoot "..\target\release\picgrep.exe"),
  [string]$Rclip = "",
  [string]$Czkawka = ""
)

$ErrorActionPreference = "Stop"

$scratch     = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataRoot)
$picgrepExe  = $Picgrep
$rclipExe    = if ($Rclip) { $Rclip } else { Join-Path $scratch "competitors\rclip\rclip-x86_64-pc-windows-msvc\rclip.exe" }
$czkawkaExe  = if ($Czkawka) { $Czkawka } else { Join-Path $scratch "competitors\windows_czkawka_cli.exe" }

$cocoImgDir  = Join-Path $scratch "coco128_raw\coco128\images\train2017"
$cocoLblDir  = Join-Path $scratch "coco128_raw\coco128\labels\train2017"
$qaDir       = Join-Path $scratch "coco_bench_suite\qa_invoice_120"
$ecDir       = Join-Path $scratch "coco_bench_suite\ecommerce_120"
$uiDir       = Join-Path $scratch "bench_suite\playwright_120"
$t6Dir       = Join-Path $scratch "vgbench_t6_sim65"
$s1000Dir    = Join-Path $scratch "bench_suite\scale_1000"
$outJson     = Join-Path $scratch "vgbench_results.json"

$missing = @(@($cocoImgDir, $cocoLblDir, $qaDir, $ecDir, $uiDir, $t6Dir, $s1000Dir) | Where-Object { -not (Test-Path $_ -PathType Container) })
$missing += @(@($picgrepExe, $rclipExe, $czkawkaExe) | Where-Object { -not (Test-Path $_ -PathType Leaf) })
if ($missing.Count -gt 0) {
  Write-Host "These datasets or tools are missing:"
  $missing | ForEach-Object { Write-Host "  $_" }
  Write-Host "Pass -DataRoot, -Picgrep, -Rclip and -Czkawka. The top of this script lists the expected folders."
  exit 1
}
$picgrepExe = (Resolve-Path $picgrepExe).Path
$rclipExe   = (Resolve-Path $rclipExe).Path
$czkawkaExe = (Resolve-Path $czkawkaExe).Path

# A separate picgrep folder, so that the packs and the cache of the user stay as they are.
$env:PICGREP_HOME = Join-Path $scratch "picgrep_home"
Write-Warning "rclip has one index per user. This script deletes it, so rclip will index your own photos again."

# The peak is read from the process handle after the exit, so that short runs are not missed.
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class PeakMemory {
  [StructLayout(LayoutKind.Sequential)]
  struct Counters {
    public uint cb; public uint faults;
    public UIntPtr peakWorkingSet, workingSet, peakPaged, paged, peakNonPaged, nonPaged, pagefile, peakPagefile;
  }
  [DllImport("psapi.dll", SetLastError = true)]
  static extern bool GetProcessMemoryInfo(IntPtr process, out Counters counters, uint size);
  public static long Of(IntPtr process) {
    Counters c;
    if (!GetProcessMemoryInfo(process, out c, (uint)Marshal.SizeOf(typeof(Counters))))
      throw new System.ComponentModel.Win32Exception();
    return (long)c.peakWorkingSet.ToUInt64();
  }
}
"@

function Run-Proc([string]$Exe, [string[]]$ArgsList, [string]$WorkDir = "") {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $Exe
  $escaped = $ArgsList | ForEach-Object {
    if ($_ -match '[\s"|&<>()]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
  }
  $psi.Arguments = ($escaped -join " ")
  if ($WorkDir -ne "") { $psi.WorkingDirectory = $WorkDir }
  $psi.UseShellExecute = $false
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.CreateNoWindow = $true

  $sw = [System.Diagnostics.Stopwatch]::StartNew()
  $p = [System.Diagnostics.Process]::Start($psi)
  $handle = $p.Handle
  $so = $p.StandardOutput.ReadToEndAsync()
  $se = $p.StandardError.ReadToEndAsync()
  $p.WaitForExit()
  $sw.Stop()
  $peak = [PeakMemory]::Of($handle)
  return [PSCustomObject]@{
    ExitCode = $p.ExitCode
    WallMs   = [math]::Round($sw.Elapsed.TotalMilliseconds, 1)
    PeakMb   = [math]::Round($peak / 1MB, 1)
    Stdout   = $so.Result
    Stderr   = $se.Result
  }
}

# A program that failed must stop the run: its empty output would count as a score of 0.
function Run-Checked([string]$Exe, [string[]]$ArgsList, [string]$WorkDir, [int[]]$Allowed) {
  $run = Run-Proc $Exe $ArgsList $WorkDir
  if ($Allowed -notcontains $run.ExitCode) {
    throw "$Exe $($ArgsList -join ' ') failed with exit code $($run.ExitCode):`n$($run.Stderr)"
  }
  return $run
}

# picgrep gives 1 when no image matches.
function Run-Picgrep([string[]]$ArgsList) { Run-Checked $picgrepExe $ArgsList "" @(0, 1) }
function Run-Rclip([string[]]$ArgsList, [string]$WorkDir) { Run-Checked $rclipExe $ArgsList $WorkDir @(0) }
# czkawka gives 11 when it finds similar images.
function Run-Czkawka([string[]]$ArgsList) { Run-Checked $czkawkaExe $ArgsList "" @(0, 11) }

function Clear-RclipDb {
  foreach ($dbDir in @((Join-Path $env:APPDATA "rclip"), (Join-Path $env:LOCALAPPDATA "rclip"))) {
    if (Test-Path $dbDir) {
      Get-ChildItem $dbDir -Filter "*.sqlite*" -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    }
  }
}

function Clear-PicgrepCache {
  # `cache clear` keeps the learned speed of each pack, which can change the order of the packs.
  # Without the whole file, every cold run is the first search after an installation.
  Get-ChildItem $env:PICGREP_HOME -Filter "cache.sqlite*" | Remove-Item -Force
}

function Ensure-OnlyYolo([string]$targetPkg) {
  $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  foreach ($p in @("yolo/coco-nano", "yolo/coco-tiny", "yolo/coco")) {
    if ($p -ne $targetPkg) { & $picgrepExe remove $p 2>$null | Out-Null }
  }
  & $picgrepExe install $targetPkg 2>$null | Out-Null
  $code = $LASTEXITCODE
  $ErrorActionPreference = $prev
  if ($code -ne 0) { throw "picgrep could not install $targetPkg" }
}

function Eval-Metrics([string[]]$PredNames, [string[]]$GtNames) {
  $gtSet = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
  foreach ($g in $GtNames) { [void]$gtSet.Add($g) }
  $predSet = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
  foreach ($p in $PredNames) { [void]$predSet.Add($p) }

  $tp = 0; $fp = 0
  foreach ($p in $predSet) {
    if ($gtSet.Contains($p)) { $tp++ } else { $fp++ }
  }
  $fn = $gtSet.Count - $tp
  $prec = if (($tp + $fp) -gt 0) { [math]::Round($tp / ($tp + $fp), 4) } else { 0.0 }
  $rec  = if (($tp + $fn) -gt 0) { [math]::Round($tp / ($tp + $fn), 4) } else { 0.0 }
  $f1   = if (($prec + $rec) -gt 0) { [math]::Round(2.0 * $prec * $rec / ($prec + $rec), 4) } else { 0.0 }
  return [ordered]@{
    gt = $gtSet.Count; pred = $predSet.Count; tp = $tp; fp = $fp; fn = $fn
    precision = $prec; recall = $rec; f1 = $f1
  }
}

function Parse-NamesFromLines([string]$txt) {
  return @($txt -split "`r?`n" | Where-Object { $_.Trim() -ne "" } | ForEach-Object { [System.IO.Path]::GetFileName($_.Trim()) })
}

function Parse-NamesFromRclipJson([string]$jsonTxt) {
  if (-not $jsonTxt -or $jsonTxt.Trim() -eq "") { return @() }
  $arr = $jsonTxt | ConvertFrom-Json
  return @($arr | ForEach-Object { [System.IO.Path]::GetFileName($_.filepath) })
}

# Build COCO128 exact ground truth sets from official human YOLO labels
$gtT1 = @(); $gtT2 = @(); $gtT2Forbidden = @(); $gtT7Wild = @(); $gtT7Sports = @()
foreach ($f in (Get-ChildItem $cocoLblDir -File | Sort-Object Name)) {
  $imgName = $f.BaseName + ".jpg"
  $cids = @(Get-Content $f.FullName | Where-Object { $_.Trim() -ne "" } | ForEach-Object { [int]($_.Trim() -split "\s+")[0] })
  $p = @($cids | Where-Object { $_ -eq 0 }).Count
  $v = @($cids | Where-Object { $_ -in @(2, 5, 7) }).Count
  $w = @($cids | Where-Object { $_ -in @(20, 21, 22, 23) }).Count
  $sp = @($cids | Where-Object { $_ -in @(30, 31, 32, 33, 34, 35, 36, 37, 38) }).Count
  if ($p -eq 2) { $gtT1 += $imgName }
  if ($p -ge 1 -and $v -eq 0) { $gtT2 += $imgName }
  if ($v -ge 1) { $gtT2Forbidden += $imgName }
  if ($w -ge 1) { $gtT7Wild += $imgName }
  if ($sp -ge 1) { $gtT7Sports += $imgName }
}

$gtT3 = @(Get-ChildItem $uiDir -File | Where-Object { $_.Name -like "03_top_err500_*" } | ForEach-Object { $_.Name })
$gtT4 = @(Get-ChildItem $qaDir -File | Where-Object { $_.Name -like "04_person_inv_*" } | ForEach-Object { $_.Name })
$gtT5 = @(Get-ChildItem $ecDir -File | Where-Object { $_.Name -like "04_prod_sale_*" } | ForEach-Object { $_.Name })
$gtT6 = @("img_000.jpg", "dup_01_rejpeg.jpg", "dup_02_resize75.jpg", "dup_03_crop6pct.jpg", "dup_04_bright.jpg", "dup_05_watermark.jpg")

$report = [ordered]@{
  generated_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK")
  tasks = [ordered]@{}
  speed_scale = [ordered]@{}
}

Write-Host "Installing the picgrep packs into $env:PICGREP_HOME (downloads them on the first run)"
foreach ($pack in @("core/quality", "core/color", "ocr/rapid", "clip/open")) {
  & $picgrepExe install $pack | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "picgrep could not install $pack" }
}
Ensure-OnlyYolo "yolo/coco"

# ==============================================================================
# T1: Exact Object Counting (`person{2}` on 128 official COCO128)
# ==============================================================================
Write-Host "`n=== T1: Exact Object Counting (GT=$($gtT1.Count)/128) ==="
Clear-PicgrepCache
$pgT1Cold = Run-Picgrep @("-r", "-l", "person{2}", $cocoImgDir)
$pgT1Warm = Run-Picgrep @("-r", "-l", "person{2}", $cocoImgDir)
$pgT1Names = Parse-NamesFromLines $pgT1Cold.Stdout
$pgT1Met = Eval-Metrics $pgT1Names $gtT1

Clear-RclipDb
$rcT1Cold = Run-Rclip @("--json", "-t", "$($gtT1.Count)", "two people") $cocoImgDir
$rcT1Warm = Run-Rclip @("--json", "-t", "$($gtT1.Count)", "two people") $cocoImgDir
$rcT1WarmN = Run-Rclip @("--json", "-n", "-t", "$($gtT1.Count)", "two people") $cocoImgDir
$rcT1Names = Parse-NamesFromRclipJson $rcT1Cold.Stdout
$rcT1Met = Eval-Metrics $rcT1Names $gtT1

Write-Host "  picgrep: F1=$($pgT1Met.f1) (P=$($pgT1Met.precision) R=$($pgT1Met.recall) TP=$($pgT1Met.tp)/$($gtT1.Count)) | Cold=$($pgT1Cold.WallMs)ms Warm=$($pgT1Warm.WallMs)ms Peak=$($pgT1Cold.PeakMb)MB"
Write-Host "  rclip  : F1=$($rcT1Met.f1) (P=$($rcT1Met.precision) R=$($rcT1Met.recall) TP=$($rcT1Met.tp)/$($gtT1.Count)) | Cold=$($rcT1Cold.WallMs)ms Warm=$($rcT1Warm.WallMs)ms Warm(-n)=$($rcT1WarmN.WallMs)ms Peak=$($rcT1Cold.PeakMb)MB"
$report.tasks.T1_counting = [ordered]@{
  gt_count = $gtT1.Count
  picgrep = [ordered]@{ metrics = $pgT1Met; cold_ms = $pgT1Cold.WallMs; warm_ms = $pgT1Warm.WallMs; peak_mb = $pgT1Cold.PeakMb }
  rclip   = [ordered]@{ metrics = $rcT1Met; cold_ms = $rcT1Cold.WallMs; warm_ms = $rcT1Warm.WallMs; warm_no_idx_ms = $rcT1WarmN.WallMs; peak_mb = $rcT1Cold.PeakMb }
}

# ==============================================================================
# T2: Strict Negation (`person -car -bus -truck` on 128 COCO128 — warm index already ready!)
# ==============================================================================
Write-Host "`n=== T2: Strict Negation (GT=$($gtT2.Count)/128, Forbidden Vehicles=$($gtT2Forbidden.Count)) ==="
$pgT2 = Run-Picgrep @("-r", "-l", "person -car -bus -truck", $cocoImgDir)
$pgT2Names = Parse-NamesFromLines $pgT2.Stdout
$pgT2Met = Eval-Metrics $pgT2Names $gtT2
$pgT2Leak = @($pgT2Names | Where-Object { $gtT2Forbidden -contains $_ }).Count

$rcT2 = Run-Rclip @("--json", "-n", "-t", "$($gtT2.Count)", "person", "-", "car", "-", "bus", "-", "truck") $cocoImgDir
$rcT2Names = Parse-NamesFromRclipJson $rcT2.Stdout
$rcT2Met = Eval-Metrics $rcT2Names $gtT2
$rcT2Leak = @($rcT2Names | Where-Object { $gtT2Forbidden -contains $_ }).Count

Write-Host "  picgrep: F1=$($pgT2Met.f1) (P=$($pgT2Met.precision) R=$($pgT2Met.recall)) | Forbidden-Vehicle Leaks=$pgT2Leak/$($gtT2Forbidden.Count) | Warm=$($pgT2.WallMs)ms"
Write-Host "  rclip  : F1=$($rcT2Met.f1) (P=$($rcT2Met.precision) R=$($rcT2Met.recall)) | Forbidden-Vehicle Leaks=$rcT2Leak/$($gtT2Forbidden.Count) | Warm(-n)=$($rcT2.WallMs)ms"
$report.tasks.T2_negation = [ordered]@{
  gt_count = $gtT2.Count; forbidden_count = $gtT2Forbidden.Count
  picgrep = [ordered]@{ metrics = $pgT2Met; forbidden_leaks = $pgT2Leak; warm_ms = $pgT2.WallMs }
  rclip   = [ordered]@{ metrics = $rcT2Met; forbidden_leaks = $rcT2Leak; warm_no_idx_ms = $rcT2.WallMs }
}

# ==============================================================================
# T7: Open-Ended Semantic Concept (Honest Test Where CLIP / rclip Shines!)
# ==============================================================================
Write-Host "`n=== T7: Open-Ended Semantic Concept (Wildlife GT=$($gtT7Wild.Count), Sports GT=$($gtT7Sports.Count)) ==="
$rcT7Wild = Run-Rclip @("--json", "-n", "-t", "$($gtT7Wild.Count)", "wild animals in nature") $cocoImgDir
$rcT7WildMet = Eval-Metrics (Parse-NamesFromRclipJson $rcT7Wild.Stdout) $gtT7Wild

$rcT7Sp = Run-Rclip @("--json", "-n", "-t", "$($gtT7Sports.Count)", "outdoor sports and recreation") $cocoImgDir
$rcT7SpMet = Eval-Metrics (Parse-NamesFromRclipJson $rcT7Sp.Stdout) $gtT7Sports

# The first picgrep query is cold: no CLIP vector is cached yet.
$pgT7Wild = Run-Picgrep @("-r", "-l", "--top", "$($gtT7Wild.Count)", 'clip:"wild animals in nature"', $cocoImgDir)
$pgT7WildWarm = Run-Picgrep @("-r", "-l", "--top", "$($gtT7Wild.Count)", 'clip:"wild animals in nature"', $cocoImgDir)
$pgT7WildMet = Eval-Metrics (Parse-NamesFromLines $pgT7Wild.Stdout) $gtT7Wild
$pgT7Sp = Run-Picgrep @("-r", "-l", "--top", "$($gtT7Sports.Count)", 'clip:"outdoor sports and recreation"', $cocoImgDir)
$pgT7SpMet = Eval-Metrics (Parse-NamesFromLines $pgT7Sp.Stdout) $gtT7Sports
$pgT7Hybrid = Run-Picgrep @("-r", "-l", "--top", "10", '-blur clip:"wild animals in nature" -person', $cocoImgDir)
$pgT7HybridNames = Parse-NamesFromLines $pgT7Hybrid.Stdout

Write-Host "  rclip  (1-phrase 'wild animals in nature')     : F1=$($rcT7WildMet.f1) (P=$($rcT7WildMet.precision) R=$($rcT7WildMet.recall)) | Warm(-n)=$($rcT7Wild.WallMs)ms"
Write-Host "  rclip  (1-phrase 'outdoor sports & recreation'): F1=$($rcT7SpMet.f1) (P=$($rcT7SpMet.precision) R=$($rcT7SpMet.recall)) | Warm(-n)=$($rcT7Sp.WallMs)ms"
Write-Host "  picgrep (clip:`"wild animals in nature`")        : F1=$($pgT7WildMet.f1) (P=$($pgT7WildMet.precision) R=$($pgT7WildMet.recall)) | Cold=$($pgT7Wild.WallMs)ms Warm=$($pgT7WildWarm.WallMs)ms"
Write-Host "  picgrep (clip:`"outdoor sports and recreation`") : F1=$($pgT7SpMet.f1) (P=$($pgT7SpMet.precision) R=$($pgT7SpMet.recall)) | Warm=$($pgT7Sp.WallMs)ms"
Write-Host "  picgrep (T7+ hybrid: CLIP, -blur, -person)       : $($pgT7HybridNames.Count) photos | Warm=$($pgT7Hybrid.WallMs)ms"
$report.tasks.T7_open_semantic = [ordered]@{
  rclip_wildlife = [ordered]@{ metrics = $rcT7WildMet; warm_no_idx_ms = $rcT7Wild.WallMs; warm_peak_mb = $rcT7Wild.PeakMb }
  rclip_sports   = [ordered]@{ metrics = $rcT7SpMet; warm_no_idx_ms = $rcT7Sp.WallMs }
  picgrep_clip_wildlife = [ordered]@{ metrics = $pgT7WildMet; cold_ms = $pgT7Wild.WallMs; warm_ms = $pgT7WildWarm.WallMs; cold_peak_mb = $pgT7Wild.PeakMb; warm_peak_mb = $pgT7WildWarm.PeakMb }
  picgrep_clip_sports   = [ordered]@{ metrics = $pgT7SpMet; warm_ms = $pgT7Sp.WallMs; warm_peak_mb = $pgT7Sp.PeakMb }
  picgrep_hybrid_top10  = [ordered]@{ files = $pgT7HybridNames; warm_ms = $pgT7Hybrid.WallMs }
}

# ==============================================================================
# T3: Spatial Anchor + OCR on Playwright 720p UI (120 PNGs, GT=24 @top Error 500)
# ==============================================================================
Write-Host "`n=== T3: Spatial Anchor + OCR UI Regression (GT=$($gtT3.Count)/120) ==="
Clear-PicgrepCache
$pgT3Cold = Run-Picgrep @("-r", "-l", "-dark text:/Error 500/ @top", $uiDir)
$pgT3Warm = Run-Picgrep @("-r", "-l", "-dark text:/Error 500/ @top", $uiDir)
$pgT3Met = Eval-Metrics (Parse-NamesFromLines $pgT3Cold.Stdout) $gtT3

Clear-RclipDb
$rcT3Cold = Run-Rclip @("--json", "-t", "$($gtT3.Count)", "light dashboard with Error 500 at the top", "-", "dark mode") $uiDir
$rcT3WarmN = Run-Rclip @("--json", "-n", "-t", "$($gtT3.Count)", "light dashboard with Error 500 at the top", "-", "dark mode") $uiDir
$rcT3Met = Eval-Metrics (Parse-NamesFromRclipJson $rcT3Cold.Stdout) $gtT3

Write-Host "  picgrep: F1=$($pgT3Met.f1) (P=$($pgT3Met.precision) R=$($pgT3Met.recall) TP=$($pgT3Met.tp)/$($gtT3.Count)) | Cold=$($pgT3Cold.WallMs)ms Warm=$($pgT3Warm.WallMs)ms"
Write-Host "  rclip  : F1=$($rcT3Met.f1) (P=$($rcT3Met.precision) R=$($rcT3Met.recall) TP=$($rcT3Met.tp)/$($gtT3.Count)) | Cold=$($rcT3Cold.WallMs)ms Warm(-n)=$($rcT3WarmN.WallMs)ms"
$report.tasks.T3_spatial_ui_ocr = [ordered]@{
  gt_count = $gtT3.Count
  picgrep = [ordered]@{ metrics = $pgT3Met; cold_ms = $pgT3Cold.WallMs; warm_ms = $pgT3Warm.WallMs }
  rclip   = [ordered]@{ metrics = $rcT3Met; cold_ms = $rcT3Cold.WallMs; warm_no_idx_ms = $rcT3WarmN.WallMs }
}

# ==============================================================================
# T4: Invoice Receipt QA (-blur person text:/INV-\d+/ on 120 photos, GT=12)
# ==============================================================================
Write-Host "`n=== T4: OCR Regex + Quality + Object QA (GT=$($gtT4.Count)/120) ==="
Clear-PicgrepCache
$pgT4SCold = Run-Picgrep @("-r", "-l", "-blur person text:/INV-\d+/", $qaDir)
$pgT4SWarm = Run-Picgrep @("-r", "-l", "-blur person text:/INV-\d+/", $qaDir)
$pgT4SMet = Eval-Metrics (Parse-NamesFromLines $pgT4SCold.Stdout) $gtT4

Ensure-OnlyYolo "yolo/coco-nano"
Clear-PicgrepCache
$pgT4NCold = Run-Picgrep @("-r", "-l", "-blur person text:/INV-\d+/", $qaDir)
$pgT4NMet = Eval-Metrics (Parse-NamesFromLines $pgT4NCold.Stdout) $gtT4
Ensure-OnlyYolo "yolo/coco"

Clear-RclipDb
$rcT4Cold = Run-Rclip @("--json", "-t", "$($gtT4.Count)", "sharp photo of a person with INV-2026 text label", "-", "blurry") $qaDir
$rcT4WarmN = Run-Rclip @("--json", "-n", "-t", "$($gtT4.Count)", "sharp photo of a person with INV-2026 text label", "-", "blurry") $qaDir
$rcT4Met = Eval-Metrics (Parse-NamesFromRclipJson $rcT4Cold.Stdout) $gtT4

Write-Host "  picgrep (S)   : F1=$($pgT4SMet.f1) (P=$($pgT4SMet.precision) R=$($pgT4SMet.recall)) | Cold=$($pgT4SCold.WallMs)ms Warm=$($pgT4SWarm.WallMs)ms"
Write-Host "  picgrep (Nano): F1=$($pgT4NMet.f1) (P=$($pgT4NMet.precision) R=$($pgT4NMet.recall)) | Cold=$($pgT4NCold.WallMs)ms"
Write-Host "  rclip         : F1=$($rcT4Met.f1) (P=$($rcT4Met.precision) R=$($rcT4Met.recall)) | Cold=$($rcT4Cold.WallMs)ms Warm(-n)=$($rcT4WarmN.WallMs)ms"
$report.tasks.T4_invoice_ocr = [ordered]@{
  gt_count = $gtT4.Count
  picgrep_s    = [ordered]@{ metrics = $pgT4SMet; cold_ms = $pgT4SCold.WallMs; warm_ms = $pgT4SWarm.WallMs }
  picgrep_nano = [ordered]@{ metrics = $pgT4NMet; cold_ms = $pgT4NCold.WallMs }
  rclip        = [ordered]@{ metrics = $rcT4Met; cold_ms = $rcT4Cold.WallMs; warm_no_idx_ms = $rcT4WarmN.WallMs }
}

# ==============================================================================
# T5: Composite Funnel (120 E-Commerce photos, GT=24)
# ==============================================================================
Write-Host "`n=== T5: Composite Quality + Object + OCR (GT=$($gtT5.Count)/120) ==="
Clear-PicgrepCache
$pgT5Cold = Run-Picgrep @("-r", "-l", "-blur -dark (bottle | cup) text:/SALE-2026/", $ecDir)
$pgT5Warm = Run-Picgrep @("-r", "-l", "-blur -dark (bottle | cup) text:/SALE-2026/", $ecDir)
$pgT5Met = Eval-Metrics (Parse-NamesFromLines $pgT5Cold.Stdout) $gtT5

Clear-RclipDb
$rcT5Cold = Run-Rclip @("--json", "-t", "$($gtT5.Count)", "sharp bright photo of bottle or cup with SALE-2026", "-", "blurry", "-", "dark") $ecDir
$rcT5WarmN = Run-Rclip @("--json", "-n", "-t", "$($gtT5.Count)", "sharp bright photo of bottle or cup with SALE-2026", "-", "blurry", "-", "dark") $ecDir
$rcT5Met = Eval-Metrics (Parse-NamesFromRclipJson $rcT5Cold.Stdout) $gtT5

Write-Host "  picgrep: F1=$($pgT5Met.f1) (P=$($pgT5Met.precision) R=$($pgT5Met.recall)) | Cold=$($pgT5Cold.WallMs)ms Warm=$($pgT5Warm.WallMs)ms"
Write-Host "  rclip  : F1=$($rcT5Met.f1) (P=$($rcT5Met.precision) R=$($rcT5Met.recall)) | Cold=$($rcT5Cold.WallMs)ms Warm(-n)=$($rcT5WarmN.WallMs)ms"
$report.tasks.T5_composite_funnel = [ordered]@{
  gt_count = $gtT5.Count
  picgrep = [ordered]@{ metrics = $pgT5Met; cold_ms = $pgT5Cold.WallMs; warm_ms = $pgT5Warm.WallMs }
  rclip   = [ordered]@{ metrics = $rcT5Met; cold_ms = $rcT5Cold.WallMs; warm_no_idx_ms = $rcT5WarmN.WallMs }
}

# ==============================================================================
# T6: Image-to-Image Similarity & Near-Duplicate Retrieval (65 images, GT=6)
# ==============================================================================
Write-Host "`n=== T6: Image-to-Image Similarity & Near-Duplicates (GT=6/65) ==="
$refFile = Join-Path $t6Dir "img_000.jpg"
$pgT6 = Run-Picgrep @("--similar", $refFile, "--top", "6", "-l", $t6Dir)
$pgT6Met = Eval-Metrics (Parse-NamesFromLines $pgT6.Stdout) $gtT6

Clear-RclipDb
$rcT6Cold = Run-Rclip @("--json", "-t", "6", "./img_000.jpg") $t6Dir
$rcT6WarmN = Run-Rclip @("--json", "-n", "-t", "6", "./img_000.jpg") $t6Dir
$rcT6Met = Eval-Metrics (Parse-NamesFromRclipJson $rcT6Cold.Stdout) $gtT6

$czOutFile = Join-Path $scratch "cz_t6.json"
if (Test-Path $czOutFile) { Remove-Item $czOutFile -Force }
$czT6 = Run-Czkawka @("image", "-d", $t6Dir, "-m", "1", "-s", "16", "-H", "-C", $czOutFile)
$czNames = @()
if (Test-Path $czOutFile) {
  $czData = Get-Content $czOutFile -Raw | ConvertFrom-Json
  # Find the cluster containing img_000.jpg
  foreach ($grp in $czData) {
    $gNames = @($grp | ForEach-Object { [System.IO.Path]::GetFileName($_.path) })
    if ($gNames -contains "img_000.jpg") { $czNames = $gNames; break }
  }
}
$czT6Met = Eval-Metrics $czNames $gtT6

Write-Host "  picgrep --similar (0 models): F1=$($pgT6Met.f1) (TP=$($pgT6Met.tp)/6) | Cold=$($pgT6.WallMs)ms Peak=$($pgT6.PeakMb)MB"
Write-Host "  rclip ./img_000.jpg (CLIP)  : F1=$($rcT6Met.f1) (TP=$($rcT6Met.tp)/6) | Cold=$($rcT6Cold.WallMs)ms Warm(-n)=$($rcT6WarmN.WallMs)ms Peak=$($rcT6Cold.PeakMb)MB"
Write-Host "  czkawka image (pHash)       : F1=$($czT6Met.f1) (TP=$($czT6Met.tp)/6) | Cold=$($czT6.WallMs)ms Peak=$($czT6.PeakMb)MB"
$report.tasks.T6_similarity = [ordered]@{
  gt_count = 6
  picgrep = [ordered]@{ metrics = $pgT6Met; cold_ms = $pgT6.WallMs; peak_mb = $pgT6.PeakMb }
  rclip   = [ordered]@{ metrics = $rcT6Met; cold_ms = $rcT6Cold.WallMs; warm_no_idx_ms = $rcT6WarmN.WallMs; peak_mb = $rcT6Cold.PeakMb }
  czkawka = [ordered]@{ metrics = $czT6Met; cold_ms = $czT6.WallMs; peak_mb = $czT6.PeakMb }
}

# ==============================================================================
# SPEED & MEMORY SCALE TEST (1,000 Unique-BLAKE3 JPEGs)
# ==============================================================================
Write-Host "`n=== SPEED & RAM: 1,000 Unique JPEGs ==="
Clear-PicgrepCache
$pg1kCold = Run-Picgrep @("-r", "-c", "-blur -dark", $s1000Dir)
$pg1kWarm = Run-Picgrep @("-r", "-c", "-blur -dark", $s1000Dir)

Clear-PicgrepCache
$pc1kCold = Run-Picgrep @("-r", "-l", "--top", "10", 'clip:"wild animals in nature"', $s1000Dir)
$pc1kWarm = Run-Picgrep @("-r", "-l", "--top", "10", 'clip:"wild animals in nature"', $s1000Dir)
$pc1kNew  = Run-Picgrep @("-r", "-l", "--top", "10", 'clip:"outdoor sports and recreation"', $s1000Dir)

Ensure-OnlyYolo "yolo/coco-nano"
Clear-PicgrepCache
$pn1kCold = Run-Picgrep @("-r", "-c", "person", $s1000Dir)
$pn1kWarm = Run-Picgrep @("-r", "-c", "person", $s1000Dir)
Ensure-OnlyYolo "yolo/coco"

Clear-RclipDb
$rc1kCold = Run-Rclip @("--json", "-t", "10", "photo") $s1000Dir
$rc1kWarm = Run-Rclip @("--json", "-t", "10", "photo") $s1000Dir
$rc1kWarmN = Run-Rclip @("--json", "-n", "-t", "10", "photo") $s1000Dir

$cz1kOut = Join-Path $scratch "cz_1k.json"
if (Test-Path $cz1kOut) { Remove-Item $cz1kOut -Force }
$cz1kCold = Run-Czkawka @("image", "-d", $s1000Dir, "-m", "1", "-s", "16", "-H", "-C", $cz1kOut)

Write-Host "  picgrep (quality, 1K): Cold=$($pg1kCold.WallMs)ms ($($pg1kCold.PeakMb)MB) | Warm=$($pg1kWarm.WallMs)ms ($($pg1kWarm.PeakMb)MB)"
Write-Host "  picgrep (CLIP, 1K)   : Cold=$($pc1kCold.WallMs)ms ($($pc1kCold.PeakMb)MB) | Warm=$($pc1kWarm.WallMs)ms | Warm(new prompt)=$($pc1kNew.WallMs)ms ($($pc1kNew.PeakMb)MB)"
Write-Host "  picgrep (Nano, 1K)   : Cold=$($pn1kCold.WallMs)ms ($($pn1kCold.PeakMb)MB) | Warm=$($pn1kWarm.WallMs)ms ($($pn1kWarm.PeakMb)MB)"
Write-Host "  rclip   (CLIP, 1K)   : Cold=$($rc1kCold.WallMs)ms ($($rc1kCold.PeakMb)MB) | Warm=$($rc1kWarm.WallMs)ms | Warm(-n)=$($rc1kWarmN.WallMs)ms ($($rc1kWarmN.PeakMb)MB)"
Write-Host "  czkawka (pHash, 1K)  : Cold=$($cz1kCold.WallMs)ms ($($cz1kCold.PeakMb)MB)"

$report.speed_scale.n1000 = [ordered]@{
  picgrep_heuristics = [ordered]@{ cold_ms = $pg1kCold.WallMs; warm_ms = $pg1kWarm.WallMs; cold_peak_mb = $pg1kCold.PeakMb; warm_peak_mb = $pg1kWarm.PeakMb }
  picgrep_clip       = [ordered]@{ cold_ms = $pc1kCold.WallMs; warm_ms = $pc1kWarm.WallMs; warm_new_prompt_ms = $pc1kNew.WallMs; cold_peak_mb = $pc1kCold.PeakMb; warm_peak_mb = $pc1kNew.PeakMb }
  picgrep_nano       = [ordered]@{ cold_ms = $pn1kCold.WallMs; warm_ms = $pn1kWarm.WallMs; cold_peak_mb = $pn1kCold.PeakMb; warm_peak_mb = $pn1kWarm.PeakMb }
  rclip_clip         = [ordered]@{ cold_ms = $rc1kCold.WallMs; warm_ms = $rc1kWarm.WallMs; warm_no_idx_ms = $rc1kWarmN.WallMs; cold_peak_mb = $rc1kCold.PeakMb; warm_peak_mb = $rc1kWarmN.PeakMb }
  czkawka_phash      = [ordered]@{ cold_ms = $cz1kCold.WallMs; cold_peak_mb = $cz1kCold.PeakMb }
}

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($outJson, ($report | ConvertTo-Json -Depth 6), $utf8NoBom)
Write-Host "`nSAVED_VGBENCH_JSON: $outJson"
