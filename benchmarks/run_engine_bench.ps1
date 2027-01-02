<#
Runs the tables of docs/BENCHMARKS.md: funnel scenarios, speed of each pack, cache scaling,
threshold retuning, output modes and corrupt files.

The script downloads no datasets. Supply them under -DataRoot:
  coco128_raw\coco128\images\train2017   COCO128 photos
  coco_bench_suite\qa_invoice_120         120 photos for the invoice query
  coco_bench_suite\ecommerce_120          120 product photos
  coco_bench_suite\cctv_street_120        120 street photos
  coco_bench_suite\tier_coco_60           60 photos for the speed of each pack
  bench_suite\playwright_120              120 screenshots of 1280x720
  bench_suite\scale_100, _500, _1000, _5000   different JPEGs
  bench_suite\corrupt_1020                1,000 JPEGs and 20 damaged files

Every time is the median of -Rounds runs. "Cold" means an empty picgrep cache; the files
themselves are already in the file cache of Windows.
#>
param(
  [string]$DataRoot = (Join-Path $PSScriptRoot "data"),
  [string]$Picgrep = (Join-Path $PSScriptRoot "..\target\release\picgrep.exe"),
  [int]$Rounds = 3
)

$ErrorActionPreference = "Stop"

$data    = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($DataRoot)
$cocoDir = Join-Path $data "coco128_raw\coco128\images\train2017"
$qaDir   = Join-Path $data "coco_bench_suite\qa_invoice_120"
$ecDir   = Join-Path $data "coco_bench_suite\ecommerce_120"
$cctvDir = Join-Path $data "coco_bench_suite\cctv_street_120"
$tierDir = Join-Path $data "coco_bench_suite\tier_coco_60"
$uiDir   = Join-Path $data "bench_suite\playwright_120"
$badDir  = Join-Path $data "bench_suite\corrupt_1020"
$scales  = @(100, 500, 1000, 5000)
$outJson = Join-Path $data "engine_bench_results.json"

$missing = @(@($cocoDir, $qaDir, $ecDir, $cctvDir, $tierDir, $uiDir, $badDir) + @($scales | ForEach-Object { Join-Path $data "bench_suite\scale_$_" }) | Where-Object { -not (Test-Path $_ -PathType Container) })
if (-not (Test-Path $Picgrep -PathType Leaf)) { $missing += $Picgrep }
if ($missing.Count -gt 0) {
  Write-Host "These datasets or tools are missing:"
  $missing | ForEach-Object { Write-Host "  $_" }
  exit 1
}
$exe = (Resolve-Path $Picgrep).Path

# A separate picgrep folder, so that the packs and the cache of the user stay as they are.
$env:PICGREP_HOME = Join-Path $data "picgrep_home"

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

function Invoke-Picgrep([string[]]$ArgsList) {
  $psi = New-Object System.Diagnostics.ProcessStartInfo
  $psi.FileName = $exe
  $psi.Arguments = (($ArgsList | ForEach-Object {
    if ($_ -match '[\s"|&<>()]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
  }) -join " ")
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
  # picgrep gives 1 when no image matches. Anything else must stop the run.
  if (@(0, 1) -notcontains $p.ExitCode) {
    throw "picgrep $($ArgsList -join ' ') failed with exit code $($p.ExitCode):`n$($se.Result)"
  }
  return [PSCustomObject]@{
    ExitCode = $p.ExitCode
    WallMs   = $sw.Elapsed.TotalMilliseconds
    PeakMb   = [PeakMemory]::Of($handle) / 1MB
    Stdout   = $so.Result
    Stderr   = $se.Result
  }
}

function Get-Median($Values) {
  $s = @($Values | Sort-Object)
  $n = $s.Count
  if ($n % 2) { return [math]::Round($s[($n - 1) / 2], 2) }
  return [math]::Round(($s[$n / 2 - 1] + $s[$n / 2]) / 2, 2)
}

function Clear-Cache {
  # `cache clear` keeps the learned speed of each pack, which can change the order of the packs.
  # Without the whole file, every cold run is the first search after an installation.
  Get-ChildItem $env:PICGREP_HOME -Filter "cache.sqlite*" | Remove-Item -Force
}

function Set-OnlyYolo([string]$Pack) {
  $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
  foreach ($p in @("yolo/coco-nano", "yolo/coco-tiny", "yolo/coco")) {
    if ($p -ne $Pack) { & $exe remove $p 2>$null | Out-Null }
  }
  & $exe install $Pack 2>$null | Out-Null
  $code = $LASTEXITCODE
  $ErrorActionPreference = $prev
  if ($code -ne 0) { throw "picgrep could not install $Pack" }
}

# Runs one command -Rounds times. -Cold empties the cache before every run.
function Measure-Query([string[]]$ArgsList, [switch]$Cold) {
  $runs = @()
  for ($k = 0; $k -lt $Rounds; $k++) {
    if ($Cold) { Clear-Cache }
    $runs += Invoke-Picgrep $ArgsList
  }
  $last = $runs[-1]
  $engine = @($runs | ForEach-Object { if ($_.Stderr -match "elapsed:\s+(\d+)\s*ms") { [int]$Matches[1] } })
  return [ordered]@{
    wall_ms   = Get-Median ($runs | ForEach-Object { $_.WallMs })
    runs_ms   = @($runs | ForEach-Object { [math]::Round($_.WallMs, 1) })
    engine_ms = if ($engine.Count) { Get-Median $engine } else { $null }
    peak_mb   = [math]::Round(($runs | Measure-Object PeakMb -Maximum).Maximum, 1)
    stdout    = $last.Stdout.Trim()
    stderr    = $last.Stderr
    exit_code = $last.ExitCode
  }
}

function Get-Summary($M) {
  $r = [ordered]@{ wall_ms = $M.wall_ms; runs_ms = $M.runs_ms; engine_ms = $M.engine_ms; peak_mb = $M.peak_mb }
  if ($M.stdout -match '^\d+$') { $r.matched = [int]$M.stdout }
  if ($M.stderr -match "short-circuited:\s+(\d+)") { $r.short_circuited = [int]$Matches[1] }
  if ($M.stderr -match "cache:\s+(\d+)\s+hits\s*/\s*(\d+)\s+misses") { $r.cache_hits = [int]$Matches[1]; $r.cache_misses = [int]$Matches[2] }
  if ($M.stderr -match "corrupt skipped:\s+(\d+)") { $r.corrupt_skipped = [int]$Matches[1] }
  if ($M.stderr -match "scanned:\s+(\d+)") { $r.scanned = [int]$Matches[1] }
  $r.detector_calls = ([regex]::Matches($M.stderr, "inferred:.*yolo/")).Count
  $r.ocr_calls = ([regex]::Matches($M.stderr, "inferred:.*ocr/rapid")).Count
  return $r
}

$report = [ordered]@{
  generated_at = (Get-Date).ToString("yyyy-MM-ddTHH:mm:ssK")
  picgrep      = (& $exe --version)
  rounds       = $Rounds
}

Write-Host "Installing the packs into $env:PICGREP_HOME (downloads them on the first run)"
foreach ($pack in @("core/quality", "core/color", "ocr/rapid")) {
  & $exe install $pack | Out-Null
  if ($LASTEXITCODE -ne 0) { throw "picgrep could not install $pack" }
}

# Read every file once, so that no run pays for the disk.
Get-ChildItem $data -Recurse -File -Include *.jpg, *.png | ForEach-Object { [void][System.IO.File]::ReadAllBytes($_.FullName) }

Write-Host "`n=== Speed of each pack (60 photos, --no-cache) ==="
$report.tiers = [ordered]@{}
foreach ($t in @(
  @("core/quality", "-blur", "yolo/coco"), @("core/color", "red", "yolo/coco"),
  @("yolo/coco-nano", "person", "yolo/coco-nano"), @("yolo/coco-tiny", "person", "yolo/coco-tiny"),
  @("yolo/coco", "person", "yolo/coco"), @("ocr/rapid", "text:/[A-Z]/", "yolo/coco"))) {
  Set-OnlyYolo $t[2]
  $m = Get-Summary (Measure-Query @("-r", "-c", "--no-cache", $t[1], $tierDir))
  $report.tiers[$t[0]] = $m
  Write-Host ("  {0,-15} {1,8:n1} ms  {2,7:n2} ms/img  {3,6:n1} MB" -f $t[0], $m.wall_ms, ($m.wall_ms / 60), $m.peak_mb)
}
Set-OnlyYolo "yolo/coco"

Write-Host "`n=== Funnel scenarios ==="
$near = "(person near car | person near bus | person near truck)"
$report.scenarios = [ordered]@{}
foreach ($s in @(
  @{ id = "invoice";    dir = $qaDir;   q = '-blur person text:/INV-\d+/';                     naive = @("person", 'text:/INV-\d+/');         nano = $true },
  @{ id = "ecommerce";  dir = $ecDir;   q = 'blur | (-dark (bottle | cup) text:/SALE-2026/)'; naive = @("bottle | cup", "text:/SALE-2026/"); nano = $false },
  @{ id = "cctv";       dir = $cctvDir; q = "-blur -dark $near";                                naive = @($near);                              nano = $true },
  @{ id = "playwright"; dir = $uiDir;   q = "-dark text:/Error 500/ @top";                      naive = @("text:/Error 500/");                 nano = $false })) {
  $naive = 0.0
  foreach ($nq in $s.naive) { $naive += (Measure-Query @("-r", "-c", "--no-cache", $nq, $s.dir)).wall_ms }
  $cold = Get-Summary (Measure-Query @("-r", "-c", "--explain", $s.q, $s.dir) -Cold)
  $warmEngine = Get-Summary (Measure-Query @("-r", "-c", "--explain", $s.q, $s.dir))
  $warm = Get-Summary (Measure-Query @("-r", "-c", $s.q, $s.dir))
  $nano = $null
  if ($s.nano) {
    Set-OnlyYolo "yolo/coco-nano"
    $nano = Get-Summary (Measure-Query @("-r", "-c", "--explain", $s.q, $s.dir) -Cold)
    Set-OnlyYolo "yolo/coco"
  }
  $report.scenarios[$s.id] = [ordered]@{
    query = $s.q; naive_ms = $naive; cold = $cold; nano_cold = $nano
    warm_engine_ms = $warmEngine.engine_ms; warm = $warm
  }
  Write-Host ("  {0,-11} naive {1,8:n0} ms | funnel {2,8:n0} ms ({3:n2}x) | nano {4} ms | warm {5:n1} ms (engine {6}) | matched {7} | detector {8} ocr {9} short-circuited {10}" -f `
    $s.id, $naive, $cold.wall_ms, ($naive / $cold.wall_ms), $nano.wall_ms, $warm.wall_ms, $warmEngine.engine_ms, $cold.matched, $cold.detector_calls, $cold.ocr_calls, $cold.short_circuited)
}
$s1000 = Join-Path $data "bench_suite\scale_1000"
$report.heuristics_1000 = [ordered]@{
  query = "-blur -dark red"
  cold  = Get-Summary (Measure-Query @("-r", "-c", "-blur -dark red", $s1000) -Cold)
  warm  = Get-Summary (Measure-Query @("-r", "-c", "-blur -dark red", $s1000))
}
Write-Host ("  heuristics  cold {0:n1} ms ({1} MB) | warm {2:n1} ms" -f $report.heuristics_1000.cold.wall_ms, $report.heuristics_1000.cold.peak_mb, $report.heuristics_1000.warm.wall_ms)

Write-Host "`n=== Cache scaling (-blur -dark) ==="
$report.scaling = [ordered]@{}
foreach ($n in $scales) {
  $dir = Join-Path $data "bench_suite\scale_$n"
  $cold = Get-Summary (Measure-Query @("-r", "-c", "-blur -dark", $dir) -Cold)
  $engine = (Measure-Query @("-r", "-c", "--explain", "-blur -dark", $dir)).engine_ms
  $warm = Get-Summary (Measure-Query @("-r", "-c", "-blur -dark", $dir))
  $report.scaling["$n"] = [ordered]@{ cold = $cold; warm_engine_ms = $engine; warm = $warm }
  Write-Host ("  {0,5}: cold {1,7:n1} ms ({2} MB) | warm engine {3} ms | warm {4,6:n1} ms ({5} MB)" -f $n, $cold.wall_ms, $cold.peak_mb, $engine, $warm.wall_ms, $warm.peak_mb)
}

Write-Host "`n=== Output modes (1,000 cached images) ==="
Clear-Cache
[void](Invoke-Picgrep @("-r", "-c", "-blur -dark", $s1000))
$sheet = Join-Path $data "sheet.jpg"
$report.modes = [ordered]@{}
foreach ($m in @(
  @{ n = "early_exit"; a = @("-r", "-l", "--limit", "5", "-blur -dark", $s1000) },
  @{ n = "count";      a = @("-r", "-c", "-blur -dark", $s1000) },
  @{ n = "paths";      a = @("-r", "-l", "-blur -dark", $s1000) },
  @{ n = "jsonl";      a = @("-r", "--jsonl", "-blur -dark", $s1000) },
  @{ n = "sheet";      a = @("-r", "--limit", "12", "--contact-sheet", $sheet, "-blur -dark", $s1000) })) {
  $x = Measure-Query $m.a
  $report.modes[$m.n] = [ordered]@{ wall_ms = $x.wall_ms; runs_ms = $x.runs_ms }
  Write-Host ("  {0,-11} {1,6:n1} ms" -f $m.n, $x.wall_ms)
}

Write-Host "`n=== Retuning on COCO128 ==="
$report.coco128_cold = Get-Summary (Measure-Query @("-r", "-c", "--explain", "person{2} -car", $cocoDir) -Cold)
Write-Host ("  cold {0:n0} ms" -f $report.coco128_cold.wall_ms)
$report.retuning = [ordered]@{}
foreach ($q in @("person~0.8", "person~0.5", "person~0.25", "person{2} -car", "car | bus | truck")) {
  $e = Get-Summary (Measure-Query @("-r", "-c", "--explain", $q, $cocoDir))
  $w = Measure-Query @("-r", "-c", $q, $cocoDir)
  $report.retuning[$q] = [ordered]@{ matched = $e.matched; cache_hits = $e.cache_hits; cache_misses = $e.cache_misses; engine_ms = $e.engine_ms; wall_ms = $w.wall_ms }
  Write-Host ("  {0,-18} matched {1,3} | cache {2}/{3} | engine {4} ms | wall {5:n1} ms" -f $q, $e.matched, $e.cache_hits, $e.cache_misses, $e.engine_ms, $w.wall_ms)
}

Write-Host "`n=== Corrupt files ==="
$bad = Measure-Query @("-r", "-c", "--no-cache", "--explain", "-blur -dark", $badDir)
$report.corrupt = Get-Summary $bad
$report.corrupt.exit_code = $bad.exit_code
Write-Host ("  scanned {0} | matched {1} | skipped {2} | exit {3} | {4:n1} ms" -f $report.corrupt.scanned, $report.corrupt.matched, $report.corrupt.corrupt_skipped, $bad.exit_code, $bad.wall_ms)

[System.IO.File]::WriteAllText($outJson, ($report | ConvertTo-Json -Depth 6), (New-Object System.Text.UTF8Encoding($false)))
Write-Host "`nSaved $outJson"
