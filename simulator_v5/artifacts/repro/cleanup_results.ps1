# Wipe simulator_v5/result after everything reusable has been moved out.
# Default is dry-run; nothing is deleted unless -Execute is passed.
#
#   powershell -NoProfile -File temp\cleanup_results.ps1
#   powershell -NoProfile -File temp\cleanup_results.ps1 -Execute
#
# What now lives outside result/ (so result/ is disposable):
#   simulator_v5/checkpoints_pointwise/  deployment weights (seed777/778/779)
#   simulator_v5/checkpoints_ddqn/       DDQN baseline (latest.pt) + curves
#   simulator_v5/artifacts/figs/         7 report figures (png + pdf)
#   simulator_v5/artifacts/logs/         convergence + ablation jsonl
#   simulator_v5/artifacts/data/         matrix_sweep / probe csv
#   docs/FlexPD_v5_full_report.html      the report itself

param([switch]$Execute)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '..\..\result'
if (-not (Test-Path $root)) { Write-Output "nothing to do: $root does not exist"; return }

$dirs  = Get-ChildItem $root -Directory
$files = Get-ChildItem $root -File
$totalMB = [math]::Round(
    ((Get-ChildItem $root -Recurse -File | Measure-Object Length -Sum).Sum) / 1MB, 1)

Write-Output ("result/: {0} dirs, {1} root files, {2} MB" -f $dirs.Count, $files.Count, $totalMB)

if (-not $Execute) {
    Write-Output "dry-run only. add -Execute to delete result/ contents."
    return
}

foreach ($d in $dirs)  { Remove-Item -LiteralPath $d.FullName -Recurse -Force }
foreach ($f in $files) { Remove-Item -LiteralPath $f.FullName -Force }
Write-Output ("cleared result/, reclaimed about {0} MB" -f $totalMB)
