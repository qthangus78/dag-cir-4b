param(
    [int]$Queries = 128,
    [string[]]$Pipelines = @('bge', 'clipstral', 'siglip2', 'bge_clipstral'),
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$env:PYTHONIOENCODING = 'utf-8'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$pythonExe = Join-Path $repoRoot 'artifacts/cuda_env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'CUDA environment missing. See pipeline_lab/README.md.'
}
$runName = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$runOutput = Join-Path $repoRoot "outputs/pipeline_lab/$runName"
$runArgs = @('-B', '-u', 'pipeline_lab/run.py', '--queries', "$Queries", '--output-dir', $runOutput, '--pipelines') + $Pipelines
if ($Smoke) { $runArgs += '--smoke' }
& $pythonExe @runArgs
if ($LASTEXITCODE -ne 0) { throw "Some pipelines failed. Read $runOutput/status.json and *.log." }
Write-Host "Results: $runOutput/comparison.json"
