param(
    [string]$Config = (Join-Path $PSScriptRoot '..\config\run2.json'),
    [string]$Python,
    [string]$Output
)
$ErrorActionPreference = 'Stop'
$taskRun2Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskProjectRoot = (Resolve-Path -LiteralPath (Join-Path $taskRun2Root '..\..\..')).Path
if (-not $Python) { $Python = Join-Path $taskProjectRoot 'data\pretraining\speed-env\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Select an existing Python executable; this script installs nothing.' }
$taskPython = (Resolve-Path -LiteralPath $Python).ProviderPath
$taskArguments = @('-B', '-m', 'src.astra_loop.simulator.isaac.preflight', '--config', (Resolve-Path -LiteralPath $Config).Path)
if ($Output) { $taskArguments += @('--output', [IO.Path]::GetFullPath($Output)) }
Push-Location -LiteralPath $taskProjectRoot
try {
    & $taskPython @taskArguments
    if ($LASTEXITCODE -ne 0) { throw "Run 2 preflight failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
