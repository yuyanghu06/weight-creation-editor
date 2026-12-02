param(
    [Parameter(Mandatory = $true)][string]$RunnerDirectory,
    [Parameter(Mandatory = $true)][int]$TrialId,
    [Parameter(Mandatory = $true)][string]$RunId,
    [int]$TaskId,
    [string]$RequestId,
    [Parameter(Mandatory = $true)][string]$Python
)
$ErrorActionPreference = 'Stop'
$taskRun2Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskProjectRoot = (Resolve-Path -LiteralPath (Join-Path $taskRun2Root '..\..\..')).Path
$taskPython = (Resolve-Path -LiteralPath $Python).ProviderPath
$taskRunnerPath = (Resolve-Path -LiteralPath $RunnerDirectory).ProviderPath
$taskPayload = @{ trial_id = $TrialId; run_id = $RunId }
if ($PSBoundParameters.ContainsKey('TaskId')) { $taskPayload.task_id = $TaskId }
$taskArgumentFile = [IO.Path]::GetTempFileName()
Push-Location -LiteralPath $taskProjectRoot
try {
    [IO.File]::WriteAllText($taskArgumentFile, ($taskPayload | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
    $taskArguments = @('-B', '-m', 'src.astra_loop.runner', 'request', '--runner-directory', $taskRunnerPath, '--method', 'run_trial', '--arguments-file', $taskArgumentFile)
    if ($RequestId) { $taskArguments += @('--request-id', $RequestId) }
    & $taskPython @taskArguments
    if ($LASTEXITCODE -ne 0) { throw "Run 2 Qwen trial exited $LASTEXITCODE; inspect preserved evidence before another operation." }
} finally {
    Pop-Location
    Remove-Item -LiteralPath $taskArgumentFile
}
