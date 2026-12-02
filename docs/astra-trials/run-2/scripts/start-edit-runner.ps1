param(
    [string]$Config = (Join-Path $PSScriptRoot '..\config\run2.json'),
    [Parameter(Mandatory = $true)][string]$SessionDirectory,
    [Parameter(Mandatory = $true)][string]$RunnerDirectory,
    [Parameter(Mandatory = $true)][string]$Python,
    [string]$ModelPath,
    [string]$ModelSha256,
    [string]$Device = 'cuda:0',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$taskRun2Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskProjectRoot = (Resolve-Path -LiteralPath (Join-Path $taskRun2Root '..\..\..')).Path
$taskConfigPath = (Resolve-Path -LiteralPath $Config).Path
$taskSettings = Get-Content -LiteralPath $taskConfigPath -Raw | ConvertFrom-Json
if ((-not $taskSettings.checkpoint -and -not $ModelPath -and -not $Resume) -or -not $taskSettings.manual_refs -or -not $taskSettings.edit_allowance.store) { throw 'Supply the checkpoint path, training manuals and approved shared allowance before starting Run 2.' }
if ($ModelSha256 -and -not $ModelPath) { throw '-ModelSha256 requires -ModelPath.' }
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw 'Select an existing Qwen Python executable.' }
$taskRunnerPath = [IO.Path]::GetFullPath($RunnerDirectory)
$taskAllowedRoots = @($taskRun2Root, (Join-Path $taskProjectRoot 'data\astra_runs'))
$taskAllowed = $taskAllowedRoots | Where-Object { $taskRunnerPath.StartsWith($_.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase) }
if (-not $taskAllowed) { throw 'Choose a runner directory under data\astra_runs or inside Run 2.' }
if ($Resume) {
    if (-not (Test-Path -LiteralPath (Join-Path $taskRunnerPath 'resume.json') -PathType Leaf)) { throw 'Select the original runner directory containing resume.json.' }
} elseif (Test-Path -LiteralPath $taskRunnerPath) {
    throw 'Choose a new runner directory, or pass -Resume for a saved run.'
}
$taskSessionPath = (Resolve-Path -LiteralPath $SessionDirectory).ProviderPath
$taskReadyPath = Join-Path $taskSessionPath 'ready.json'
if (-not (Test-Path -LiteralPath $taskReadyPath -PathType Leaf)) { throw 'Root must verify the existing simulator session before attaching Qwen.' }
$taskExisting = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*.exe' -and ($_.CommandLine -like '*src.astra_loop.runner*serve*' -or $_.CommandLine -like '*edit_runner.py*serve*') })
if ($taskExisting.Count) { throw 'A Run 2 editing process is still present; close and verify it before allocating another Qwen model.' }
$taskLaunchDirectory = Join-Path $taskRun2Root ('records\launch-edit-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $taskLaunchDirectory | Out-Null
$taskArguments = '-B -m src.astra_loop.runner serve --config "{0}" --session-directory "{1}" --runner-directory "{2}" --device "{3}"' -f $taskConfigPath, $taskSessionPath, $taskRunnerPath, $Device
if ($ModelPath) { $taskArguments += ' --model-path "{0}"' -f (Resolve-Path -LiteralPath $ModelPath).ProviderPath }
if ($ModelSha256) { $taskArguments += ' --model-sha256 "{0}"' -f $ModelSha256 }
if ($Resume) { $taskArguments += ' --resume' }
$taskProcess = Start-Process -FilePath (Resolve-Path -LiteralPath $Python).ProviderPath -ArgumentList $taskArguments -WorkingDirectory $taskProjectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskLaunchDirectory 'runner.stdout.log') -RedirectStandardError (Join-Path $taskLaunchDirectory 'runner.stderr.log')
$taskReceipt = @{ pid = $taskProcess.Id; config = $taskConfigPath; model_path = $ModelPath; simulator_session = $taskSessionPath; runner_directory = $taskRunnerPath; resume = [bool]$Resume; ready_observed = $false; simulator_started = $false }
$taskReceipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskLaunchDirectory 'launch.json') -Encoding utf8
$taskReceipt | ConvertTo-Json
