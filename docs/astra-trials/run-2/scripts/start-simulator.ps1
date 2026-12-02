param(
    [string]$Config = (Join-Path $PSScriptRoot '..\config\run2.json'),
    [Parameter(Mandatory = $true)][string]$SessionDirectory,
    [string]$PreflightPython
)
$ErrorActionPreference = 'Stop'
$taskRun2Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$taskProjectRoot = (Resolve-Path -LiteralPath (Join-Path $taskRun2Root '..\..\..')).Path
$taskConfigPath = (Resolve-Path -LiteralPath $Config).Path
$taskSettings = Get-Content -LiteralPath $taskConfigPath -Raw | ConvertFrom-Json
$taskSessionPath = [IO.Path]::GetFullPath($SessionDirectory)
$taskAllowedPrefix = $taskRun2Root.TrimEnd('\') + '\'
if (-not $taskSessionPath.StartsWith($taskAllowedPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Simulator session must be inside Run 2.' }
if (Test-Path -LiteralPath $taskSessionPath) { throw 'Choose a new simulator session directory; old sessions are never reopened.' }
foreach ($taskRuntimePath in @($taskSettings.simulator.isaaclab_root, $taskSettings.simulator.isaac_sim_root, $taskSettings.simulator.python_executable)) {
    if (-not $taskRuntimePath -or -not (Test-Path -LiteralPath $taskRuntimePath)) { throw 'Bind the actual side-by-side Isaac Sim 5.1 / Isaac Lab 2.3 paths first.' }
}
$taskExisting = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*.exe' -and ($_.CommandLine -like '*src.astra_loop.simulator.isaac.worker*--mailbox*' -or $_.CommandLine -like '*isaac_worker.py*--mailbox*') })
if ($taskExisting.Count) { throw 'An existing Run 2 worker is still present. Inspect its identity and session instead of launching a duplicate.' }
$taskLaunchId = [Guid]::NewGuid().ToString('N')
$taskLaunchDirectory = Join-Path $taskRun2Root ('records\launch-' + $taskLaunchId)
New-Item -ItemType Directory -Path $taskLaunchDirectory | Out-Null
$taskPreflightPath = Join-Path $taskLaunchDirectory 'preflight.json'
$taskPreflightArgs = @{ Config = $taskConfigPath; Output = $taskPreflightPath }
if ($PreflightPython) { $taskPreflightArgs.Python = $PreflightPython }
& (Join-Path $PSScriptRoot 'preflight.ps1') @taskPreflightArgs
$taskPreflight = Get-Content -LiteralPath $taskPreflightPath -Raw | ConvertFrom-Json
if (-not $taskPreflight.scene_preparation_ready) { throw 'Source/assets/trials or the explicitly selected simulator versions are not verified. Read the saved preflight.' }
$taskArguments = '-B -m src.astra_loop.simulator.isaac.worker --config "{0}" --mailbox "{1}"' -f $taskConfigPath, $taskSessionPath
$taskProcess = Start-Process -FilePath $taskSettings.simulator.python_executable -ArgumentList $taskArguments -WorkingDirectory $taskProjectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskLaunchDirectory 'worker.stdout.log') -RedirectStandardError (Join-Path $taskLaunchDirectory 'worker.stderr.log')
$taskReceipt = @{ pid = $taskProcess.Id; config = $taskConfigPath; session_directory = $taskSessionPath; launch_directory = $taskLaunchDirectory; ready_observed = $false; qwen_started = $false }
$taskReceipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskLaunchDirectory 'launch.json') -Encoding utf8
$taskReceipt | ConvertTo-Json
