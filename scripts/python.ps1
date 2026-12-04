param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)

# Reuse this project's installed CUDA packages, including after a Codex runtime update.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$venvRoot = Join-Path $projectRoot '.venv'
$pythonPath = $null
$venvConfigPath = Join-Path $venvRoot 'pyvenv.cfg'
if (Test-Path -LiteralPath $venvConfigPath) {
    $homeLine = Get-Content -LiteralPath $venvConfigPath | Where-Object { $_ -like 'home = *' } | Select-Object -First 1
    if ($homeLine) {
        $basePython = Join-Path $homeLine.Substring(7) 'python.exe'
        $venvPython = Join-Path $venvRoot 'Scripts\python.exe'
        if ((Test-Path -LiteralPath $basePython) -and (Test-Path -LiteralPath $venvPython)) {
            $pythonPath = $venvPython
        }
    }
}
if (-not $pythonPath) {
    $runtimes = Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | Sort-Object Version -Descending
    foreach ($runtime in $runtimes) {
        $candidate = Join-Path $runtime.InstallLocation 'dependencies\python\python.exe'
        if (Test-Path -LiteralPath $candidate) {
            $pythonPath = $candidate
            break
        }
    }
}
if (-not $pythonPath) {
    throw 'No usable project or Codex runtime Python was found.'
}

$previousPythonPath = $env:PYTHONPATH
$packagePath = Join-Path $venvRoot 'Lib\site-packages'
$paths = @($packagePath, $projectRoot)
if ($previousPythonPath) { $paths += $previousPythonPath }
$env:PYTHONPATH = $paths -join [IO.Path]::PathSeparator
$pythonExit = 1
Push-Location -LiteralPath $projectRoot
try {
    & $pythonPath @PythonArguments
    $pythonExit = $LASTEXITCODE
}
finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
exit $pythonExit
