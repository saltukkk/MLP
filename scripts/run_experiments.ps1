param(
    [string]$PythonExe = "python",
    [string]$Device = "cpu",
    [int]$Epochs = 10,
    [string]$ResultsDir = "results/experiments",
    [int]$TuneSeed = 42,
    [string]$EvalSeeds = "42,123,999"
)

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
$RunnerPath = Join-Path $ProjectRoot "experiments\run_experiments.py"

Write-Host "Running experiment pipeline..."
Write-Host "Project root: $ProjectRoot"
Write-Host "Python exe:   $PythonExe"

& $PythonExe $RunnerPath `
    --project-root $ProjectRoot `
    --python-exe $PythonExe `
    --device $Device `
    --epochs $Epochs `
    --results-dir $ResultsDir `
    --tune-seed $TuneSeed `
    --eval-seeds $EvalSeeds

if ($LASTEXITCODE -ne 0) {
    throw "Experiment pipeline failed with exit code $LASTEXITCODE"
}

Write-Host "Experiment pipeline completed."
