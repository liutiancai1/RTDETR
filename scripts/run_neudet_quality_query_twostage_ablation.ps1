param(
    [string]$PythonBin = "python",
    [string]$Gpu = "0",
    [int]$Seed = 42,
    [int]$Repeats = 1,
    [int]$Deterministic = 1,
    [string]$DatasetRoot = "../NEU-DET-COCO-811",
    [string]$TestCheckpoint = "best.pth",
    [string]$BaseOutputRoot = "output"
)

$ErrorActionPreference = "Stop"

if (($env:CONDA_DEFAULT_ENV -ne "rtdetr") -and ($PythonBin -eq "python")) {
    Write-Warning "CONDA_DEFAULT_ENV is '$($env:CONDA_DEFAULT_ENV)', expected 'rtdetr'. Activate it first, or pass -PythonBin 'conda run --no-capture-output -n rtdetr python'."
}

$pythonParts = $PythonBin -split '\s+'
$pythonExe = $pythonParts[0]
$pythonArgs = @()
if ($pythonParts.Count -gt 1) {
    $pythonArgs = $pythonParts[1..($pythonParts.Count - 1)]
}

function Invoke-LoggedCommand {
    param(
        [string[]]$Command,
        [string]$LogPath
    )

    $exe = $Command[0]
    $cmdArgs = @()
    if ($Command.Count -gt 1) {
        $cmdArgs = $Command[1..($Command.Count - 1)]
    }

    & $exe @cmdArgs 2>&1 | Tee-Object -FilePath $LogPath -Append
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $($Command -join ' ')"
    }
}

function Invoke-PythonLogged {
    param(
        [string[]]$Arguments,
        [string]$LogPath
    )

    $command = @($pythonExe) + $pythonArgs + $Arguments
    Invoke-LoggedCommand -Command $command -LogPath $LogPath
}

function Run-Experiment {
    param(
        [string]$Name,
        [string]$TrainConfig,
        [string]$TestConfig
    )

    $runRoot = Join-Path $BaseOutputRoot $Name
    if (Test-Path $runRoot) {
        throw "Refuse to overwrite existing result: $runRoot"
    }

    New-Item -ItemType Directory -Force -Path $runRoot | Out-Null

    for ($runId = 1; $runId -le $Repeats; $runId++) {
        $runName = "seed${Seed}_run${runId}"
        $runOutput = Join-Path $runRoot $runName
        $runLog = Join-Path $runOutput "train.log"
        $runTestOutput = Join-Path $runOutput "test"
        $runTestLog = Join-Path $runOutput "test.log"

        if (Test-Path $runOutput) {
            throw "Refuse to overwrite existing result: $runOutput"
        }

        New-Item -ItemType Directory -Force -Path $runOutput | Out-Null

        $trainArgs = @("tools/train.py", "-c", $TrainConfig, "--output-dir", $runOutput, "--seed", "$Seed")
        if ($Deterministic -eq 1) {
            $trainArgs += "--deterministic"
        }

        "===== ${runName} start =====" | Tee-Object -FilePath $runLog
        "CUDA_VISIBLE_DEVICES=${Gpu} PYTHONHASHSEED=${Seed} $pythonExe $($pythonArgs -join ' ') $($trainArgs -join ' ')" | Tee-Object -FilePath $runLog -Append

        $env:CUDA_VISIBLE_DEVICES = $Gpu
        $env:PYTHONHASHSEED = "$Seed"
        Invoke-PythonLogged -Arguments $trainArgs -LogPath $runLog

        $bestPath = Join-Path $runOutput $TestCheckpoint
        if (!(Test-Path $bestPath)) {
            throw "Training finished but $bestPath was not created."
        }

        "===== ${runName} done: ${runOutput} =====" | Tee-Object -FilePath $runLog -Append

        if ((Test-Path $runTestOutput) -or (Test-Path $runTestLog)) {
            throw "Refuse to overwrite existing test result: $runTestOutput or $runTestLog"
        }

        $testArgs = @(
            "tools/train.py", "-c", $TestConfig, "-r", $bestPath,
            "--test-only", "--output-dir", $runTestOutput,
            "--save-predictions", "--seed", "$Seed"
        )
        if ($Deterministic -eq 1) {
            $testArgs += "--deterministic"
        }

        "===== ${runName} test start =====" | Tee-Object -FilePath $runTestLog
        "CUDA_VISIBLE_DEVICES=${Gpu} PYTHONHASHSEED=${Seed} $pythonExe $($pythonArgs -join ' ') $($testArgs -join ' ')" | Tee-Object -FilePath $runTestLog -Append

        Invoke-PythonLogged -Arguments $testArgs -LogPath $runTestLog

        $evalPath = Join-Path $runTestOutput "eval.pth"
        if (!(Test-Path $evalPath)) {
            throw "Test finished but $evalPath was not created."
        }

        "===== ${runName} test done: ${runTestOutput} =====" | Tee-Object -FilePath $runTestLog -Append
    }

    Invoke-PythonLogged -Arguments @(
        "scripts/analyze_neudet_results.py",
        "--run-root", $runRoot,
        "--dataset-root", $DatasetRoot,
        "--output", (Join-Path $runRoot "analysis_summary.json")
    ) -LogPath (Join-Path $runRoot "analysis.log")
}

Run-Experiment `
    -Name "neudet811_quality_query_twostage_seed${Seed}_repeat" `
    -TrainConfig "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query_twostage.yml" `
    -TestConfig "configs/rtdetr/rtdetr_r18vd_6x_neudet_quality_query_twostage_test.yml"

Run-Experiment `
    -Name "neudet811_texture_p3_quality_query_twostage_seed${Seed}_repeat" `
    -TrainConfig "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query_twostage.yml" `
    -TestConfig "configs/rtdetr/rtdetr_r18vd_6x_neudet_texture_p3_quality_query_twostage_test.yml"

