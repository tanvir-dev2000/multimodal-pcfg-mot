<#
.SYNOPSIS
    One-command RTX 3070 local setup and YOLO training runner for CSE713.
.EXAMPLE
    .\run_3070.ps1
    .\run_3070.ps1 -ImagesPath "D:\Datasets\ODS_New\images" -Epochs 15
#>
param(
    [string]$ImagesPath = "",
    [int]$Epochs = 15,
    [int]$CvEpochs = 15,
    [int]$Batch = 16,
    [int]$BatchYolo12 = 12
)

$ErrorActionPreference = "Stop"

Write-Host "=== CSE713 RTX 3070 YOLO Training Setup ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv_3070")) {
    Write-Host "[1/3] Creating virtual environment .venv_3070..."
    python -m venv .venv_3070
}

$py = ".\.venv_3070\Scripts\python.exe"
$pip = ".\.venv_3070\Scripts\pip.exe"

Write-Host "[2/3] Installing PyTorch CUDA (cu124) + Ultralytics + dependencies..."
& $pip install --upgrade pip -q
& $pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 -q
& $pip install -U ultralytics kagglehub opencv-python-headless pandas matplotlib seaborn scipy pyyaml tabulate -q

Write-Host "[3/3] Starting full YOLO benchmark + 5-fold CV + Held-out Test + Eigen-CAM..." -ForegroundColor Green
$cmdArgs = @(
    "scripts/train_yolo_3070.py",
    "--splits", "kaggle_package/ods_cleaned_splits.zip",
    "--epochs", "$Epochs",
    "--cv-epochs", "$CvEpochs",
    "--batch", "$Batch",
    "--batch-yolo12", "$BatchYolo12"
)
if ($ImagesPath -ne "") {
    $cmdArgs += @("--images", $ImagesPath)
}

& $py @cmdArgs
Write-Host "=== Finished! Upload yolo_outputs/ or commit best weights + tables/figures ===" -ForegroundColor Cyan
