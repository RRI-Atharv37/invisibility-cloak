# Builds one environment per tracker under bench/envs/<name>/. EdgeTAM and SAM 2 both install a
# top-level package called `sam2`, so they cannot share one. Safe to run again.

$ErrorActionPreference = "Stop"

$TorchIndex = "https://download.pytorch.org/whl/cu132"  # the RTX 50 series needs CUDA >= 12.8
$TorchPackages = @("torch==2.15.0+cu132", "torchvision==0.29.1+cu132")
$CommonPackages = @(
    "numpy==2.5.5", "opencv-contrib-python==5.1.0.95", "hydra-core==1.3.8", "iopath==0.1.10",
    "pillow==13.0.0", "tqdm==4.70.1", "setuptools==84.2.1"
)

$Candidates = @(
    @{
        Name = "edgetam"
        Repo = "https://github.com/facebookresearch/EdgeTAM"
        Commit = "7711e012a30a2402c4eaab637bdb00a521302c91"
        Checkpoint = $null  # committed to the repository
        # timm 1.0.15 cannot import huggingface-hub 1.x or later, and EdgeTAM's backbone loads through it.
        Packages = @("timm==1.0.15", "huggingface-hub==0.36.2")
    },
    @{
        Name = "efficienttam_s"
        Repo = "https://github.com/yformer/EfficientTAM"
        Commit = "abcd061ebd3cc6e7527d152d75b890126aaa53f6"
        Checkpoint = "https://huggingface.co/yunyangx/efficient-track-anything/resolve/main/efficienttam_s.pt"
        Packages = @()
    },
    @{
        Name = "sam21_tiny"
        Repo = "https://github.com/facebookresearch/sam2"
        Commit = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
        Checkpoint = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"
        Packages = @()
    }
)

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program $($Arguments -join ' ') exited with $LASTEXITCODE" }
}

$EnvRoot = Join-Path $PSScriptRoot "envs"
# Kept beside the environments: the torch wheels are several GB, and a cache on the same drive
# lets uv hard-link them into all three.
$env:UV_CACHE_DIR = Join-Path $EnvRoot ".uv-cache"
# The CUDA extensions only fill small holes in masks, and building them needs a matching nvcc.
$env:SAM2_BUILD_CUDA = "0"
$env:Efficient_Track_Anything_BUILD_CUDA = "0"

foreach ($candidate in $Candidates) {
    $name = $candidate.Name
    $dir = Join-Path $EnvRoot $name
    $src = Join-Path $dir "src"
    $python = Join-Path $dir ".venv\Scripts\python.exe"
    Write-Host "== $name"

    if (-not (Test-Path $python)) {
        Invoke-Checked uv @("venv", (Join-Path $dir ".venv"), "--python", "3.12")
    }
    Invoke-Checked uv (@("pip", "install", "--python", $python, "--index-url", $TorchIndex) + $TorchPackages)
    Invoke-Checked uv (@("pip", "install", "--python", $python) + $CommonPackages + $candidate.Packages)

    if (-not (Test-Path (Join-Path $src ".git"))) {
        Invoke-Checked git @("clone", "--quiet", $candidate.Repo, $src)
    }
    Invoke-Checked git @("-C", $src, "checkout", "--quiet", $candidate.Commit)

    # --no-deps: EfficientTAM's setup.py also pins its web demo (gradio, moviepy, a second OpenCV).
    # --no-build-isolation: otherwise the build downloads another torch just to read setup.py.
    Invoke-Checked uv @("pip", "install", "--python", $python, "--no-deps", "--no-build-isolation", "-e", $src)

    if ($candidate.Checkpoint) {
        $ckpt = Join-Path $dir "ckpt\$(Split-Path $candidate.Checkpoint -Leaf)"
        if (-not (Test-Path $ckpt)) {
            New-Item -ItemType Directory -Force (Split-Path $ckpt) | Out-Null
            Invoke-Checked curl.exe @("-L", "--fail", "-o", "$ckpt.part", $candidate.Checkpoint)
            Move-Item "$ckpt.part" $ckpt
        }
    } else {
        $ckpt = Join-Path $dir "ckpt\edgetam.pt"
        if (-not (Test-Path $ckpt)) {
            New-Item -ItemType Directory -Force (Split-Path $ckpt) | Out-Null
            Copy-Item (Join-Path $src "checkpoints\edgetam.pt") $ckpt
        }
    }

    Invoke-Checked $python @("-c", "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_capability())")
}
