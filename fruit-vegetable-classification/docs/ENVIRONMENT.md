# Environment

Recommended Python: 3.11 (64-bit). Dependencies are a pinned, contemporary reconstruction from the source imports; the original experiment environment was not supplied. CPU and NVIDIA CUDA are supported by the original device-selection logic. Choose a matching PyTorch wheel from https://pytorch.org/get-started/locally/ for your platform. For CUDA, install compatible torch/torchvision wheels first, then install the other dependencies using the requirements file. The pins represent the available review environment, not a claim about the original training versions.

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/macOS:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Only load model checkpoints you trust. Original checkpoints are PyTorch pickle-based files. Use a separate virtual environment for each project.
