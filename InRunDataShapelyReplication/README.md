# Research

## Run with Docker

The image includes this repository and its notebook dependencies. The current
Dockerfile installs CPU-only PyTorch, so the image as built below will not use a
GPU.

Build the image from this directory:

```powershell
docker build -t inrun-data-shapely:latest .
```

Start JupyterLab:

```powershell
docker run --rm -p 8888:8888 inrun-data-shapely:latest
```

Open the `http://localhost:8888/lab` URL printed in the terminal. To keep notebook
changes on the host instead of only inside the container, mount this directory:

```powershell
docker run --rm -p 8888:8888 --mount "type=bind,source=${PWD},target=/workspace" inrun-data-shapely:latest
```

### Use an NVIDIA GPU

To use a GPU, build with a CUDA-enabled PyTorch wheel. In [Dockerfile](./Dockerfile), change the PyTorch index URL from
`https://download.pytorch.org/whl/cpu` to
`https://download.pytorch.org/whl/cu128`, then rebuild the image with the
commands above. The project selects CUDA automatically when PyTorch can access
the GPU.

The machine running the container needs a compatible NVIDIA driver and NVIDIA
Container Toolkit. On Windows, Docker Desktop must be configured for GPU access
through WSL2. Start the GPU-enabled image with GPU access passed through:

```powershell
docker run --rm --gpus all -p 8888:8888 inrun-data-shapely:latest
```

To check that PyTorch can see the GPU:

```powershell
docker run --rm --gpus all inrun-data-shapely:latest python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU detected')"
```

## Publish to GitHub Container Registry

The example image name below uses this repository's GitHub owner. Create a
GitHub personal access token with `write:packages` permission. Enter the token
at a masked prompt and sign in without putting it in a command argument or
committing it:

```powershell
$token = Read-Host "GitHub token" -AsSecureString
$env:GHCR_TOKEN = [System.Net.NetworkCredential]::new("", $token).Password
$env:GHCR_TOKEN | docker login ghcr.io -u GrazingGladehart --password-stdin
Remove-Item Env:GHCR_TOKEN
```

Set `GHCR_TOKEN` in the current PowerShell session to the token value, then build,
tag, and push:

```powershell
$image = "ghcr.io/grazinggladehart/inrun-data-shapely:latest"
docker build -t $image .
docker push $image
```

In the GitHub package settings, set the package visibility to **Private** if it
is not already private. On the other device, sign in with a token that has
`read:packages` permission, then pull and run the image:

```powershell
$env:GHCR_TOKEN | docker login ghcr.io -u GrazingGladehart --password-stdin
docker pull ghcr.io/grazinggladehart/inrun-data-shapely:latest
docker run --rm -p 8888:8888 ghcr.io/grazinggladehart/inrun-data-shapely:latest
```
