# Research

## Run on SaladCloud

The image includes this repository and its Python dependencies. It runs
`sleep infinity` so the container stays running and can be accessed through
SaladCloud's SSH or web terminal. No SSH server or exposed SSH port is needed:
SaladCloud provides the connection to the running instance.

After deploying the image as a container group, add your SSH public key under
**SSH Keys** in the SaladCloud Portal. Once an instance is running, open it in
the Portal and use the displayed SSH command, or open its **Terminal** tab. SSH
connects as `root` and starts in `/bin/sh`.

The container's local disk is ephemeral, so copy important files elsewhere
before an instance is reallocated or recreated.

### Build the image

Build the image from this directory:

```powershell
docker build -t inrun-data-shapely:latest .
```

Push this image to a registry SaladCloud can access, then deploy it as a
container group.

## Run locally with Docker

Start the idle container:

```powershell
docker run --rm inrun-data-shapely:latest
```

To access its shell locally, override the command:

```powershell
docker run --rm -it --entrypoint /bin/sh inrun-data-shapely:latest
```

### Use an NVIDIA GPU

The Dockerfile installs a CUDA-enabled PyTorch wheel (`cu128`). For local
Docker runs, the machine needs a compatible NVIDIA driver and NVIDIA Container
Toolkit. On Windows, Docker Desktop must be configured for GPU access through
WSL2.

Start the image with GPU access passed through:

```powershell
docker run --rm --gpus all inrun-data-shapely:latest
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
