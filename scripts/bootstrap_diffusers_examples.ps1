$ErrorActionPreference = "Stop"

$target = Join-Path $PSScriptRoot "..\vendor\diffusers"
$tag = "v0.39.0"
if (Test-Path $target) {
    Write-Host "Diffusers examples already available at $target"
    git -C $target fetch --depth 1 origin $tag
    git -C $target checkout --detach FETCH_HEAD
} else {
    git clone --branch $tag --depth 1 https://github.com/huggingface/diffusers.git $target
    Write-Host "Downloaded Diffusers $tag examples to $target"
}

python -m pip install -e $target "huggingface-hub>=0.34,<1.0"
Write-Host "Installed the matching Diffusers source version from $target"
