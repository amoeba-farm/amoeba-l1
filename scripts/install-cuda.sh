#!/usr/bin/env bash
# Unpacks NVIDIA's nvcc into one folder, so the dev VM can compile the kernels
# without a GPU, a driver or any system package. Each archive is checked
# against the hash NVIDIA published in redistrib_12.9.2.json.
#
#   tensor/scripts/install-cuda.sh [folder]     default $TENSOR_CUDA_HOME (one of the two is required)
set -euo pipefail
dest="${1:-${TENSOR_CUDA_HOME:-}}"
[ -n "$dest" ] || { echo "usage: install-cuda.sh FOLDER (or set TENSOR_CUDA_HOME)" >&2; exit 2; }
base=https://developer.download.nvidia.com/compute/cuda/redist
archives=(
  "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz 7a1a5b652e5ef85c82b721d10672fc9a2dbaab44e9bd3c65a69517bf53998c35"
  "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz 1f6ad42d4f530b24bfa35894ccf6b7209d2354f59101fd62ec4a6192a184ce99"
  "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz 8b1a5095669e94f2f9afd7715533314d418179e9452be61e2fde4c82a3e542aa"
)
[ -x "$dest/bin/nvcc" ] && { "$dest/bin/nvcc" --version | tail -1; exit 0; }
work="$(mktemp -d)"; trap 'rm -rf "$work"' EXIT
mkdir -p "$dest.partial"
for entry in "${archives[@]}"; do
  read -r path sha <<< "$entry"
  file="$work/$(basename "$path")"
  curl -fsSL "$base/$path" -o "$file"
  echo "$sha  $file" | sha256sum -c --quiet
  tar -xJf "$file" -C "$dest.partial" --strip-components=1
done
mv "$dest.partial" "$dest"
"$dest/bin/nvcc" --version | tail -1
