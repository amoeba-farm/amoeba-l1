#!/bin/bash
# Rebuild falcon-reference.so, the CPU Falcon library the key holders use to generate each validator's Falcon root
# key (before the key moves to the card) and the service uses to check Falcon signatures on the host.
#
# It is the Algorand Falcon reference at a pinned commit, built unchanged (its integer-emulation configuration as
# shipped) inside a pinned Ubuntu 24.04 image with GCC 13.3.0. That build reproduces the production library byte for
# byte; the script refuses any other result.
#
#   scripts/build-falcon-reference.sh OUTPUT.so
#
# Needs: curl, sha256sum, docker (or podman as docker).
set -euo pipefail

out=${1:?usage: build-falcon-reference.sh OUTPUT.so}
commit=19f185792c39326bebc173b2a100c2c247423be3
archive_sha256=69c20fe01baa66f0bd160508735aa709a75a3b7f570a07376f4357c5292c3847
image=ubuntu@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391   # ubuntu:24.04
compiler='gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0'
library_sha256=4728a89b110a8ea3a37d347e33c56c2d322514bccdafb14f4712ca7bdbee96c6

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
curl -sSfL -o "$work/falcon.tar.gz" "https://codeload.github.com/algorand/falcon/tar.gz/$commit"
echo "$archive_sha256  $work/falcon.tar.gz" | sha256sum -c --quiet -
tar -xzf "$work/falcon.tar.gz" -C "$work"
src="$work/falcon-$commit"

# The source is copied to /b inside the container so the build path never depends on the caller's machine.
docker run --rm -v "$src:/src:ro" -v "$work:/out" "$image" bash -euc "
  apt-get update -qq >/dev/null
  apt-get install -y -qq gcc >/dev/null
  [[ \"\$(gcc --version | head -1)\" == '$compiler' ]] || { echo \"compiler is \$(gcc --version | head -1), expected $compiler\" >&2; exit 1; }
  mkdir /b && cp /src/*.c /src/*.h /b/ && cd /b
  cc -shared -fPIC -O2 codec.c common.c deterministic512.c falcon.c fft.c fpr.c keygen.c rng.c shake.c sign.c vrfy.c \
    -o /out/falcon-reference.so"

got=$(sha256sum "$work/falcon-reference.so" | cut -d' ' -f1)
if [[ $got != "$library_sha256" ]]; then
  echo "built library is $got, expected $library_sha256" >&2
  exit 1
fi
install -m 0755 "$work/falcon-reference.so" "$out"
echo "$out: $got (matches production)"
