#!/usr/bin/env sh
# Fetches the ONNX Runtime shared library kascd loads at runtime (ORT_DYLIB_PATH).
# Source: the pinned PyPI wheel, whose libonnxruntime.so is the plain C API library and runs on
# glibc >= 2.27. Version 1.23.2 is the runtime the Python compiler embeds with.
set -eu
VERSION=1.23.2
WHEEL=onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
URL=https://files.pythonhosted.org/packages/fb/56/179bf90679984c85b417664c26aae4f427cba7514bd2d65c43b181b7b08b/$WHEEL
SHA256=4ca88747e708e5c67337b0f65eed4b7d0dd70d22ac332038c9fc4635760018f7
DEST="$(cd "$(dirname "$0")/.." && pwd)/vendor/onnxruntime"

mkdir -p "$DEST"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -sSfL -o "$TMP/$WHEEL" "$URL"
echo "$SHA256  $TMP/$WHEEL" | sha256sum -c --quiet
unzip -q -j -o "$TMP/$WHEEL" "onnxruntime/capi/libonnxruntime.so.$VERSION" -d "$DEST"
ln -sf "libonnxruntime.so.$VERSION" "$DEST/libonnxruntime.so"
echo "ONNX Runtime $VERSION -> $DEST/libonnxruntime.so"
