#!/usr/bin/env sh
# Fetches the ONNX Runtime shared library kascd loads at runtime into vendor/onnxruntime/.
# Source: the pinned PyPI wheel for this platform; its library is the plain C API build. Version
# 1.23.2 is the runtime the Python compiler embeds with (requirements.txt), so both sides compute
# the same embeddings. kascd finds the result on its own (src/discover.rs).
set -eu
VERSION=1.23.2
PYPI=https://files.pythonhosted.org/packages
DEST="$(cd "$(dirname "$0")/.." && pwd)/vendor/onnxruntime"

case "$(uname -s)-$(uname -m)" in
Linux-x86_64)
    WHEEL=fb/56/179bf90679984c85b417664c26aae4f427cba7514bd2d65c43b181b7b08b/onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
    SHA256=4ca88747e708e5c67337b0f65eed4b7d0dd70d22ac332038c9fc4635760018f7
    LIBRARY=libonnxruntime.so.$VERSION LINK=libonnxruntime.so ;;
Linux-aarch64)
    WHEEL=2e/4d/a382452b17cf70a2313153c520ea4c96ab670c996cb3a95cc5d5ac7bfdac/onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
    SHA256=8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2
    LIBRARY=libonnxruntime.so.$VERSION LINK=libonnxruntime.so ;;
Darwin-arm64)
    WHEEL=35/d6/311b1afea060015b56c742f3531168c1644650767f27ef40062569960587/onnxruntime-1.23.2-cp310-cp310-macosx_13_0_arm64.whl
    SHA256=a7730122afe186a784660f6ec5807138bf9d792fa1df76556b27307ea9ebcbe3
    LIBRARY=libonnxruntime.$VERSION.dylib LINK=libonnxruntime.dylib ;;
Darwin-x86_64)
    WHEEL=db/db/81bf3d7cecfbfed9092b6b4052e857a769d62ed90561b410014e0aae18db/onnxruntime-1.23.2-cp310-cp310-macosx_13_0_x86_64.whl
    SHA256=b28740f4ecef1738ea8f807461dd541b8287d5650b5be33bca7b474e3cbd1f36
    LIBRARY=libonnxruntime.$VERSION.dylib LINK=libonnxruntime.dylib ;;
*)
    echo "fetch_onnxruntime: no pinned ONNX Runtime $VERSION for $(uname -s) $(uname -m)." \
        "Put libonnxruntime ($VERSION) in $DEST or set ORT_DYLIB_PATH." >&2
    exit 1 ;;
esac

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}

mkdir -p "$DEST"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
curl -sSfL -o "$TMP/onnxruntime.whl" "$PYPI/$WHEEL"
ACTUAL=$(sha256_of "$TMP/onnxruntime.whl")
if [ "$ACTUAL" != "$SHA256" ]; then
    echo "fetch_onnxruntime: $(basename "$WHEEL") has sha256 $ACTUAL, expected $SHA256" >&2
    exit 1
fi
unzip -q -j -o "$TMP/onnxruntime.whl" "onnxruntime/capi/$LIBRARY" -d "$DEST"
ln -sf "$LIBRARY" "$DEST/$LINK"
echo "ONNX Runtime $VERSION -> $DEST/$LINK"
