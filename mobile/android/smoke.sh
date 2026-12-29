#!/usr/bin/env bash
# Host check, independent of the Android build. Uses the same native archive as mobile/native/smoke.sh.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${JAVA_HOME:?Set JAVA_HOME to a JDK with JNI headers}"
include="${JNI_INCLUDE:-$JAVA_HOME/include}"
out="${CARGO_TARGET_DIR:-target}/debug"
archive="$out/libnxrt_capi.a"
if [[ ! -f "$archive" ]]; then
    echo "Run mobile/native/smoke.sh to build $archive first" >&2
    exit 1
fi
case "$(uname -s)" in
    Darwin) os=darwin; ext=dylib; libs=(-framework Accelerate -liconv) ;;
    Linux) os=linux; ext=so; libs=(-lpthread -ldl -lm) ;;
    *) echo "Use a Linux or macOS host" >&2; exit 2 ;;
esac
"${CXX:-c++}" -DNXRT_HUB=1 -std=c++17 -Wall -Wextra -Werror -shared -fPIC -I"$include" -I"$include/$os" \
    -Icrates/nxrt-capi/include mobile/android/src/main/cpp/session.cpp "$archive" \
    "${libs[@]}" -o "$out/libnxrt_jni.$ext"
kotlinc mobile/android/src/{main,check}/kotlin/ai/nxrt/*.kt -include-runtime -d "$out/nxrt-android-smoke.jar"
"$JAVA_HOME/bin/java" -Xcheck:jni -Djava.library.path="$out" -jar "$out/nxrt-android-smoke.jar" \
    mobile/native/relu.onnx.textproto
