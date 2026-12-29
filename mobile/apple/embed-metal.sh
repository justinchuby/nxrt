#!/bin/bash
# Run after Playground resources and before app signing.
set -euo pipefail
dest="${TARGET_BUILD_DIR:?}/${FRAMEWORKS_FOLDER_PATH:?}"
[[ "$dest" == */Playground.app/Frameworks ]] || exit 1
for name in NXRTDrift NXRTMetal; do
    framework="$dest/$name.framework"
    # Switching the flag off must also work with an incremental build.
    rm -rf "$framework"
    if [[ ${NXRT_DRIFT_METAL:-NO} == YES ]]; then
        ditto "$SRCROOT/../Artifacts/metal/$PLATFORM_NAME/$name.framework" "$framework"
        if [[ ${CODE_SIGNING_ALLOWED:-YES} != NO ]]; then
            codesign --force --sign "${EXPANDED_CODE_SIGN_IDENTITY:--}" "$framework"
        fi
    fi
done
