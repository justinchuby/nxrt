#!/bin/bash
# Live destructive test of the test app on a clean, disposable emulator only.
set -euo pipefail
[[ ${ANDROID_SERIAL:-} =~ ^emulator-[0-9]+$ ]] || {
    echo 'Set ANDROID_SERIAL to the disposable test emulator.' >&2
    exit 2
}
app=ai.nxrt.playground
[[ $(adb shell getprop ro.kernel.qemu) == 1 ]]
[[ $(adb shell settings get global wifi_on) == 1 ]]
[[ $(adb shell settings get global mobile_data) == 1 ]]
[[ $(adb shell cmd connectivity airplane-mode) == disabled ]]
files=$(adb shell run-as "$app" ls -a no_backup)
if grep -Eq '^(ModelLab|HubDownload-)' <<<"$files"; then
    echo "Use a clean emulator. Preserve existing models and downloads." >&2
    exit 1
fi
run=$(uuidgen)
phase() {
    adb shell am instrument -w -r -e recovery "$1" -e recoveryId "$run" \
        -e class "$app.$2" "$app.test/androidx.test.runner.AndroidJUnitRunner"
}
verify() {
    echo "$1"
    grep -q '^INSTRUMENTATION_STATUS_CODE: 0$' <<<"$1"
    grep -q '^OK (1 test)' <<<"$1"
}
# Only the first invocation should die. The next invocation checks that
# the original pin and a nonempty partial survived before retrying.
interrupted=$(phase interrupt RecoveryTest)
grep -q 'shortMsg=Process crashed' <<<"$interrupted"
resumed=$(phase resume RecoveryTest)
verify "$resumed"
grep -q '^INSTRUMENTATION_STATUS: retained=' <<<"$resumed"
restore_network() {
    adb shell svc wifi enable
    adb shell svc data enable
}
offline() {
    adb shell dumpsys connectivity | grep 'Active default network: none'
}
trap restore_network EXIT
adb shell svc wifi disable
adb shell svc data disable
for _ in {1..30}; do
    if offline; then break; fi
    sleep 1
done
offline
result=$(phase offline PlaygroundTest#recoveredSpeech)
verify "$result"
offline
files=$(adb shell run-as "$app" ls -a no_backup)
if grep -Eq '^(ModelLab|HubDownload-)' <<<"$files"; then
    echo "Recovery left installed or staged models after deletion." >&2
    exit 1
fi
