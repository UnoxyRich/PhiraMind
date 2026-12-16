#!/usr/bin/env bash
# Build the permission-free test activity with a fresh, disposable signing key.
set -eu
source_dir="$(cd "$(dirname "$0")" && pwd)"
target="${1:?Supply an output APK path in a scratch directory}"
mkdir -p "$(dirname "$target")"
output="$(cd "$(dirname "$target")" && pwd)/$(basename "$target")"
if [[ -e "$output" || -L "$output" ]]; then
  echo "Use a fresh APK path" >&2
  exit 1
fi
sdk="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
tools="$sdk/build-tools/35.0.0"
jar="$sdk/platforms/android-35/android.jar"
tmp="$(mktemp -d "$(dirname "$output")/check.XXXXXXXX")"
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
mkdir classes
javac --release 11 -classpath "$jar" -d classes "$source_dir/Receiver.java"
"$tools/d8" --lib "$jar" --min-api 30 --output . classes/org/phiramind/touchcheck/*.class
"$tools/aapt2" link -I "$jar" --manifest "$source_dir/AndroidManifest.xml" -o test.apk
zip -q test.apk classes.dex
"$tools/zipalign" 4 test.apk aligned.apk
export TEST_PASSWORD="$(openssl rand -hex 16)"
keytool -genkeypair -keyalg RSA -keysize 2048 -alias receipt -keystore temp.p12 \
    -storepass:env TEST_PASSWORD -validity 2 -dname CN=PhiraMind
"$tools/apksigner" sign --ks temp.p12 --ks-pass env:TEST_PASSWORD --out signed.apk aligned.apk
"$tools/apksigner" verify signed.apk
mv signed.apk "$output"
