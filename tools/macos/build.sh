#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
app="${1:-$root/build/PhiraMind.app}"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
swiftc -target arm64-apple-macos13.0 -O -framework AppKit -framework WebKit -framework UniformTypeIdentifiers "$root/tools/macos/PhiraMind.swift" -o "$app/Contents/MacOS/PhiraMind"
cp "$root/tools/macos/PhiraMind.icns" "$app/Contents/Resources/PhiraMind.icns"
python3 - "$root" "$app" <<'PY'
import plistlib,sys
from pathlib import Path
repo, app = sys.argv[1:]
info = dict(CFBundleExecutable="PhiraMind", CFBundleIdentifier="com.unoxyrich.phiramind",
            CFBundleName="PhiraMind", CFBundleDisplayName="PhiraMind", CFBundlePackageType="APPL",
            CFBundleShortVersionString="1.0", CFBundleVersion="1", LSMinimumSystemVersion="13.0",
            CFBundleIconFile="PhiraMind.icns", NSDocumentsFolderUsageDescription="PhiraMind reads your local charts and model and saves gameplay recordings.",
            NSHighResolutionCapable=True, PhiraMindRepository=repo,
            NSAppTransportSecurity={"NSAllowsLocalNetworking":True},
            CFBundleDocumentTypes=[{"CFBundleTypeName":"Phira Chart","CFBundleTypeRole":"Viewer",
              "LSHandlerRank":"Alternate","CFBundleTypeExtensions":["pez"]}])
Path(app, "Contents/Info.plist").write_bytes(plistlib.dumps(info))
PY
codesign --force --sign - "$app"
echo "$app"
