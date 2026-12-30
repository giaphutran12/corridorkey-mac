#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
mkdir -p build
# Refuse to overwrite a successful app bundle; versioned output directory.
target="$root/build/CorridorKey Mac.app"
if [ -e "$target" ]; then echo "App already exists: $target; choose a fresh build directory or move your own previous build." >&2; exit 1; fi
stage="$(mktemp -d "$root/build/.compile.XXXXXX")"
mkdir -p "$stage/cache" "$stage/app/Contents/MacOS" "$stage/app/Contents/Resources"
SDK="$(xcrun --sdk macosx --show-sdk-path)"
for arch in arm64 x86_64; do
  swiftc -swift-version 5 -parse-as-library -O -sdk "$SDK" -module-cache-path "$stage/cache" \
    -target "$arch-apple-macosx12.0" macapp/CorridorKeyMac.swift -o "$stage/$arch"
done
lipo -create "$stage/arm64" "$stage/x86_64" -output "$stage/app/Contents/MacOS/CorridorKeyMac"
cp ckmac.py fast_path.py setup_mac.sh setup_runtime.py patch_backend.py LICENSE "$stage/app/Contents/Resources/"
mkdir -p "$stage/app/Contents/Resources/docs"
cp docs/requirements-m5.lock docs/requirements-mlx.lock docs/SOURCES.md "$stage/app/Contents/Resources/docs/"
cat > "$stage/app/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>CorridorKey Mac</string>
<key>CFBundleDisplayName</key><string>CorridorKey Mac</string>
<key>CFBundleIdentifier</key><string>local.corridorkey.mac.workflow</string>
<key>CFBundleExecutable</key><string>CorridorKeyMac</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.1.2</string>
<key>CFBundleVersion</key><string>3</string>
<key>LSMinimumSystemVersion</key><string>12.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSHumanReadableCopyright</key><string>Independent local workflow; CorridorKey model by Corridor Digital, Zachary Harris and Niko Pueringer.</string>
</dict></plist>
EOF
plutil -lint "$stage/app/Contents/Info.plist"
codesign --force --sign - "$stage/app"
codesign --verify --strict "$stage/app"
lipo -archs "$stage/app/Contents/MacOS/CorridorKeyMac"
mv "$stage/app" "$target"
printf 'Built %s\n' "$target"
