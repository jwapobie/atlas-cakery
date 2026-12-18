#!/bin/sh
# Publish the web demo to the workspace fileserver (https://files.jwapobie.nya.je/atlas-cakery/).
# Copies only what the page loads, keeping the web/ + dist/ layout so relative imports work.
set -e
cd "$(dirname "$0")/.."
DEST="${1:-../filesrv/atlas-cakery}"
node tools/build-shaders.mjs >/dev/null
mkdir -p "$DEST/web" "$DEST/dist"
cp web/index.html web/bake.js web/project.js web/projectfs.js web/projectpanel.js "$DEST/web/"
cp dist/kernels.js "$DEST/dist/"
cat > "$DEST/index.html" <<'HTML'
<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=web/"><a href="web/">ATLAS Cakery demo</a>
HTML
echo "published to $DEST"
