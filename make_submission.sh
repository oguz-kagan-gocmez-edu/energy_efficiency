#!/bin/sh
# Builds the source code archive for the course submission:
# the notebook, the data, the readme, the requirements and the license.
set -eu
cd "$(dirname "$0")"

command -v zip >/dev/null || { echo "zip is not installed" >&2; exit 1; }

NAME=EE311_energy_efficiency
OUT=EE311_source_code.zip
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT  # remove the temporary folder even if a step fails

mkdir "$TMP/$NAME"
cp -R main.ipynb data README.md requirements.txt LICENSE "$TMP/$NAME/"
find "$TMP" -name .DS_Store -delete

rm -f "$OUT"
(cd "$TMP" && zip -qr - "$NAME") > "$OUT"

echo "Created $OUT"
unzip -l "$OUT"
