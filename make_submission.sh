#!/bin/sh
# Builds the source code archive for the course submission:
# the notebook, the data, the readme, the requirements and the license.
set -e
cd "$(dirname "$0")"

NAME=EE311_energy_efficiency
OUT=EE311_source_code.zip
TMP=$(mktemp -d)

mkdir "$TMP/$NAME"
cp -R main.ipynb data README.md requirements.txt LICENSE "$TMP/$NAME/"
find "$TMP" -name .DS_Store -delete

rm -f "$OUT"
(cd "$TMP" && zip -qr - "$NAME") > "$OUT"
rm -rf "$TMP"

echo "Created $OUT"
unzip -l "$OUT"
