#!/bin/sh
# Rebuild poster figures + PDF, then export the submission image: 40x27 in at 250 PPI = 10000x6750 px, < 15 MB.
set -e
cd "$(dirname "$0")"
../.venv/bin/python ../code/plot_poster.py > /dev/null
xelatex -interaction=nonstopmode -halt-on-error poster.tex > build.log
gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r250 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=poster.png poster.pdf
size=$(stat -f%z poster.png)
if [ "$size" -ge 15000000 ]; then
  gs -q -dNOPAUSE -dBATCH -sDEVICE=jpeg -dJPEGQ=92 -r250 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=poster.jpg poster.pdf
  echo "PNG was $size bytes (>= 15 MB); wrote poster.jpg instead: $(stat -f%z poster.jpg) bytes"
else
  echo "poster.png: $size bytes"
fi
sips -g pixelWidth -g pixelHeight -g dpiWidth poster.png | tail -3
