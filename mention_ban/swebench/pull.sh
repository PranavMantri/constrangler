#!/bin/bash
cd "$(dirname "$0")"
while read img; do docker pull -q "$img" >> pull.log 2>&1 || echo "FAIL $img" >> pull.log; done < images.txt
echo DONE >> pull.log
