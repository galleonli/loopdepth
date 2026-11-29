#!/bin/bash
set -euo pipefail
test "$(id -u)" = 0
test -n "${JUDGE_ROOT:?set the directory for the isolated judge}"
dst=$(realpath -m "$JUDGE_ROOT")
test "$dst" != / && test "$dst" != "$HOME" || exit 1
if test -f "$dst/.ready"; then exit 0; fi
mkdir -p "$dst"
test -z "$(ls -A "$dst")" || exit 1
mkdir -p "$dst/usr/lib/python3.12" "$dst/lib/x86_64-linux-gnu"
cp -al /usr/lib/python3.12/. "$dst/usr/lib/python3.12/"
# These are the system math, compression and crypto dependencies of stdlib extensions.
ldd /usr/lib/python3.12/lib-dynload/*.so | awk '$2=="=>" && $3 ~ /^\// {print $3}' | sort -u | while read -r lib; do
    cp -L --update=none "$lib" "$dst/lib/x86_64-linux-gnu/$(basename "$lib")"
done
cp -a /usr/lib/python3/dist-packages/sortedcontainers "$dst/usr/lib/python3.12/"
chmod 755 "$dst"
touch "$dst/.ready"
