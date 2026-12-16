#!/usr/bin/env bash
set -euo pipefail

if [[ ! "$WHEEL_FILENAME" =~ ^fbtriton-[a-zA-Z0-9._+-]+\.whl$ ||
      ! "$WHEEL_SHA256" =~ ^[0-9a-f]{64}$ || ( -n "$WHEEL_URL" && "$WHEEL_URL" != https://* ) ]]; then
  printf 'Missing or invalid wheel metadata from build.yml\n' >&2
  exit 1
fi

wheel="dist/$WHEEL_FILENAME"
if [[ -n "$WHEEL_URL" ]]; then
  mkdir -p dist
  curl --proto '=https' --fail --silent --show-error --location --retry 3 -o "$wheel" "$WHEEL_URL"
fi
printf '%s  %s\n' "$WHEEL_SHA256" "$wheel" | sha256sum --check
