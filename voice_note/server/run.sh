#!/usr/bin/env bash

# https://stackoverflow.com/a/246128
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

mkdir -p "${SCRIPT_DIR}/../logs" "${SCRIPT_DIR}/../../workspace/conversations" "${SCRIPT_DIR}/../pi-agent"

docker compose -f "${SCRIPT_DIR}/compose.yml" up -d --build
