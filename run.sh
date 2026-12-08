#!/usr/bin/env bash
# Thin entry point: the study's runner is reproduce.sh (DRY_RUN=1, SMOKE=1, AUDIT_EXTRAS=1, SKIP_REBUILD=1 are honoured there).
exec "$(dirname "$0")/reproduce.sh" "$@"
