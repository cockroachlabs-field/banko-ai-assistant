#!/bin/bash
set -e

echo "🏦 Banko AI Assistant - Starting..."
echo "========================================="
echo ""

# Docker Compose already handles:
# - Waiting for CockroachDB to be healthy
# - Running cockroach-init to enable vector index feature
# So we just start the application directly

# Gunicorn's multi-worker mode requires a stable SECRET_KEY, and the app
# refuses to invent one per worker (sessions would break across workers).
# Generating it here satisfies that: one key, all workers, this container
# run. A bare docker run works; sessions still reset when the container
# restarts, so set SECRET_KEY explicitly for stable demo sessions.
if [ -z "${SECRET_KEY:-}" ]; then
    export SECRET_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
    echo "ℹ️  SECRET_KEY not provided; generated one for this container run."
    echo "   Sessions reset on container restart. Set -e SECRET_KEY=... to keep them."
    echo ""
fi

# A setting the app cannot start without (no GOOGLE_PROJECT_ID for
# AI_SERVICE=gemini, no AWS credentials for aws) is said here, in one line.
# Left to gunicorn it comes as a worker's traceback with the reason at its
# end. Only before the app itself: any other command is run as given.
case "$*" in
    *gunicorn*)
        banko-ai config > /dev/null || exit 1
        ;;
esac

echo "🚀 Starting Banko AI Assistant..."
echo ""

# Execute the main command (passed as arguments to this script)
exec "$@"
