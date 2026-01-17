#!/bin/bash
# =============================================================================
# Face Attendance Check - Docker Entrypoint
# =============================================================================
set -e

echo "=========================================="
echo "Face Attendance Check"
echo "=========================================="

# -----------------------------------------------------------------------------
# Environment Setup
# -----------------------------------------------------------------------------

# Override video source if VIDEO_SOURCE env var is set
if [ -n "$VIDEO_SOURCE" ]; then
    echo "Video source: $VIDEO_SOURCE"
    export VIDEO_OVERRIDE="--source $VIDEO_SOURCE"
else
    export VIDEO_OVERRIDE=""
fi

# Disable display if running headless
if [ "$DISPLAY_ENABLED" = "false" ]; then
    echo "Display: Disabled (headless mode)"
    export DISPLAY_OVERRIDE="--no-display"
else
    export DISPLAY_OVERRIDE=""
fi

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
    echo "GPU: Not available (using CPU)"
fi

# -----------------------------------------------------------------------------
# Database Check
# -----------------------------------------------------------------------------

if [ -n "$SUPABASE_URL" ] && [ -n "$SUPABASE_KEY" ]; then
    echo "Database: Supabase configured"
else
    echo "Database: Disabled (no credentials)"
fi

# -----------------------------------------------------------------------------
# Directory Setup
# -----------------------------------------------------------------------------

# Ensure data directories exist
mkdir -p /app/data /app/logs

echo "=========================================="

# -----------------------------------------------------------------------------
# Start Application
# -----------------------------------------------------------------------------

# Execute the main application with all arguments
exec python -m src.main $VIDEO_OVERRIDE $DISPLAY_OVERRIDE "$@"

