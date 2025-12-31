#!/bin/bash

# Chess Neural Network Bot Startup Script
# Auto-checks dependencies and starts the bot

set -e  # Exit on error

echo "🤖 Starting Neural Network Chess Bot..."
echo ""

# Navigate to project directory
cd "$(dirname "$0")"

# Check if chess_nn venv exists
if [ ! -d "chess_nn/venv" ]; then
    echo "❌ Neural network venv not found at chess_nn/venv/"
    echo "   Run: cd chess_nn && python3.11 -m venv venv && ./venv/bin/pip install tensorflow-macos==2.15.0 tensorflow-metal numpy chess"
    exit 1
fi

# Check if model exists
if [ ! -f "chess_nn/models/policy_model.keras" ]; then
    echo "❌ Neural network model not found at chess_nn/models/policy_model.keras"
    exit 1
fi

if [ ! -f "chess_nn/models/move_to_int.json" ]; then
    echo "❌ Move vocabulary not found at chess_nn/models/move_to_int.json"
    exit 1
fi

echo "✅ Neural network model found"
echo "✅ Neural network venv found"

# Check if config.yml exists
if [ ! -f "config.yml" ]; then
    echo "❌ config.yml not found. Copy config.yml.default and add your token."
    exit 1
fi

echo "✅ config.yml found"

# Check if main dependencies are installed
echo ""
echo "📦 Checking dependencies..."

python3.11 -c "import yaml" 2>/dev/null || {
    echo "⚠️  Installing PyYAML..."
    pip install PyYAML
}

python3.11 -c "import chess" 2>/dev/null || {
    echo "⚠️  Installing python-chess..."
    pip install chess
}

python3.11 -c "import requests" 2>/dev/null || {
    echo "⚠️  Installing requests..."
    pip install requests
}

python3.11 -c "import backoff" 2>/dev/null || {
    echo "⚠️  Installing backoff..."
    pip install backoff
}

python3.11 -c "import rich" 2>/dev/null || {
    echo "⚠️  Installing rich..."
    pip install rich
}

echo "✅ All dependencies installed"
echo ""
echo "🚀 Starting bot..."
echo "   Press Ctrl+C to stop"
echo ""

# Run the bot
python3.11 lichess-bot.py
