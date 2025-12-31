# Chess Neural Network UCI Engine for Lichess Bot

## Project Overview

This project implements a **chess neural network bot** that plays on Lichess using a trained policy model. The neural network was trained on historical chess games and predicts strong moves for any given position.

The bot connects to Lichess via the [lichess-bot framework](https://github.com/lichess-bot-devs/lichess-bot) and uses a custom UCI (Universal Chess Interface) engine powered by TensorFlow/Keras.

**Key Features:**
- Neural network-based move prediction
- 1-ply lookahead search for better position evaluation
- Isolated Python virtual environment for dependency management
- Compatible with TensorFlow 2.15 and Keras 2.x
- Ready to play on Lichess as a bot account

---

## Quick Start for Team Members

### Prerequisites
- Python 3.11+ installed (macOS with Homebrew recommended)
- Lichess bot account with API token
- This repository cloned locally

### Setup & Run (5 minutes)

1. **Navigate to the lichess-bot directory:**
   ```bash
   cd /path/to/lichess-bot
   ```

2. **Ensure the neural network venv exists:**
   ```bash
   cd chess_nn
   python3.11 -m venv venv
   ./venv/bin/pip install tensorflow-macos==2.15.0 tensorflow-metal numpy chess
   cd ..
   ```

3. **Configure your Lichess token in `config.yml`:**
   - Update the `token` field with your Lichess API token
   - The engine configuration should already point to `chess_nn/venv/bin/python`

4. **Install lichess-bot dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the bot:**
   ```bash
   python3.11 lichess-bot.py
   ```

6. **Your bot is now live!** It will appear online on Lichess and accept challenges based on the settings in `config.yml`.

---

## How It Works

### Architecture Overview

```
Lichess API ←→ lichess-bot.py ←→ UCI Engine (uci_engine.py) ←→ Neural Network Model
```

1. **lichess-bot.py**: Main bot framework that handles Lichess API communication
2. **uci_engine.py**: Custom UCI engine that loads the neural network and selects moves
3. **policy_model.keras**: Trained neural network (predicts move probabilities)
4. **move_to_int.json**: Move vocabulary mapping (UCI notation → model output index)

### Neural Network Architecture

The model uses a convolutional neural network (CNN) to evaluate chess positions:

**Input:** 8×8×12 tensor representing the board
- 6 channels for white pieces (pawn, knight, bishop, rook, queen, king)
- 6 channels for black pieces
- Each square is either 0 (empty) or 1 (piece present)

**Architecture:**
```
Input (8×8×12)
  ↓
Conv2D (64 filters, 3×3) + ReLU
  ↓
Conv2D (128 filters, 3×3) + ReLU
  ↓
Flatten (2048 units)
  ↓
Dense (256 units) + ReLU
  ↓
Dense (1932 units) + Softmax  ← Policy output (move probabilities)
```

**Output:** Probability distribution over 1932 possible moves

### Move Selection Strategy

The engine uses **1-ply lookahead** for better play:

1. For each legal move:
   - Make the move on the board
   - Predict opponent's best response
   - Evaluate the resulting position
   - Undo the move
2. Select the move leading to the best position evaluation

This simple search significantly improves play quality compared to single-move prediction.

---

## Repository Structure

```
chess_nn/
├── venv/                     # Isolated Python environment (TensorFlow 2.15)
├── models/
│   ├── policy_model.keras    # Trained neural network model
│   └── move_to_int.json      # Move vocabulary mapping
├── data/                     # Training data (PGN files)
├── uci_engine.py             # UCI engine implementation
├── Test.ipynb                # Training/testing notebook
└── README.md                 # This file
```

---

## Configuration (config.yml)

The bot's behavior is controlled by `../config.yml`. Key settings:

### Engine Configuration
```yaml
engine:
  protocol: "uci"
  name: "uci_engine.py"
  dir: "./chess_nn"
  working_dir: "./chess_nn"
  interpreter: "./venv/bin/python"    # Uses chess_nn's isolated environment
```

### Challenge Settings
```yaml
challenge:
  concurrency: 1              # Number of simultaneous games
  max_base: 1800              # Max game time (seconds)
  min_base: 0                 # Min game time (seconds)
  variants:
    - standard                # Only play standard chess
  time_controls:
    - bullet
    - blitz
    - rapid
  modes:
    - casual
    - rated
```

**Important:** The bot only plays standard chess. Variants like Chess960 are not supported.

---

## Technical Details

### Dependencies (in chess_nn/venv)
- `tensorflow-macos==2.15.0` - TensorFlow for macOS (Apple Silicon)
- `tensorflow-metal==1.2.0` - Metal acceleration for M1/M2 Macs
- `keras==2.15.0` - Neural network model loader
- `numpy==1.26.4` - Numerical computations
- `chess==1.11.2` - Chess game logic and UCI support

### Why an Isolated Virtual Environment?

The chess engine uses TensorFlow 2.15 with Keras 2.x (older version) because:
1. The model was trained with Keras 2.x and cannot load with Keras 3.x
2. TensorFlow-metal requires specific version compatibility
3. Isolating dependencies prevents conflicts with the main lichess-bot environment

### UCI Protocol Implementation

The engine implements these UCI commands:
- `uci` - Engine identification
- `isready` - Ready check
- `setoption` - Set engine options (safely ignored)
- `position` - Set up board position with moves
- `go` - Calculate and return best move
- `quit` - Exit engine

---

## Troubleshooting

### Bot won't start - "engine process died"
**Cause:** Virtual environment missing or corrupted dependencies

**Fix:**
```bash
cd chess_nn
rm -rf venv
python3.11 -m venv venv
./venv/bin/pip install tensorflow-macos==2.15.0 tensorflow-metal numpy chess
```

### "Import yaml could not be resolved"
**Cause:** PyYAML not installed in main environment

**Fix:**
```bash
pip install PyYAML types-PyYAML
```

### Model loading fails - "Unrecognized keyword arguments"
**Cause:** Keras version mismatch (model saved with Keras 2.x, loading with Keras 3.x)

**Fix:** Ensure you're using the chess_nn venv with TensorFlow 2.15:
```bash
cd chess_nn
./venv/bin/python uci_engine.py
# Should print UCI info without errors
```

### Bot plays slowly or times out
**Possible causes:**
1. Neural network inference is CPU-bound
2. Move Overhead setting too low in config.yml

**Fixes:**
- Increase `Move Overhead` in config.yml (currently 100ms)
- Use faster time controls (avoid bullet games)
- Consider reducing lookahead depth (modify `predict_best_move_1ply`)

### TensorFlow warnings about Metal
**Warning:** "v2.11+ optimizer runs slowly on M1/M2 Macs"

**Impact:** Minimal - this is a training-time warning, doesn't affect inference significantly

**Optional fix:** Set environment variable before running:
```bash
export TF_CPP_MIN_LOG_LEVEL=3
python3.11 lichess-bot.py
```

---

## Development & Training

### Model Training
The model was trained on historical Lichess games using supervised learning:
- **Input:** Board positions encoded as 8×8×12 tensors
- **Output:** Move probabilities (policy network)
- **Loss:** Categorical cross-entropy
- **Optimizer:** Adam

Training code is in `Test.ipynb` and uses memory-efficient batch processing.

### Improving the Bot

**Easy improvements:**
1. Increase lookahead depth (2-ply, 3-ply) - slower but stronger
2. Add position evaluation (value network) for better position scoring
3. Implement opening book for known opening lines
4. Add endgame tablebase support

**Advanced improvements:**
1. Train with reinforcement learning (self-play)
2. Implement Monte Carlo Tree Search (MCTS)
3. Use larger/deeper neural networks
4. Add auxiliary heads (value, action-value)

---

## Instructor Tristan Checklist

- [ ] Clone repository
- [ ] Install Python 3.11+
- [ ] Set up chess_nn virtual environment
- [ ] Install lichess-bot dependencies
- [ ] Get Lichess bot token from https://lichess.org/account/oauth/token
- [ ] Update `config.yml` with your token
- [ ] Run `python3.11 lichess-bot.py`
- [ ] Verify bot appears online on Lichess
- [ ] Test with a challenge (casual game recommended)
- [ ] Monitor logs in `lichess_bot_auto_logs/`

---

## Support & Resources

- **lichess-bot documentation:** https://github.com/lichess-bot-devs/lichess-bot/wiki
- **UCI protocol spec:** http://wbec-ridderkerk.nl/html/UCIProtocol.html
- **Lichess bot guidelines:** https://lichess.org/page/bot
- **Python chess library:** https://python-chess.readthedocs.io/

---

## License & Credits

This bot uses the [lichess-bot framework](https://github.com/lichess-bot-devs/lichess-bot) and the [python-chess library](https://github.com/niklasf/python-chess).

Neural network model trained on Lichess Elite game dataset.
