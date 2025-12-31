import sys
import json
import numpy as np
import tensorflow as tf
import chess

# -------------------------------
# LOAD MODEL & MOVE MAP
# -------------------------------

MODEL_PATH = "models/policy_model.keras"
MOVE_MAP_PATH = "models/move_to_int.json"

model = tf.keras.models.load_model(MODEL_PATH)

with open(MOVE_MAP_PATH, "r") as f:
    move_to_int = json.load(f)

int_to_move = {v: k for k, v in move_to_int.items()}

# -------------------------------
# BOARD ENCODING (MUST MATCH TRAINING)
# -------------------------------

def board_to_matrix(board: chess.Board):
    """
    IMPORTANT:
    This orientation MUST match training.
    White pieces start at bottom (rank 1).
    """
    matrix = np.zeros((8, 8, 12), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row = 7 - (square // 8)     # <-- critical flip
        col = square % 8
        piece_type = piece.piece_type - 1
        color_offset = 0 if piece.color else 6
        matrix[row, col, piece_type + color_offset] = 1.0

    return matrix

# -------------------------------
# NN HELPERS
# -------------------------------

def nn_best_move(board: chess.Board):
    """
    Returns the single NN-preferred legal move
    for the side to move.
    """
    x = board_to_matrix(board).reshape(1, 8, 8, 12)
    probs = model.predict(x, verbose=0)[0]

    legal_moves = list(board.legal_moves)
    legal_uci = {m.uci(): m for m in legal_moves}

    for idx in np.argsort(probs)[::-1]:
        move_uci = int_to_move.get(idx)
        if move_uci in legal_uci:
            return legal_uci[move_uci]

    return legal_moves[0]

def nn_top_k_moves(board: chess.Board, k=5):
    """
    Returns the top-K NN-preferred legal moves
    for the side to move.
    """
    x = board_to_matrix(board).reshape(1, 8, 8, 12)
    probs = model.predict(x, verbose=0)[0]

    legal_moves = list(board.legal_moves)
    legal_uci = {m.uci(): m for m in legal_moves}

    candidates = []
    for idx in np.argsort(probs)[::-1]:
        move_uci = int_to_move.get(idx)
        if move_uci in legal_uci:
            candidates.append(legal_uci[move_uci])
            if len(candidates) == k:
                break

    return candidates

# -------------------------------
# 2-PLY NN ADVICE MOVE SELECTION
# -------------------------------

def predict_move_2ply_nn(board: chess.Board, k=5):
    """
    2-ply of NN advice:
      1. Try top-K NN moves for us
      2. Assume opponent replies with their NN-best move
      3. Pick the move where the resulting position
         still looks best according to the NN
    """

    candidates = nn_top_k_moves(board, k)
    best_move = None
    best_score = -1e9

    for my_move in candidates:
        board.push(my_move)

        # Opponent plays NN-recommended move
        opp_move = nn_best_move(board)
        board.push(opp_move)

        # Evaluate resulting position via NN confidence
        x = board_to_matrix(board).reshape(1, 8, 8, 12)
        probs = model.predict(x, verbose=0)[0]
        score = float(np.max(probs))

        board.pop()  # opponent
        board.pop()  # us

        if score > best_score:
            best_score = score
            best_move = my_move

    if best_move is None:
        return list(board.legal_moves)[0].uci()

    return best_move.uci()

# -------------------------------
# UCI PROTOCOL LOOP
# -------------------------------

def main():
    board = chess.Board()

    while True:
        line = sys.stdin.readline().strip()

        if line == "uci":
            print("id name NNChessBot")
            print("id author YourName")
            print("option name Move Overhead type spin default 10 min 0 max 5000")
            print("option name Threads type spin default 1 min 1 max 1")
            print("uciok")
            sys.stdout.flush()

        elif line == "isready":
            print("readyok")
            sys.stdout.flush()

        elif line.startswith("position"):
            parts = line.split()

            if "startpos" in parts:
                board.reset()
                idx = parts.index("startpos") + 1
            elif "fen" in parts:
                fen_idx = parts.index("fen") + 1
                fen = " ".join(parts[fen_idx:fen_idx + 6])
                board.set_fen(fen)
                idx = fen_idx + 6
            else:
                continue

            if idx < len(parts) and parts[idx] == "moves":
                for move in parts[idx + 1:]:
                    board.push_uci(move)

        elif line.startswith("go"):
            move = predict_move_2ply_nn(board, k=5)
            print(f"bestmove {move}")
            sys.stdout.flush()

        elif line == "quit":
            break

if __name__ == "__main__":
    main()
