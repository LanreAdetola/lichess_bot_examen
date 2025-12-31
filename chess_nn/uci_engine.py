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
    matrix = np.zeros((8, 8, 12), dtype=np.float32)

    for square, piece in board.piece_map().items():
        row = 7 - (square // 8)
        col = square % 8
        piece_type = piece.piece_type - 1
        color_offset = 0 if piece.color else 6
        matrix[row, col, piece_type + color_offset] = 1.0

    return matrix


# -------------------------------
# NN MOVE SELECTION
# -------------------------------

def predict_move(board: chess.Board):
    board_tensor = board_to_matrix(board)
    board_tensor = board_tensor.reshape(1, 8, 8, 12)

    probs = model.predict(board_tensor, verbose=0)[0]

    legal_moves = list(board.legal_moves)
    legal_uci = {m.uci() for m in legal_moves}

    # Try moves in descending NN confidence
    for idx in np.argsort(probs)[::-1]:
        move = int_to_move.get(idx)
        if move in legal_uci:
            return move

    # Fallback (should almost never happen)
    return legal_moves[0].uci()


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
                moves_index = parts.index("startpos") + 1
            elif "fen" in parts:
                fen_index = parts.index("fen") + 1
                fen = " ".join(parts[fen_index:fen_index + 6])
                board.set_fen(fen)
                moves_index = fen_index + 6
            else:
                continue

            if moves_index < len(parts) and parts[moves_index] == "moves":
                for move in parts[moves_index + 1:]:
                    board.push_uci(move)

        elif line.startswith("go"):
            move = predict_move(board)
            print(f"bestmove {move}")
            sys.stdout.flush()

        elif line == "quit":
            break


if __name__ == "__main__":
    main()
