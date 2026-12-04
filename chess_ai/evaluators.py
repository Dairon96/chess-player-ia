"""Funciones de evaluación. Todas devuelven un valor en [-1, 1] desde el punto de
vista del jugador que mueve, para poder intercambiarlas en la búsqueda.

* NeuralEvaluator    -> la red entrenada (lo "aprendido").
* ClassicalEvaluator -> material + tablas de posición, hecha a mano.
  Sirve como línea base para comparar y para generar datos sin conexión.
* RandomEvaluator    -> ruido; sirve para demostrar que la red sí aprendió algo.
"""

import math
import random

import chess
import numpy as np

from .encoding import encode

PIECE_VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
                chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

# Tablas pieza-casilla (desde el punto de vista de las blancas, a1 = índice 0).
_PST = {
    chess.PAWN: [0, 0, 0, 0, 0, 0, 0, 0,
                 5, 10, 10, -20, -20, 10, 10, 5,
                 5, -5, -10, 0, 0, -10, -5, 5,
                 0, 0, 0, 20, 20, 0, 0, 0,
                 5, 5, 10, 25, 25, 10, 5, 5,
                 10, 10, 20, 30, 30, 20, 10, 10,
                 50, 50, 50, 50, 50, 50, 50, 50,
                 0, 0, 0, 0, 0, 0, 0, 0],
    chess.KNIGHT: [-50, -40, -30, -30, -30, -30, -40, -50,
                   -40, -20, 0, 5, 5, 0, -20, -40,
                   -30, 5, 10, 15, 15, 10, 5, -30,
                   -30, 0, 15, 20, 20, 15, 0, -30,
                   -30, 5, 15, 20, 20, 15, 5, -30,
                   -30, 0, 10, 15, 15, 10, 0, -30,
                   -40, -20, 0, 0, 0, 0, -20, -40,
                   -50, -40, -30, -30, -30, -30, -40, -50],
    chess.BISHOP: [-20, -10, -10, -10, -10, -10, -10, -20,
                   -10, 5, 0, 0, 0, 0, 5, -10,
                   -10, 10, 10, 10, 10, 10, 10, -10,
                   -10, 0, 10, 10, 10, 10, 0, -10,
                   -10, 5, 5, 10, 10, 5, 5, -10,
                   -10, 0, 5, 10, 10, 5, 0, -10,
                   -10, 0, 0, 0, 0, 0, 0, -10,
                   -20, -10, -10, -10, -10, -10, -10, -20],
    chess.ROOK: [0, 0, 0, 5, 5, 0, 0, 0,
                 -5, 0, 0, 0, 0, 0, 0, -5,
                 -5, 0, 0, 0, 0, 0, 0, -5,
                 -5, 0, 0, 0, 0, 0, 0, -5,
                 -5, 0, 0, 0, 0, 0, 0, -5,
                 -5, 0, 0, 0, 0, 0, 0, -5,
                 5, 10, 10, 10, 10, 10, 10, 5,
                 0, 0, 0, 0, 0, 0, 0, 0],
    chess.QUEEN: [-20, -10, -10, -5, -5, -10, -10, -20,
                  -10, 0, 5, 0, 0, 0, 0, -10,
                  -10, 5, 5, 5, 5, 5, 0, -10,
                  0, 0, 5, 5, 5, 5, 0, -5,
                  -5, 0, 5, 5, 5, 5, 0, -5,
                  -10, 0, 5, 5, 5, 5, 0, -10,
                  -10, 0, 0, 0, 0, 0, 0, -10,
                  -20, -10, -10, -5, -5, -10, -10, -20],
    chess.KING: [20, 30, 10, 0, 0, 10, 30, 20,
                 20, 20, 0, 0, 0, 0, 20, 20,
                 -10, -20, -20, -20, -20, -20, -20, -10,
                 -20, -30, -30, -40, -40, -30, -30, -20,
                 -30, -40, -40, -50, -50, -40, -40, -30,
                 -30, -40, -40, -50, -50, -40, -40, -30,
                 -30, -40, -40, -50, -50, -40, -40, -30,
                 -30, -40, -40, -50, -50, -40, -40, -30],
}


def centipawns_to_value(cp: float) -> float:
    """Convierte centipeones a [-1, 1]. 400 cp (~ una pieza menor y algo) ≈ 0.76."""
    return math.tanh(cp / 400.0)


class ClassicalEvaluator:
    name = "clasico"

    def centipawns(self, board: chess.Board) -> int:
        score = 0
        for square, piece in board.piece_map().items():
            sq = square if piece.color == chess.WHITE else chess.square_mirror(square)
            v = PIECE_VALUES[piece.piece_type] + _PST[piece.piece_type][sq]
            score += v if piece.color == chess.WHITE else -v
        return score if board.turn == chess.WHITE else -score

    def __call__(self, board: chess.Board) -> float:
        return centipawns_to_value(self.centipawns(board))


class RandomEvaluator:
    name = "aleatorio"

    def __call__(self, board: chess.Board) -> float:
        return random.uniform(-0.1, 0.1)


class NeuralEvaluator:
    name = "red_neuronal"

    def __init__(self, model_path: str, device: str = "cpu", cache_size: int = 200_000):
        import torch  # import diferido: el resto del proyecto funciona sin PyTorch
        from .model import load_model
        self.torch = torch
        self.model = load_model(model_path, device)
        self.device = device
        self.cache: dict = {}
        self.cache_size = cache_size

    def __call__(self, board: chess.Board) -> float:
        key = board._transposition_key()
        v = self.cache.get(key)
        if v is None:
            x = self.torch.from_numpy(encode(board)).unsqueeze(0).to(self.device)
            with self.torch.no_grad():  # el modo sin gradiente es por hilo
                v = float(self.model(x)[0])
            if len(self.cache) >= self.cache_size:
                self.cache.clear()
            self.cache[key] = v
        return v

    def evaluate_batch(self, boards) -> np.ndarray:
        x = self.torch.from_numpy(np.stack([encode(b) for b in boards])).to(self.device)
        with self.torch.no_grad():
            return self.model(x).cpu().numpy()
