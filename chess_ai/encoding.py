"""Codificación de una posición de ajedrez como vector numérico para la red neuronal.

La posición siempre se codifica desde el punto de vista del jugador que mueve:
si mueven las negras, el tablero se refleja (``board.mirror()``) para que la red
vea siempre "mis piezas" abajo. Así la red aprende una sola función
"¿qué tan buena es esta posición para quien mueve?", que es justo lo que
necesita el algoritmo Negamax.

Vector de 773 componentes (0/1):
  * 768 = 12 tipos de pieza (6 propias + 6 rivales) x 64 casillas
  *   4 = derechos de enroque (propio corto, propio largo, rival corto, rival largo)
  *   1 = hay captura al paso disponible
"""

import chess
import numpy as np

NUM_FEATURES = 773


def encode(board: chess.Board) -> np.ndarray:
    b = board if board.turn == chess.WHITE else board.mirror()
    x = np.zeros(NUM_FEATURES, dtype=np.float32)
    for square, piece in b.piece_map().items():
        plane = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        x[plane * 64 + square] = 1.0
    x[768] = b.has_kingside_castling_rights(chess.WHITE)
    x[769] = b.has_queenside_castling_rights(chess.WHITE)
    x[770] = b.has_kingside_castling_rights(chess.BLACK)
    x[771] = b.has_queenside_castling_rights(chess.BLACK)
    x[772] = b.ep_square is not None
    return x


def encode_many(boards) -> np.ndarray:
    return np.stack([encode(b) for b in boards]) if boards else np.zeros((0, NUM_FEATURES), np.float32)
