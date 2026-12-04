"""Cambia de "profesor": vuelve a etiquetar un dataset usando Stockfish.

Las posiciones siguen siendo las mismas (las de las partidas de autojuego), pero la
nota de cada una ya no la pone el motor clásico, sino Stockfish, que es muchísimo
más fuerte. Así la red puede aprender algo que el motor clásico no sabe.

Ejemplo:
  python relabel_stockfish.py --data data/selfplay.npz --out data/sf_selfplay.npz --depth 8
"""

import argparse
import os
import time
from multiprocessing import Pool

import chess
import chess.engine
import numpy as np

from chess_ai.data import load_dataset, save_dataset
from chess_ai.evaluators import centipawns_to_value
from measure_elo import DEFAULT_SF

_engine = None
_depth = 8


def decode(x) -> chess.Board:
    """Vector de 773 bits -> tablero. Como el vector está desde el punto de vista de
    quien mueve, el tablero reconstruido siempre tiene a las blancas moviendo."""
    board = chess.Board(None)
    for idx in np.flatnonzero(x[:768]):
        plane, square = divmod(int(idx), 64)
        board.set_piece_at(square, chess.Piece(plane % 6 + 1, chess.WHITE if plane < 6 else chess.BLACK))
    board.turn = chess.WHITE
    board.set_castling_fen("".join(c for c, f in zip("KQkq", x[768:772]) if f) or "-")
    return board


def _init(sf_path, depth):
    global _engine, _depth
    _engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    _engine.configure({"Threads": 1, "Hash": 16})
    _depth = depth


def _label(chunk):
    out = []
    for x in chunk:
        info = _engine.analyse(decode(x), chess.engine.Limit(depth=_depth))
        cp = info["score"].pov(chess.WHITE).score(mate_score=3000)
        out.append(centipawns_to_value(cp))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--depth", type=int, default=8, help="profundidad de análisis de Stockfish")
    p.add_argument("--stockfish", default=DEFAULT_SF)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()

    X, old_y = load_dataset(a.data)
    chunks = [X[i:i + 500] for i in range(0, len(X), 500)]
    t0, y = time.time(), []
    with Pool(a.workers, initializer=_init, initargs=(os.path.abspath(a.stockfish), a.depth)) as pool:
        for part in pool.imap(_label, chunks):   # imap conserva el orden
            y += part
    y = np.array(y, dtype=np.float32)
    save_dataset(a.out, np.packbits(X, axis=1), y)
    corr = np.corrcoef(old_y, y)[0, 1]
    print(f"{a.data}: {len(y)} posiciones re-etiquetadas en {time.time() - t0:.0f} s -> {a.out}  "
          f"(correlación con las notas del motor clásico: {corr:.2f})")


if __name__ == "__main__":
    main()
