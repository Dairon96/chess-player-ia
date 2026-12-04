"""Construcción del conjunto de datos (posición -> valor objetivo).

Fuentes de datos soportadas:

1. ``pgn``: partidas reales en formato PGN (p. ej. la base de datos de Lichess).
   Etiqueta = resultado de la partida desde el punto de vista de quien mueve
   (+1 gana, 0 tablas, -1 pierde). Opcionalmente se etiqueta con Stockfish.
2. ``selfplay``: partidas generadas por el motor clásico contra sí mismo, con
   jugadas aleatorias para diversificar. Funciona sin conexión a Internet.
   Etiqueta = mezcla del resultado final y la evaluación de la búsqueda.

El resultado se guarda en un .npz con:
  X: características empaquetadas en bits (np.packbits) -> ahorra 8x memoria
  y: objetivo en [-1, 1]
"""

import io
import os
import random

import chess
import chess.engine
import chess.pgn
import numpy as np

from .encoding import NUM_FEATURES, encode
from .evaluators import ClassicalEvaluator, centipawns_to_value
from .search import MATE_THRESHOLD, Searcher

RESULT_VALUE = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def save_dataset(path, X_bits, y):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, X=np.asarray(X_bits, dtype=np.uint8), y=np.asarray(y, dtype=np.float32),
                        n_features=NUM_FEATURES)


def load_dataset(path):
    d = np.load(path)
    n = int(d["n_features"])
    X = np.unpackbits(d["X"], axis=1)[:, :n]   # uint8 (se pasa a float por lotes al entrenar)
    return X, d["y"].astype(np.float32)


def _pack(board):
    return np.packbits(encode(board).astype(np.uint8))


# --------------------------------------------------------------------- PGN
def _open_pgn(path):
    if path.endswith(".zst"):
        import zstandard  # pip install zstandard
        fh = open(path, "rb")
        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def from_pgn(path, max_positions=500_000, min_elo=0, skip_plies=8, sample_prob=0.5,
             stockfish=None, sf_depth=8, blend=0.0, log_every=10_000):
    """Extrae posiciones de un PGN.

    blend: si se usa Stockfish, objetivo = blend*resultado + (1-blend)*eval_stockfish.
    """
    engine = chess.engine.SimpleEngine.popen_uci(stockfish) if stockfish else None
    X, y, games = [], [], 0
    try:
        with _open_pgn(path) as fh:
            while len(X) < max_positions:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                h = game.headers
                result = RESULT_VALUE.get(h.get("Result"))
                if result is None:
                    continue
                try:
                    if min(int(h.get("WhiteElo", 0)), int(h.get("BlackElo", 0))) < min_elo:
                        continue
                except ValueError:
                    continue
                games += 1
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    board.push(move)
                    if ply < skip_plies or random.random() > sample_prob or board.is_game_over():
                        continue
                    r = result if board.turn == chess.WHITE else -result
                    if engine:
                        info = engine.analyse(board, chess.engine.Limit(depth=sf_depth))
                        cp = info["score"].pov(board.turn).score(mate_score=3000)
                        target = blend * r + (1 - blend) * centipawns_to_value(cp)
                    else:
                        target = r
                    X.append(_pack(board))
                    y.append(target)
                    if len(X) % log_every == 0:
                        print(f"  {len(X)} posiciones de {games} partidas")
                    if len(X) >= max_positions:
                        break
    finally:
        if engine:
            engine.quit()
    print(f"Total: {len(X)} posiciones de {games} partidas")
    return X, y


# ----------------------------------------------------------------- selfplay
def _play_one_game(args):
    seed, depth, epsilon, max_plies, blend = args
    rng = random.Random(seed)
    searcher = Searcher(ClassicalEvaluator(), max_depth=depth, qdepth=3)
    board = chess.Board()
    # apertura aleatoria para que las partidas sean distintas
    for _ in range(rng.randint(2, 8)):
        moves = list(board.legal_moves)
        if not moves:
            break
        board.push(rng.choice(moves))

    records = []  # (bits, turno, valor_búsqueda)
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        res = searcher.best_move(board)
        score = max(-1.0, min(1.0, res.score)) if abs(res.score) < MATE_THRESHOLD else (1.0 if res.score > 0 else -1.0)
        records.append((_pack(board), board.turn, score))
        move = rng.choice(list(board.legal_moves)) if rng.random() < epsilon else res.move
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        result = 0.0
    else:
        result = 1.0 if outcome.winner == chess.WHITE else -1.0

    X, y = [], []
    for bits, turn, score in records:
        r = result if turn == chess.WHITE else -result
        X.append(bits)
        y.append(blend * r + (1 - blend) * score)
    return X, y


def from_selfplay(n_games=200, depth=2, epsilon=0.15, max_plies=200, blend=0.3, workers=None, seed=0):
    from multiprocessing import Pool

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    tasks = [(seed + i, depth, epsilon, max_plies, blend) for i in range(n_games)]
    X, y = [], []
    with Pool(workers) as pool:
        for i, (gx, gy) in enumerate(pool.imap_unordered(_play_one_game, tasks), 1):
            X += gx
            y += gy
            if i % 10 == 0 or i == n_games:
                print(f"  partida {i}/{n_games}  ->  {len(X)} posiciones")
    return X, y
