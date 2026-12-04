"""Genera el conjunto de datos de entrenamiento.

Ejemplos:
  # Sin Internet: partidas del motor clásico contra sí mismo
  python generate_data.py selfplay --games 300 --out data/selfplay.npz

  # Con partidas reales de Lichess (mejor resultado)
  python generate_data.py pgn --pgn data/lichess.pgn --min-elo 2000 --max-positions 1000000 --out data/lichess.npz

  # Igual, pero etiquetando cada posición con Stockfish (lo mejor, más lento)
  python generate_data.py pgn --pgn data/lichess.pgn --stockfish C:/stockfish/stockfish.exe --out data/sf.npz
"""

import argparse
import time

from chess_ai.data import from_pgn, from_selfplay, save_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="source", required=True)

    s = sub.add_parser("selfplay", help="partidas del motor clásico contra sí mismo")
    s.add_argument("--games", type=int, default=200)
    s.add_argument("--depth", type=int, default=2)
    s.add_argument("--epsilon", type=float, default=0.15, help="probabilidad de jugada aleatoria")
    s.add_argument("--blend", type=float, default=0.3, help="peso del resultado final en la etiqueta")
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="data/selfplay.npz")

    g = sub.add_parser("pgn", help="partidas reales en formato PGN")
    g.add_argument("--pgn", required=True, help="archivo .pgn o .pgn.zst")
    g.add_argument("--max-positions", type=int, default=500_000)
    g.add_argument("--min-elo", type=int, default=0)
    g.add_argument("--sample-prob", type=float, default=0.5)
    g.add_argument("--stockfish", default=None, help="ruta al ejecutable de Stockfish (opcional)")
    g.add_argument("--sf-depth", type=int, default=8)
    g.add_argument("--blend", type=float, default=0.0)
    g.add_argument("--out", default="data/pgn.npz")

    a = p.parse_args()
    t0 = time.time()
    if a.source == "selfplay":
        X, y = from_selfplay(a.games, a.depth, a.epsilon, blend=a.blend, workers=a.workers, seed=a.seed)
    else:
        X, y = from_pgn(a.pgn, a.max_positions, a.min_elo, sample_prob=a.sample_prob,
                        stockfish=a.stockfish, sf_depth=a.sf_depth, blend=a.blend)
    save_dataset(a.out, X, y)
    print(f"Guardadas {len(X)} posiciones en {a.out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
