"""Mide el Elo aproximado de la IA jugando contra Stockfish con fuerza limitada.

Stockfish permite limitar su nivel a un Elo concreto (UCI_LimitStrength + UCI_Elo,
mínimo 1320). Nuestra IA juega varias partidas contra cada nivel, con aperturas
variadas y alternando colores, y con los resultados se calcula su
"rendimiento Elo" (performance rating).

Ejemplo:
  python measure_elo.py --engine red --levels 1320 1500 --games 12
  python measure_elo.py --engine clasico --levels 1320 1500 --games 12

Las partidas se guardan en results/<motor>_vs_stockfish.pgn
"""

import argparse
import math
import os
import time
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn

DEFAULT_SF = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "engines", "stockfish", "stockfish-windows-x86-64-universal.exe")

# Aperturas conocidas para que las partidas no se repitan
OPENINGS = [
    ("Española", "e4 e5 Nf3 Nc6 Bb5"),
    ("Italiana", "e4 e5 Nf3 Nc6 Bc4"),
    ("Siciliana", "e4 c5 Nf3 d6"),
    ("Francesa", "e4 e6 d4 d5"),
    ("Caro-Kann", "e4 c6 d4 d5"),
    ("Gambito de dama", "d4 d5 c4 e6"),
    ("India de rey", "d4 Nf6 c4 g6"),
    ("Inglesa", "c4 e5 Nc3 Nf6"),
    ("Escandinava", "e4 d5 exd5 Qxd5"),
    ("Londres", "d4 d5 Bf4 Nf6"),
]


def play_game(task):
    level, idx, engine_name, model, sf_path, our_time, our_depth, sf_time = task
    import torch
    torch.set_num_threads(1)       # un hilo por proceso: las partidas van en paralelo
    from chess_ai.evaluators import ClassicalEvaluator, NeuralEvaluator
    from chess_ai.search import Searcher

    evaluator = NeuralEvaluator(model) if engine_name == "red" else ClassicalEvaluator()
    ours = Searcher(evaluator, max_depth=our_depth, time_limit=our_time)
    sf = chess.engine.SimpleEngine.popen_uci(sf_path)
    sf.configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True, "UCI_Elo": level})

    opening_name, opening = OPENINGS[(idx // 2) % len(OPENINGS)]
    we_are_white = idx % 2 == 0
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)

    try:
        while not board.is_game_over(claim_draw=True) and board.ply() < 300:
            if (board.turn == chess.WHITE) == we_are_white:
                board.push(ours.best_move(board).move)
            else:
                board.push(sf.play(board, chess.engine.Limit(time=sf_time)).move)
    finally:
        sf.quit()

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        score = 0.5
    else:
        score = 1.0 if (outcome.winner == chess.WHITE) == we_are_white else 0.0

    game = chess.pgn.Game.from_board(board)
    ia = f"IA ({engine_name})"
    sfname = f"Stockfish {level}"
    game.headers.update({"Event": "Medición de Elo", "White": ia if we_are_white else sfname,
                         "Black": sfname if we_are_white else ia, "Opening": opening_name,
                         "Result": board.result(claim_draw=True) if outcome else "1/2-1/2"})
    return level, idx, we_are_white, score, str(game)


def expected(r_a, r_b):
    return 1 / (1 + 10 ** ((r_b - r_a) / 400))


def performance(results):
    """Elo R tal que la puntuación esperada contra los rivales iguala la obtenida.
    Si el resultado es 0 % o 100 % se acota (se suma/resta medio punto) para que sea finito."""
    n = len(results)
    total = sum(s for _, s in results)
    total = min(max(total, 0.5), n - 0.5)
    lo, hi = 0.0, 4000.0
    for _ in range(60):  # bisección
        mid = (lo + hi) / 2
        if sum(expected(mid, opp) for opp, _ in results) < total:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", choices=["red", "clasico"], default="red")
    p.add_argument("--model", default="models/value_net.pt")
    p.add_argument("--stockfish", default=DEFAULT_SF)
    p.add_argument("--levels", type=int, nargs="+", default=[1320, 1500])
    p.add_argument("--games", type=int, default=12, help="partidas por nivel (par: mitad con cada color)")
    p.add_argument("--time", type=float, default=1.0, help="segundos por jugada de nuestra IA")
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--sf-time", type=float, default=0.2, help="segundos por jugada de Stockfish")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = p.parse_args()

    model = os.path.abspath(a.model)
    sf_path = os.path.abspath(a.stockfish)
    tasks = [(lvl, i, a.engine, model, sf_path, a.time, a.depth, a.sf_time)
             for lvl in a.levels for i in range(a.games)]
    print(f"{len(tasks)} partidas de la IA ({a.engine}) contra Stockfish {a.levels} con {a.workers} procesos...")

    t0 = time.time()
    by_level = {lvl: [] for lvl in a.levels}
    pgns = []
    with Pool(a.workers) as pool:
        for lvl, idx, white, score, pgn in pool.imap_unordered(play_game, tasks):
            by_level[lvl].append(score)
            pgns.append(pgn)
            res = {1.0: "gana", 0.5: "tablas", 0.0: "pierde"}[score]
            print(f"  vs {lvl} partida {idx + 1:2d} ({'blancas' if white else 'negras'}): {res}")

    os.makedirs("results", exist_ok=True)
    name = a.engine if a.engine == "clasico" else os.path.splitext(os.path.basename(a.model))[0]
    pgn_path = os.path.join("results", f"{name}_vs_stockfish.pgn")
    with open(pgn_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(pgns))

    print(f"\nResultados ({(time.time() - t0) / 60:.1f} min):")
    all_results = []
    for lvl in a.levels:
        s = by_level[lvl]
        w, d, l = s.count(1.0), s.count(0.5), s.count(0.0)
        print(f"  vs Stockfish {lvl}: {w} victorias, {d} tablas, {l} derrotas  ({sum(s) / len(s):.0%})")
        all_results += [(lvl, x) for x in s]

    total = sum(x for _, x in all_results)
    perf = performance(all_results)
    bound = ""
    if total == 0:
        bound = "  (no puntuó nada: el Elo real es probablemente MENOR que esta cifra)"
    elif total == len(all_results):
        bound = "  (ganó todo: el Elo real es probablemente MAYOR que esta cifra)"
    print(f"\nRendimiento Elo estimado: ~{perf:.0f}{bound}")
    print(f"Partidas guardadas en {pgn_path}")


if __name__ == "__main__":
    main()
