"""Enfrenta dos motores para medir si la red realmente aprendió.

Ejemplos:
  python evaluate.py --a red --b aleatorio --games 20
  python evaluate.py --a red --b clasico --games 20 --depth 2
Motores: red | clasico | aleatorio
"""

import argparse
import random

import chess

from chess_ai.evaluators import ClassicalEvaluator, NeuralEvaluator, RandomEvaluator
from chess_ai.search import Searcher


def make_eval(name, model_path):
    if name == "red":
        return NeuralEvaluator(model_path)
    if name == "clasico":
        return ClassicalEvaluator()
    if name == "aleatorio":
        return RandomEvaluator()
    raise ValueError(name)


def play(white: Searcher, black: Searcher, rng, opening_plies=4, max_plies=300):
    board = chess.Board()
    for _ in range(opening_plies):                     # apertura aleatoria para variar partidas
        board.push(rng.choice(list(board.legal_moves)))
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        engine = white if board.turn == chess.WHITE else black
        board.push(engine.best_move(board).move)
    out = board.outcome(claim_draw=True)
    return 0.5 if out is None or out.winner is None else (1.0 if out.winner == chess.WHITE else 0.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", default="red")
    p.add_argument("--b", default="aleatorio")
    p.add_argument("--model", default="models/value_net.pt")
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--time", type=float, default=None, help="segundos máximos por jugada")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    rng = random.Random(a.seed)
    sa = Searcher(make_eval(a.a, a.model), max_depth=a.depth, time_limit=a.time)
    sb = Searcher(make_eval(a.b, a.model), max_depth=a.depth, time_limit=a.time)
    w = d = l = 0
    for g in range(a.games):
        a_white = g % 2 == 0
        r = play(sa, sb, rng) if a_white else 1.0 - play(sb, sa, rng)
        w, d, l = w + (r == 1.0), d + (r == 0.5), l + (r == 0.0)
        print(f"Partida {g + 1}: {a.a} con {'blancas' if a_white else 'negras'} -> "
              f"{'gana' if r == 1 else 'tablas' if r == 0.5 else 'pierde'}   (V {w} / E {d} / D {l})")
    score = (w + 0.5 * d) / a.games
    print(f"\n{a.a} vs {a.b}: {w} victorias, {d} tablas, {l} derrotas  ->  puntuación {score:.0%}")


if __name__ == "__main__":
    main()
