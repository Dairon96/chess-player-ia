"""Búsqueda Negamax con poda alfa-beta.

Técnicas incluidas (todas clásicas de la IA de juegos):
  * Profundización iterativa con límite de tiempo.
  * Tabla de transposiciones (no reevalúa posiciones repetidas).
  * Ordenación de jugadas: jugada de la tabla, capturas MVV-LVA, promociones, killers.
  * Búsqueda de quiescencia: al llegar a la hoja sigue mirando capturas para
    evitar el "efecto horizonte".
  * Extensión de jaque.

La evaluación de las hojas la hace un "evaluador" intercambiable (la red
neuronal entrenada, o el evaluador clásico para comparar).
"""

import time
from dataclasses import dataclass

import chess

MATE = 100.0          # las evaluaciones normales están en [-1, 1]
MATE_THRESHOLD = 50.0  # |score| mayor que esto significa mate forzado
INF = float("inf")
EXACT, LOWER, UPPER = 0, 1, 2
_ORDER_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 10}


class SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    move: chess.Move | None
    score: float
    depth: int
    nodes: int
    seconds: float

    def score_text(self) -> str:
        if abs(self.score) > MATE_THRESHOLD:
            plies = int(MATE - abs(self.score))
            return f"{'+' if self.score > 0 else '-'}M{(plies + 1) // 2}"
        return f"{self.score:+.3f}"


class Searcher:
    def __init__(self, evaluator, max_depth: int = 3, time_limit: float | None = None,
                 qdepth: int = 4, tt_size: int = 1_000_000):
        self.evaluator = evaluator
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.qdepth = qdepth
        self.tt_size = tt_size
        self.tt: dict = {}
        self.killers: dict = {}
        self.nodes = 0
        self._deadline = INF

    # ------------------------------------------------------------------ API
    def best_move(self, board: chess.Board) -> SearchResult:
        board = board.copy()
        start = time.perf_counter()
        self._deadline = start + self.time_limit if self.time_limit else INF
        self.nodes = 0
        self.killers.clear()
        if len(self.tt) > self.tt_size:
            self.tt.clear()

        moves = list(board.legal_moves)
        if not moves:
            return SearchResult(None, 0.0, 0, 0, 0.0)
        best = SearchResult(moves[0], -INF, 0, 0, 0.0)
        if len(moves) == 1:
            best.score = self.evaluator(board)
            return best

        for depth in range(1, self.max_depth + 1):
            try:
                move, score = self._root(board, depth, moves, best.move)
            except SearchTimeout:
                break
            best = SearchResult(move, score, depth, self.nodes, time.perf_counter() - start)
            if abs(score) > MATE_THRESHOLD:      # mate encontrado: no hace falta seguir
                break
        best.nodes = self.nodes
        best.seconds = time.perf_counter() - start
        return best

    # ------------------------------------------------------------ internos
    def _root(self, board, depth, moves, prev_best):
        alpha, beta = -INF, INF
        best_move, best_score = None, -INF
        for m in self._order(board, moves, prev_best, 0):
            board.push(m)
            score = -self._negamax(board, depth - 1, -beta, -alpha, 1)
            board.pop()
            if score > best_score:
                best_score, best_move = score, m
            alpha = max(alpha, score)
        return best_move, best_score

    def _check_time(self):
        self.nodes += 1
        if (self.nodes & 1023) == 0 and time.perf_counter() > self._deadline:
            raise SearchTimeout

    def _order(self, board, moves, tt_move, ply):
        killers = self.killers.get(ply, ())

        def key(m):
            if m == tt_move:
                return -10_000
            s = 0
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or chess.PAWN  # al paso
                s -= 100 * _ORDER_VALUE[victim] - _ORDER_VALUE[board.piece_type_at(m.from_square)]
            elif m in killers:
                s -= 50
            if m.promotion:
                s -= 800
            return s

        return sorted(moves, key=key)

    def _negamax(self, board, depth, alpha, beta, ply):
        self._check_time()

        if board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material():
            return 0.0

        key = board._transposition_key()
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_score, e_flag, tt_move = entry
            if e_depth >= depth:
                if e_flag == EXACT:
                    return e_score
                if e_flag == LOWER and e_score >= beta:
                    return e_score
                if e_flag == UPPER and e_score <= alpha:
                    return e_score

        in_check = board.is_check()
        if in_check and ply < 2 * self.max_depth + 4:
            depth += 1                                   # extensión de jaque

        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply, 0)

        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0.0      # mate o ahogado

        alpha0 = alpha
        best_score, best_move = -INF, None
        for m in self._order(board, moves, tt_move, ply):
            board.push(m)
            score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best_score:
                best_score, best_move = score, m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                if not board.is_capture(m):
                    k = self.killers.setdefault(ply, [])
                    if m not in k:
                        k.insert(0, m)
                        del k[2:]
                break

        flag = UPPER if best_score <= alpha0 else LOWER if best_score >= beta else EXACT
        self.tt[key] = (depth, best_score, flag, best_move)
        return best_score

    def _quiesce(self, board, alpha, beta, ply, qply):
        self._check_time()
        in_check = board.is_check()

        if not in_check:
            stand_pat = self.evaluator(board)
            if stand_pat >= beta or qply >= self.qdepth:
                return stand_pat
            alpha = max(alpha, stand_pat)
            moves = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
        else:
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
            if qply >= self.qdepth:
                return self.evaluator(board)

        best = alpha if not in_check else -INF
        for m in self._order(board, moves, None, ply):
            board.push(m)
            score = -self._quiesce(board, -beta, -alpha, ply + 1, qply + 1)
            board.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best
