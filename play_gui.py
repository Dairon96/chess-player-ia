"""Juega contra la IA en un tablero gráfico (Pygame).

  python play_gui.py

Al abrir aparece la pantalla de inicio, donde eliges color, dificultad y rival,
y pulsas JUGAR. Durante la partida:
  clic para mover (al coronar se elige la pieza) · U deshacer · N nueva partida
  F girar tablero · M o Esc volver al menú
"""

import argparse
import math
import os
import random
import threading

import chess
import pygame

from chess_ai.evaluators import ClassicalEvaluator, NeuralEvaluator
from chess_ai.search import Searcher

SQ = 80
BOARD_PX = SQ * 8
PANEL_H = 70
WIDTH, HEIGHT = BOARD_PX, BOARD_PX + PANEL_H

# Colores del tablero
LIGHT, DARK = (240, 217, 181), (181, 136, 99)
SEL, LAST, CHECK = (246, 246, 105), (205, 210, 106), (235, 97, 80)
# Colores de la interfaz
BG_TOP, BG_BOTTOM = (22, 33, 45), (9, 14, 20)
GOLD, GOLD_HOVER = (226, 183, 92), (244, 206, 125)
TEXT, MUTED = (238, 238, 238), (150, 160, 172)
CHIP, CHIP_HOVER, CHIP_ON = (40, 54, 68), (55, 72, 90), (226, 183, 92)

GLYPH = {"K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙"}
PROMO_PIECES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]

# nombre -> (profundidad máxima, segundos por jugada)
LEVELS = {"Fácil": (2, 0.5), "Normal": (4, 2.0), "Difícil": (6, 5.0)}
COLORS = ["Blancas", "Negras", "Al azar"]
ENGINES = ["Red neuronal", "Clásico"]


def font(names, size, bold=False):
    for n in names.split(","):
        path = pygame.font.match_font(n, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.SysFont(None, size, bold=bold)


def vertical_gradient(w, h, top, bottom):
    surf = pygame.Surface((w, h))
    for y in range(h):
        t = y / max(1, h - 1)
        pygame.draw.line(surf, [round(top[i] + (bottom[i] - top[i]) * t) for i in range(3)], (0, y), (w, y))
    return surf


class App:
    def __init__(self, args):
        pygame.init()
        pygame.display.set_caption("Ajedrez IA")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.model_path = args.model
        self.custom_depth, self.custom_time = args.depth, args.time

        # Fuentes
        self.piece_font = self._piece_font(int(SQ * 0.8))
        self.big_piece_font = self._piece_font(150)
        self.text_font = font("segoeui,arial", 18)
        self.label_font = font("segoeui,arial", 16, bold=True)
        self.chip_font = font("segoeui,arial", 18, bold=True)
        self.title_font = font("georgia,timesnewroman,serif", 62, bold=True)
        self.subtitle_font = font("segoeui,arial", 19)
        self.button_font = font("segoeui,arial", 28, bold=True)
        self.result_font = font("georgia,timesnewroman,serif", 40, bold=True)

        self.background = self._make_background()
        self.evaluators = {}

        # Opciones elegidas en el menú
        self.opt = {"color": "Negras" if args.color == "black" else "Blancas",
                    "level": "Normal",
                    "engine": "Clásico" if args.engine == "clasico" else "Red neuronal"}
        self.state = "menu"
        self.game_id = 0
        self.human = chess.WHITE
        self.flipped = False
        self.board = chess.Board()
        self.selected = self.promo = self.result = None
        self.result_detail = ""
        self.thinking = False
        self.status = ""
        self.menu_buttons = []
        self.end_buttons = []

    # ----------------------------------------------------------- recursos
    def _piece_font(self, size):
        for n in ["segoeuisymbol", "dejavusans", "freeserif", "arialunicodems"]:
            path = pygame.font.match_font(n)
            if path:
                f = pygame.font.Font(path, size)
                if f.size("♔")[0] > size * 0.3:
                    return f
        return None  # se dibujarán letras

    def _make_background(self):
        bg = vertical_gradient(WIDTH, HEIGHT, BG_TOP, BG_BOTTOM)
        pattern = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        cell = 64
        for y in range(0, HEIGHT, cell):
            for x in range(0, WIDTH, cell):
                if (x // cell + y // cell) % 2 == 0:
                    pattern.fill((255, 255, 255, 9), (x, y, cell, cell))
        bg.blit(pattern, (0, 0))
        return bg

    def get_evaluator(self, engine):
        if engine not in self.evaluators:
            if engine == "Red neuronal" and os.path.exists(self.model_path):
                self.evaluators[engine] = NeuralEvaluator(self.model_path)
            else:
                if engine == "Red neuronal":
                    print(f"No se encontró {self.model_path}; se usa el evaluador clásico.")
                self.evaluators[engine] = ClassicalEvaluator()
        return self.evaluators[engine]

    # -------------------------------------------------------------- menú
    def layout_menu(self):
        """Calcula los rectángulos de los botones del menú."""
        buttons = []
        rows = [("color", "JUEGAS CON", COLORS), ("level", "DIFICULTAD", list(LEVELS)), ("engine", "RIVAL", ENGINES)]
        y = 340
        for key, label, values in rows:
            gap, h = 10, 44
            w = (WIDTH - 2 * 80 - gap * (len(values) - 1)) // len(values)
            for i, v in enumerate(values):
                buttons.append(("opt", key, v, label if i == 0 else None, pygame.Rect(80 + i * (w + gap), y, w, h)))
            y += 82
        buttons.append(("play", None, None, None, pygame.Rect(WIDTH // 2 - 130, y + 6, 260, 64)))
        return buttons

    def draw_menu(self, t):
        self.screen.blit(self.background, (0, 0))
        mouse = pygame.mouse.get_pos()

        # Caballo con un halo suave
        cx, cy = WIDTH // 2, 120
        glow = pygame.Surface((300, 300), pygame.SRCALPHA)
        for r in range(130, 0, -6):
            glow_alpha = int(26 * (1 - r / 130) ** 1.5)
            pygame.draw.circle(glow, (226, 183, 92, glow_alpha), (150, 150), r)
        self.screen.blit(glow, (cx - 150, cy - 150))
        bob = math.sin(t * 2) * 4
        if self.big_piece_font:
            knight = self.big_piece_font.render("♞", True, GOLD)
            self.screen.blit(knight, knight.get_rect(center=(cx, cy + bob)))

        title = self.title_font.render("Ajedrez IA", True, TEXT)
        self.screen.blit(title, title.get_rect(center=(cx, 238)))
        sub = self.subtitle_font.render("Red neuronal  ·  Minimax con poda alfa-beta", True, MUTED)
        self.screen.blit(sub, sub.get_rect(center=(cx, 284)))

        self.menu_buttons = self.layout_menu()
        for kind, key, value, label, rect in self.menu_buttons:
            hover = rect.collidepoint(mouse)
            if kind == "opt":
                if label:
                    lab = self.label_font.render(label, True, MUTED)
                    self.screen.blit(lab, (rect.x + 2, rect.y - 24))
                on = self.opt[key] == value
                color = CHIP_ON if on else CHIP_HOVER if hover else CHIP
                pygame.draw.rect(self.screen, color, rect, border_radius=12)
                if not on:
                    pygame.draw.rect(self.screen, (70, 88, 106), rect, 1, border_radius=12)
                txt = self.chip_font.render(value, True, (25, 25, 25) if on else TEXT)
                self.screen.blit(txt, txt.get_rect(center=rect.center))
            else:  # botón JUGAR con pulso suave
                pulse = 1 + 0.03 * math.sin(t * 3)
                r = rect.inflate(rect.w * (pulse - 1), rect.h * (pulse - 1))
                shadow = pygame.Surface((r.w + 20, r.h + 20), pygame.SRCALPHA)
                pygame.draw.rect(shadow, (0, 0, 0, 90), (10, 14, r.w, r.h), border_radius=32)
                self.screen.blit(shadow, (r.x - 10, r.y - 10))
                pygame.draw.rect(self.screen, GOLD_HOVER if hover else GOLD, r, border_radius=32)
                txt = self.button_font.render("JUGAR", True, (30, 24, 12))
                self.screen.blit(txt, txt.get_rect(center=r.center))

        hint = self.text_font.render("Elige tus opciones y pulsa JUGAR (o Enter)", True, MUTED)
        self.screen.blit(hint, hint.get_rect(center=(WIDTH // 2, HEIGHT - 28)))

    def menu_click(self, pos):
        for kind, key, value, _, rect in self.menu_buttons:
            if rect.collidepoint(pos):
                if kind == "opt":
                    self.opt[key] = value
                else:
                    self.start_game()
                return

    # ------------------------------------------------------------ partida
    def start_game(self):
        color = self.opt["color"]
        if color == "Al azar":
            color = random.choice(["Blancas", "Negras"])
        self.human = chess.WHITE if color == "Blancas" else chess.BLACK
        self.flipped = self.human == chess.BLACK
        depth, secs = LEVELS[self.opt["level"]]
        self.searcher = Searcher(self.get_evaluator(self.opt["engine"]),
                                 max_depth=self.custom_depth or depth, time_limit=self.custom_time or secs)
        self.engine_name = "red neuronal" if isinstance(self.searcher.evaluator, NeuralEvaluator) else "evaluador clásico"
        self.state = "game"
        self.new_game()

    def new_game(self):
        self.game_id += 1
        self.board = chess.Board()
        self.selected = self.promo = self.result = None
        self.thinking = False
        self.status = (f"Juegas con {'blancas' if self.human == chess.WHITE else 'negras'} contra la "
                       f"{self.engine_name} ({self.opt['level'].lower()})")
        self.after_move()

    def go_menu(self):
        self.game_id += 1          # invalida cualquier jugada que la IA esté calculando
        self.thinking = False
        self.state = "menu"

    # ---------------------------------------------------------- coordenadas
    def sq_to_xy(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if self.flipped:
            f, r = 7 - f, 7 - r
        return f * SQ, (7 - r) * SQ

    def xy_to_sq(self, x, y):
        f, r = x // SQ, 7 - y // SQ
        if self.flipped:
            f, r = 7 - f, 7 - r
        return chess.square(f, r) if 0 <= f < 8 and 0 <= r < 8 else None

    # ---------------------------------------------------------------- dibujo
    def draw_game(self):
        last = self.board.peek() if self.board.move_stack else None
        targets = ({m.to_square for m in self.board.legal_moves if m.from_square == self.selected}
                   if self.selected is not None else set())
        king_in_check = self.board.king(self.board.turn) if self.board.is_check() else None

        for sq in chess.SQUARES:
            x, y = self.sq_to_xy(sq)
            color = LIGHT if (chess.square_file(sq) + chess.square_rank(sq)) % 2 else DARK
            if last and sq in (last.from_square, last.to_square):
                color = LAST
            if sq == self.selected:
                color = SEL
            if sq == king_in_check:
                color = CHECK
            pygame.draw.rect(self.screen, color, (x, y, SQ, SQ))
            piece = self.board.piece_at(sq)
            if piece:
                self.draw_piece(piece, x, y)
            if sq in targets:
                c = (x + SQ // 2, y + SQ // 2)
                if piece:
                    pygame.draw.circle(self.screen, (90, 90, 90), c, SQ // 2 - 3, 4)
                else:
                    pygame.draw.circle(self.screen, (90, 90, 90), c, SQ // 7)

        for i in range(8):  # coordenadas
            f = 7 - i if self.flipped else i
            r = i if self.flipped else 7 - i
            self.screen.blit(self.text_font.render("abcdefgh"[f], True, (60, 60, 60)), (i * SQ + SQ - 14, BOARD_PX - 22))
            self.screen.blit(self.text_font.render(str(r + 1), True, (60, 60, 60)), (3, i * SQ + 2))

        if self.promo is not None:   # selector de coronación
            self._shade()
            for pt, rect in self.promo_rects():
                pygame.draw.rect(self.screen, (250, 250, 250), rect)
                pygame.draw.rect(self.screen, (60, 60, 60), rect, 2)
                self.draw_piece(chess.Piece(pt, self.human), rect.x, rect.y)

        pygame.draw.rect(self.screen, (28, 36, 46), (0, BOARD_PX, WIDTH, PANEL_H))
        if self.promo is not None:
            msg = "Elige la pieza para coronar (clic fuera para cancelar)"
        else:
            msg = self.result or ("La IA está pensando..." if self.thinking else self.status)
        self.screen.blit(self.text_font.render(msg, True, TEXT), (12, BOARD_PX + 10))
        self.screen.blit(self.text_font.render("U: deshacer   N: nueva   F: girar   M: menú", True, MUTED),
                         (12, BOARD_PX + 38))

        if self.result:
            self.draw_end_card()

    def _shade(self, alpha=120):
        shade = pygame.Surface((BOARD_PX, BOARD_PX), pygame.SRCALPHA)
        shade.fill((0, 0, 0, alpha))
        self.screen.blit(shade, (0, 0))

    def draw_end_card(self):
        self._shade(140)
        card = pygame.Rect(0, 0, 420, 230)
        card.center = (WIDTH // 2, BOARD_PX // 2)
        pygame.draw.rect(self.screen, (24, 32, 42), card, border_radius=20)
        pygame.draw.rect(self.screen, GOLD, card, 2, border_radius=20)
        title = self.result_font.render(self.result, True, GOLD)
        self.screen.blit(title, title.get_rect(center=(card.centerx, card.y + 62)))
        if self.result_detail:
            d = self.subtitle_font.render(self.result_detail, True, MUTED)
            self.screen.blit(d, d.get_rect(center=(card.centerx, card.y + 108)))

        mouse = pygame.mouse.get_pos()
        self.end_buttons = [("again", pygame.Rect(card.x + 30, card.bottom - 78, 170, 52)),
                            ("menu", pygame.Rect(card.right - 200, card.bottom - 78, 170, 52))]
        for kind, rect in self.end_buttons:
            hover = rect.collidepoint(mouse)
            if kind == "again":
                pygame.draw.rect(self.screen, GOLD_HOVER if hover else GOLD, rect, border_radius=26)
                txt = self.chip_font.render("Revancha", True, (30, 24, 12))
            else:
                pygame.draw.rect(self.screen, CHIP_HOVER if hover else CHIP, rect, border_radius=26)
                pygame.draw.rect(self.screen, (70, 88, 106), rect, 1, border_radius=26)
                txt = self.chip_font.render("Menú", True, TEXT)
            self.screen.blit(txt, txt.get_rect(center=rect.center))

    def draw_piece(self, piece, x, y):
        sym = piece.symbol().upper()
        white = piece.color == chess.WHITE
        cx, cy = x + SQ // 2, y + SQ // 2
        if self.piece_font:
            # pieza rellena (glifo negro) + contorno, para que las blancas se vean blancas
            fill = self.piece_font.render(chr(ord(GLYPH[sym]) + 6), True, (255, 255, 255) if white else (20, 20, 20))
            outline = self.piece_font.render(GLYPH[sym], True, (20, 20, 20))
            self.screen.blit(fill, fill.get_rect(center=(cx, cy + 4)))
            self.screen.blit(outline, outline.get_rect(center=(cx, cy + 4)))
        else:
            pygame.draw.circle(self.screen, (250, 250, 250) if white else (30, 30, 30), (cx, cy), SQ // 3)
            t = self.text_font.render(sym, True, (30, 30, 30) if white else (250, 250, 250))
            self.screen.blit(t, t.get_rect(center=(cx, cy)))

    # ----------------------------------------------------------------- lógica
    def promo_rects(self):
        """Cuatro casillas (dama, torre, alfil, caballo) desde la casilla de coronación hacia el centro."""
        x, y = self.sq_to_xy(self.promo[1])
        step = SQ if y == 0 else -SQ
        return [(pt, pygame.Rect(x, y + i * step, SQ, SQ)) for i, pt in enumerate(PROMO_PIECES)]

    def choose_promotion(self, pos):
        frm, to = self.promo
        rects = self.promo_rects()
        self.promo, self.selected = None, None
        for pt, rect in rects:
            if rect.collidepoint(pos):
                self.board.push(chess.Move(frm, to, promotion=pt))
                self.after_move()
                return

    def game_click(self, pos):
        if self.result:
            for kind, rect in self.end_buttons:
                if rect.collidepoint(pos):
                    self.new_game() if kind == "again" else self.go_menu()
            return
        if self.thinking or self.board.turn != self.human:
            return
        if self.promo is not None:
            self.choose_promotion(pos)
            return
        sq = self.xy_to_sq(*pos)
        if sq is None:
            return
        piece = self.board.piece_at(sq)
        if self.selected is None:
            if piece and piece.color == self.human:
                self.selected = sq
            return
        move = chess.Move(self.selected, sq)
        if (self.board.piece_type_at(self.selected) == chess.PAWN and chess.square_rank(sq) in (0, 7)
                and chess.Move(self.selected, sq, promotion=chess.QUEEN) in self.board.legal_moves):
            self.promo = (self.selected, sq)   # abre el selector de pieza
            return
        if move in self.board.legal_moves:
            self.board.push(move)
            self.selected = None
            self.after_move()
        elif piece and piece.color == self.human:
            self.selected = sq
        else:
            self.selected = None

    def after_move(self):
        if self.board.is_game_over(claim_draw=True):
            out = self.board.outcome(claim_draw=True)
            reasons = {chess.Termination.CHECKMATE: "por jaque mate",
                       chess.Termination.STALEMATE: "por ahogado",
                       chess.Termination.INSUFFICIENT_MATERIAL: "por material insuficiente",
                       chess.Termination.THREEFOLD_REPETITION: "por triple repetición",
                       chess.Termination.FIFTY_MOVES: "por la regla de 50 jugadas"}
            self.result_detail = reasons.get(out.termination, "")
            if out.winner is None:
                self.result = "Tablas"
            else:
                self.result = "¡Ganaste!" if out.winner == self.human else "Gana la IA"
            return
        if self.board.turn != self.human:
            self.thinking = True
            threading.Thread(target=self.ai_move, args=(self.board.copy(), self.game_id), daemon=True).start()

    def ai_move(self, board, gid):
        res = self.searcher.best_move(board)
        if gid != self.game_id:      # la partida cambió mientras pensaba: se descarta
            return
        san = board.san(res.move)
        self.board.push(res.move)
        self.status = (f"IA: {san}   eval {res.score_text()}   prof. {res.depth}   "
                       f"{res.nodes} nodos   {res.seconds:.1f}s")
        self.thinking = False
        self.after_move()

    def undo(self):
        if self.thinking:
            return
        n = 2 if self.board.turn == self.human else 1
        for _ in range(min(n, len(self.board.move_stack))):
            self.board.pop()
        self.result, self.selected, self.promo = None, None, None
        if self.board.turn != self.human:
            self.after_move()

    # --------------------------------------------------------------- bucle
    def run(self):
        t = 0.0
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    return
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self.menu_click(ev.pos) if self.state == "menu" else self.game_click(ev.pos)
                if ev.type == pygame.KEYDOWN:
                    if self.state == "menu":
                        if ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                            self.start_game()
                    elif ev.key == pygame.K_u:
                        self.undo()
                    elif ev.key == pygame.K_n:
                        self.new_game()
                    elif ev.key == pygame.K_f:
                        self.flipped = not self.flipped
                    elif ev.key in (pygame.K_m, pygame.K_ESCAPE):
                        self.go_menu()
            if self.state == "menu":
                self.draw_menu(t)
            else:
                self.draw_game()
            pygame.display.flip()
            t += self.clock.tick(60) / 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--color", choices=["white", "black"], default="white", help="color preseleccionado en el menú")
    p.add_argument("--engine", choices=["red", "clasico"], default="red", help="rival preseleccionado en el menú")
    p.add_argument("--model", default="models/value_net.pt")
    p.add_argument("--depth", type=int, default=None, help="fuerza una profundidad (ignora la dificultad)")
    p.add_argument("--time", type=float, default=None, help="fuerza segundos por jugada (ignora la dificultad)")
    App(p.parse_args()).run()


if __name__ == "__main__":
    main()
