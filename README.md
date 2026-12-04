# Jugador de ajedrez con aprendizaje supervisado + Minimax

Proyecto de Inteligencia Artificial. Una **red neuronal aprende a evaluar posiciones**
de ajedrez a partir de ejemplos, y un **algoritmo de búsqueda Minimax con poda alfa-beta**
usa esa evaluación para elegir la jugada.

```
posición ──► codificación (773 bits) ──► red neuronal ──► valor en [-1, 1]
                                                             ▲
jugada ◄── Negamax + alfa-beta (explora el árbol de jugadas) ┘ (evalúa las hojas)
```

## 1. Idea del método

| Componente | Qué hace | Archivo |
|---|---|---|
| Codificación | Convierte el tablero en un vector de 773 ceros/unos: 12 tipos de pieza × 64 casillas + 4 enroques + 1 al paso. Siempre desde el punto de vista de quien mueve (si mueven negras, se refleja el tablero). | `chess_ai/encoding.py` |
| Red de valor | Perceptrón multicapa 773 → 512 → 256 → 64 → 1 (ReLU, salida `tanh`). Predice qué tan buena es la posición para quien mueve. | `chess_ai/model.py` |
| Datos | Pares (posición, valor objetivo). Se obtienen de partidas reales (PGN), opcionalmente etiquetadas con Stockfish, o de partidas de autojuego. | `chess_ai/data.py` |
| Entrenamiento | Regresión supervisada, pérdida MSE, optimizador AdamW, *cosine LR*. Guarda el mejor modelo según validación y la curva de aprendizaje. | `train.py` |
| Búsqueda | Negamax + alfa-beta, profundización iterativa con tiempo límite, tabla de transposiciones, ordenación MVV-LVA y *killer moves*, quiescencia, extensión de jaque. | `chess_ai/search.py` |
| Evaluadores | `NeuralEvaluator` (la red), `ClassicalEvaluator` (material + tablas pieza-casilla, como línea base) y `RandomEvaluator`. | `chess_ai/evaluators.py` |

**¿Por qué es aprendizaje?** Nadie le programa a la red que una dama vale más que un peón
ni que el rey debe enrocarse: lo deduce de los ejemplos ajustando ~545 000 pesos por
descenso de gradiente.

## 2. Instalación

```powershell
pip install -r requirements.txt
```

## 3. Uso paso a paso

### a) Generar datos

Sin Internet (autojuego del motor clásico con jugadas aleatorias; ~5 min por 400 partidas):

```powershell
python generate_data.py selfplay --games 400 --out data/selfplay.npz
```

Con partidas reales (**recomendado para un jugador más fuerte**). Descarga un PGN, por ejemplo
la *Lichess Elite Database* (partidas de jugadores de 2400+) o la base mensual de
`database.lichess.org` (`.pgn.zst`, necesita `zstandard`):

```powershell
python generate_data.py pgn --pgn data/lichess_elite.pgn --min-elo 2200 --max-positions 1000000 --out data/elite.npz
```

Lo mejor: etiquetar cada posición con Stockfish (descárgalo de stockfishchess.org):

```powershell
python generate_data.py pgn --pgn data/lichess_elite.pgn --stockfish C:/stockfish/stockfish.exe --sf-depth 8 --max-positions 300000 --out data/sf.npz
```

### b) Entrenar

```powershell
python train.py --data data/selfplay.npz --epochs 15
```

Se pueden combinar varios conjuntos: `--data data/selfplay.npz data/elite.npz`.
Genera `models/value_net.pt`, `models/value_net_curve.png` (curva de aprendizaje
para el informe) y `models/value_net_history.json`.

### c) Evaluar (experimentos para el informe)

```powershell
python evaluate.py --a red --b aleatorio --games 20 --depth 2
```

```powershell
python evaluate.py --a red --b clasico --games 20 --depth 2
```

### d) Jugar

```powershell
python play_gui.py
```

Se abre la pantalla de inicio: eliges con qué color juegas (blancas, negras o al azar),
la dificultad y el rival (red neuronal o evaluador clásico), y pulsas **JUGAR**.

| Dificultad | Profundidad máxima | Tiempo por jugada |
|---|---|---|
| Fácil | 2 | 0,5 s |
| Normal | 4 | 2 s |
| Difícil | 6 | 5 s |

Controles: clic para mover · **U** deshacer · **N** nueva partida · **F** girar tablero ·
**M** o **Esc** volver al menú. Al coronar un peón aparece un selector para elegir dama,
torre, alfil o caballo (clic fuera para cancelar). Al terminar la partida puedes pedir
la revancha o volver al menú.

### e) Medir el Elo contra Stockfish

Stockfish (gratuito, stockfishchess.org) permite limitar su fuerza a un Elo concreto
(mínimo 1320). El script juega varias partidas contra cada nivel, con 10 aperturas
distintas y alternando colores, y calcula el *rendimiento Elo*.

Stockfish **no está incluido en el repositorio** (es un programa externo de ~80 MB).
Solo hace falta para medir el Elo y para `relabel_stockfish.py`; para jugar no se necesita.
Para usarlo, descarga `stockfish-windows-x86-64-universal.zip` desde
https://github.com/official-stockfish/Stockfish/releases y deja el ejecutable en
`engines/stockfish/stockfish-windows-x86-64-universal.exe`.

```powershell
python measure_elo.py --engine red --levels 1320 1500 --games 16
```

Las partidas quedan en `results/` en formato PGN, para revisarlas en cualquier visor.

## 4. Resultados de referencia (ya incluidos en `models/`)

Entrenado con ~44 000 posiciones de autojuego, 15 épocas, CPU (~1 min):

| Métrica | Valor |
|---|---|
| MSE de referencia (predecir siempre la media) | ≈ 0,54 |
| MSE de validación de la red | **0,030** |
| Red vs. aleatorio (profundidad 2) | 6 victorias / 0 tablas / 0 derrotas |
| Red vs. evaluador clásico (profundidad 2) | 0 / 0 / 6 |

Ejemplos de lo que aprendió la red (valor para quien mueve):

| Posición | Red | Clásico |
|---|---|---|
| Inicial | +0,10 | 0,00 |
| Blancas sin dama, mueven blancas | −0,68 | −0,98 |
| Negras sin dama, mueven negras | −0,68 | −0,98 |

**Interpretación:** con datos de autojuego la red solo puede *imitar* al evaluador clásico,
así que como mucho lo iguala. Para superarlo hay que entrenarla con conocimiento que el
clásico no tiene: partidas de jugadores fuertes o etiquetas de Stockfish (sección 3a).
Ese contraste es un buen experimento para el informe.

### Elo medido contra Stockfish 19 limitado (16 partidas por nivel)

| Motor | vs Stockfish 1320 | vs Stockfish 1500 | Rendimiento Elo |
|---|---|---|---|
| Red neuronal (1 s por jugada) | 3 V / 1 E / 12 D (22 %) | 0 V / 2 E / 14 D (6 %) | **≈ 1080** |
| Evaluador clásico (1 s por jugada) | 12 V / 1 E / 3 D (78 %) | 9 V / 1 E / 6 D (59 %) | ≈ 1560 |

Es una estimación con pocas partidas (margen de unos ±100 Elo). La red queda por
debajo de su "maestro" clásico, lo que confirma que aprender solo de autojuego del
motor clásico limita su fuerza.

### Mejora: cambiar de profesor (Stockfish)

Se mantuvieron las posiciones de autojuego (se añadieron 400 partidas más: ~83 000 en total),
pero las notas las puso **Stockfish a profundidad 8** en lugar del motor clásico
(`relabel_stockfish.py`, ~2 min). Misma red, mismo entrenamiento (15 épocas).

| Modelo | Profesor | Posiciones | vs SF 1320 | vs SF 1500 | Elo |
|---|---|---|---|---|---|
| Original (`value_net_original.pt`) | Motor clásico | 44 000 | 3 V / 1 E / 12 D | 0 V / 2 E / 14 D | ≈ 1080 |
| **Actual (`value_net.pt`)** | **Stockfish** | **83 000** | **6 V / 6 E / 4 D** | **1 V / 3 E / 12 D** | **≈ 1300** |

Cambiar solo los datos de entrenamiento subió unos **220 puntos de Elo**. Aún queda por
debajo del motor clásico (≈ 1560), sobre todo porque la red evalúa 5 veces más lento y
busca una jugada menos de profundidad.

## 5. Ideas para ampliar

- Comparar tamaño de datos (10k, 100k, 1M posiciones) frente a % de victorias.
- Comparar arquitecturas (`--hidden 256 64` frente a `--hidden 1024 512 128`).
- Iterar: generar autojuego con la propia red como evaluador y reentrenar
  (un primer paso hacia el aprendizaje por refuerzo tipo AlphaZero).
- Red convolucional sobre el tablero 8×8×12 en lugar de un MLP.

## 6. Estructura

```
Chess_Player/
├── chess_ai/
│   ├── encoding.py     # tablero -> vector
│   ├── model.py        # red neuronal
│   ├── evaluators.py   # red / clásico / aleatorio
│   ├── search.py       # Negamax + alfa-beta
│   └── data.py         # creación del dataset
├── generate_data.py    # CLI: genera datos
├── train.py            # CLI: entrena
├── evaluate.py         # CLI: partidas entre motores
├── measure_elo.py      # CLI: Elo contra Stockfish limitado
├── play_gui.py         # pantalla de inicio + tablero gráfico
├── engines/stockfish/  # Stockfish (solo para medir el Elo)
├── results/            # partidas y resultados de la medición
├── data/               # datasets .npz
└── models/             # modelos entrenados
```
