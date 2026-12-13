"""
Dynamic N x N Tic-Tac-Toe with an AI opponent.

Change BOARD_SIZE below to change the board dimensions. The win condition
updates automatically: a player must connect BOARD_SIZE marks in a line.

"""

from __future__ import annotations

import random
import sys
import time
from typing import Iterator, Optional, Sequence


BOARD_SIZE = 3
WIN_LENGTH = BOARD_SIZE

PLAYER_X = "X"
PLAYER_O = "O"
EMPTY = " "

# Delay between moves in the terminal demonstration (seconds).
DEMO_DELAY_SECONDS = 0.45

AI_MISTAKE_CHANCE = 0.20


Board = list[list[str]]
Move = tuple[int, int]


def create_board(size: int = BOARD_SIZE) -> Board:
    """Return an empty square board of the requested size."""
    if size < 1:
        raise ValueError("Board size must be at least 1.")
    return [[EMPTY for _ in range(size)] for _ in range(size)]


def board_size(board: Board) -> int:
    """Return the board size and verify that the board is square."""
    size = len(board)
    if size == 0 or any(len(row) != size for row in board):
        raise ValueError("The board must be a non-empty square matrix.")
    return size


def available_moves(board: Board) -> list[Move]:
    """Return all currently empty board positions, in row-major order."""
    size = board_size(board)
    return [
        (row, col)
        for row in range(size)
        for col in range(size)
        if board[row][col] == EMPTY
    ]


def apply_move(board: Board, move: Move, mark: str) -> Board:
    """Return a new board after placing mark at move; the input is unchanged."""
    size = board_size(board)
    row, col = move

    if mark not in (PLAYER_X, PLAYER_O):
        raise ValueError("A mark must be 'X' or 'O'.")
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError("Move is outside the board.")
    if board[row][col] != EMPTY:
        raise ValueError("That position is already occupied.")

    updated = [line[:] for line in board]
    updated[row][col] = mark
    return updated


def _winning_lines(size: int) -> Iterator[list[Move]]:
    """Yield every row, column and the two main diagonals."""
    for row in range(size):
        yield [(row, col) for col in range(size)]

    for col in range(size):
        yield [(row, col) for row in range(size)]

    yield [(index, index) for index in range(size)]
    yield [(index, size - 1 - index) for index in range(size)]


def get_winning_cells(board: Board, mark: Optional[str] = None) -> list[Move]:
    """Return the first completed winning line, or an empty list if none exists."""
    size = board_size(board)
    for line in _winning_lines(size):
        line_mark = board[line[0][0]][line[0][1]]
        if line_mark == EMPTY or (mark is not None and line_mark != mark):
            continue
        if all(board[row][col] == line_mark for row, col in line):
            return line
    return []


def check_winner(board: Board) -> Optional[str]:
    """Return 'X' or 'O' when a player wins; otherwise return None."""
    winning_cells = get_winning_cells(board)
    if not winning_cells:
        return None
    row, col = winning_cells[0]
    return board[row][col]


def is_draw(board: Board) -> bool:
    """Return True when the board is full and neither player has won."""
    return check_winner(board) is None and not available_moves(board)


def game_result(board: Board) -> Optional[str]:
    """Return the winner mark, 'DRAW', or None while the game is ongoing."""
    winner = check_winner(board)
    if winner is not None:
        return winner
    if is_draw(board):
        return "DRAW"
    return None


def format_board(board: Board) -> str:
    """Return a readable terminal representation of the board."""
    size = board_size(board)
    cell_width = max(2, len(str(size * size)))
    rows: list[str] = []
    for row_index, row in enumerate(board):
        cells = [f"{value if value != EMPTY else '.':^{cell_width}}" for value in row]
        rows.append(" | ".join(cells))
        if row_index != size - 1:
            rows.append("-" * (size * (cell_width + 3) - 3))
    return "\n".join(rows)


def _minimax(
    board: Board,
    current_mark: str,
    ai_mark: str,
    opponent_mark: str,
    alpha: float,
    beta: float,
) -> int:
    """Optimal minimax search for the small, standard 3 x 3 game."""
    winner = check_winner(board)
    if winner == ai_mark:
        return 10 + len(available_moves(board))
    if winner == opponent_mark:
        return -10 - len(available_moves(board))
    if not available_moves(board):
        return 0

    if current_mark == ai_mark:
        best_score = -float("inf")
        for move in available_moves(board):
            next_board = apply_move(board, move, current_mark)
            score = _minimax(next_board, opponent_mark, ai_mark, opponent_mark, alpha, beta)
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if beta <= alpha:
                break
        return int(best_score)

    best_score = float("inf")
    for move in available_moves(board):
        next_board = apply_move(board, move, current_mark)
        score = _minimax(next_board, ai_mark, ai_mark, opponent_mark, alpha, beta)
        best_score = min(best_score, score)
        beta = min(beta, best_score)
        if beta <= alpha:
            break
    return int(best_score)


def _heuristic_score(board: Board, ai_mark: str, opponent_mark: str) -> int:
    """Score open lines for larger boards; higher values favour ai_mark."""
    size = board_size(board)
    score = 0

    for line in _winning_lines(size):
        values = [board[row][col] for row, col in line]
        ai_count = values.count(ai_mark)
        opponent_count = values.count(opponent_mark)

        # A line containing both marks cannot become a winning line.
        if ai_count and opponent_count:
            continue
        if ai_count:
            score += 5 ** ai_count
        elif opponent_count:
            score -= 5 ** opponent_count

    return score


def _choose_heuristic_move(
    board: Board,
    mark: str,
    opponent: str,
    mistake_chance: float,
) -> Move:
    """Choose a heuristic move for boards larger than 3 x 3.

    Immediate wins and necessary blocks are always prioritized. Otherwise,
    the agent may occasionally choose a lower-scoring move for variety.
    """
    size = board_size(board)
    moves = available_moves(board)
    if not moves:
        raise ValueError("No moves are available.")

    # Win immediately whenever possible.
    for move in moves:
        if check_winner(apply_move(board, move, mark)) == mark:
            return move

    # Otherwise, block an opponent's immediate winning move when possible.
    threatening_moves = [
        move
        for move in moves
        if check_winner(apply_move(board, move, opponent)) == opponent
    ]
    if threatening_moves:
        return threatening_moves[0]

    middle = (size - 1) / 2
    scored_moves: list[tuple[int, float, Move]] = []
    for move in moves:
        candidate = apply_move(board, move, mark)
        row, col = move
        center_preference = -(abs(row - middle) + abs(col - middle))
        scored_moves.append((
            _heuristic_score(candidate, mark, opponent),
            center_preference,
            move,
        ))

    best_score = max((score, center) for score, center, _ in scored_moves)
    best_moves = [
        move for score, center, move in scored_moves
        if (score, center) == best_score
    ]
    weaker_moves = [
        move for score, center, move in scored_moves
        if (score, center) < best_score
    ]

    if weaker_moves and random.random() < mistake_chance:
        return random.choice(weaker_moves)
    return random.choice(best_moves)


def choose_best_move(
    board: Board,
    mark: str,
    mistake_chance: Optional[float] = None,
) -> Optional[Move]:
    """Select an AI move for mark.

    The 3 x 3 game uses minimax with alpha-beta pruning. When the best outcome
    is a draw, the agent may deliberately select a weaker move according to
    ``mistake_chance`` so AI-vs-AI demonstrations do not always end in draws.
    Forced wins are never intentionally abandoned. Larger boards use immediate
    win/block checks followed by an open-line heuristic and the same controlled
    imperfection. The larger-board strategy is not guaranteed to play perfectly.

    Pass ``mistake_chance=0.0`` for fully optimal 3 x 3 play, or omit it to use
    the module-level AI_MISTAKE_CHANCE setting.
    """

    if mark not in (PLAYER_X, PLAYER_O):
        raise ValueError("A mark must be 'X' or 'O'.")

    if mistake_chance is None:
        mistake_chance = AI_MISTAKE_CHANCE
    if not 0.0 <= mistake_chance <= 1.0:
        raise ValueError("mistake_chance must be between 0.0 and 1.0.")

    moves = available_moves(board)
    if not moves or game_result(board) is not None:
        return None

    opponent = PLAYER_O if mark == PLAYER_X else PLAYER_X

    if board_size(board) == 3:
        scored_moves: list[tuple[int, Move]] = []
        for move in moves:
            candidate = apply_move(board, move, mark)
            score = _minimax(
                candidate,
                opponent,
                mark,
                opponent,
                -float("inf"),
                float("inf"),
            )
            scored_moves.append((score, move))

        best_score = max(score for score, _ in scored_moves)
        best_moves = [move for score, move in scored_moves if score == best_score]
        weaker_moves = [move for score, move in scored_moves if score < best_score]

        # In a drawable position, occasionally make a sub-optimal move. This
        # gives the opponent an opportunity to win instead of forcing a draw.
        # Never throw away a forced win, and do not worsen an already-lost game.
        if best_score == 0 and weaker_moves and random.random() < mistake_chance:
            return random.choice(weaker_moves)
        return random.choice(best_moves)

    return _choose_heuristic_move(board, mark, opponent, mistake_chance)


def _progress_bar(current: int, total: int, width: int = 24) -> str:
    """Build a compact progress bar for the terminal demonstration."""
    total = max(1, total)
    completed = min(current, total)
    filled = round(width * completed / total)
    return f"Progress: [{'#' * filled}{'.' * (width - filled)}] {completed}/{total}"


def _render_terminal_frame(lines: Sequence[str], previous_line_count: int = 0) -> int:
    """Render a frame, replacing the previous frame when stdout is interactive.

    ANSI cursor-control sequences move the cursor back to the start of the
    previous frame and clear its lines. Non-interactive output (for example,
    when redirected to a file) falls back to ordinary line-by-line printing.
    """
    if not sys.stdout.isatty():
        print("\n".join(lines), flush=True)
        return len(lines)

    if previous_line_count:
        # Move up to the first line of the previous frame without clearing
        # anything outside the area occupied by this game display.
        sys.stdout.write(f"\033[{previous_line_count}A\r")

    for line in lines:
        # ESC[2K clears only the current terminal line; it does not clear the
        # entire terminal screen.
        sys.stdout.write("\033[2K" + line + "\n")

    sys.stdout.flush()
    return len(lines)


def play_agent_vs_agent(
    size: int = BOARD_SIZE,
    delay: float = DEMO_DELAY_SECONDS,
) -> Board:
    """Run an AI-vs-AI match with an in-place terminal board display.

    In an interactive terminal, the same board is redrawn after every move.
    When output is redirected or captured, frames are printed normally so
    that the move history remains readable.
    """
    board = create_board(size)
    current_mark = PLAYER_X
    move_number = 1
    previous_line_count = 0
    last_move_text = "No moves yet"
    result_text = f"Agent {current_mark} is thinking..."

    def render() -> None:
        nonlocal previous_line_count
        frame = [
            "DYNAMIC N x N TIC-TAC-TOE  |  AGENT X vs AGENT O",
            f"Board: {size} x {size}  |  Win condition: {size} consecutive marks",
            f"Move: {move_number - 1}  |  Last move: {last_move_text}",
            "",
            *format_board(board).splitlines(),
            "",
            _progress_bar(move_number - 1, size * size),
            result_text,
        ]
        previous_line_count = _render_terminal_frame(frame, previous_line_count)

    render()

    while game_result(board) is None:
        move = choose_best_move(board, current_mark)
        if move is None:
            break

        board = apply_move(board, move, current_mark)
        row, col = move
        last_move_text = f"Agent {current_mark} -> row {row + 1}, column {col + 1}"

        result = game_result(board)
        if result == PLAYER_X or result == PLAYER_O:
            result_text = f"Agent {result} wins!"
            move_number += 1
            render()
            break
        if result == "DRAW":
            result_text = "The game is a draw!"
            move_number += 1
            render()
            break

        current_mark = PLAYER_O if current_mark == PLAYER_X else PLAYER_X
        move_number += 1
        result_text = f"Agent {current_mark} is thinking..."
        render()

        if delay > 0:
            time.sleep(delay)

    return board


if __name__ == "__main__":
    play_agent_vs_agent()
