"""
N-Puzzle AI implementation using A* search and Manhattan distance.

Change BOARD_SIZE below to
use a different N x N puzzle (for example, 3 means the 8-puzzle).

"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import random
from typing import Iterable, Optional


BOARD_SIZE = 3
SCRAMBLE_MOVES = 30
MAX_EXPANSIONS = 500_000

State = tuple[int, ...]


@dataclass(frozen=True)
class SearchResult:
    """Result returned by the A* solver."""

    solved: bool
    path: tuple[State, ...]
    moves: tuple[str, ...]
    expanded_nodes: int
    max_frontier: int
    message: str


def goal_state(size: int = BOARD_SIZE) -> State:
    """Return the standard goal state: 1..N²-1 followed by the blank (0)."""
    if size < 2:
        raise ValueError("Board size must be at least 2.")
    return tuple(range(1, size * size)) + (0,)


def validate_state(state: Iterable[int], size: int = BOARD_SIZE) -> State:
    """Validate and normalize a board state."""
    normalized = tuple(state)
    expected = size * size
    if len(normalized) != expected:
        raise ValueError(f"Expected {expected} entries for a {size}x{size} board.")
    if set(normalized) != set(range(expected)):
        raise ValueError(f"State must contain every value from 0 to {expected - 1} exactly once.")
    return normalized


def inversion_count(state: State) -> int:
    """Count inversions, ignoring the blank tile (0)."""
    values = [value for value in state if value != 0]
    return sum(
        1
        for index, value in enumerate(values)
        for following in values[index + 1 :]
        if value > following
    )


def is_solvable(state: Iterable[int], size: int = BOARD_SIZE) -> bool:
    """Return whether a state can reach the standard goal configuration."""
    board = validate_state(state, size)
    inversions = inversion_count(board)

    if size % 2 == 1:
        return inversions % 2 == 0

    blank_row_from_bottom = size - (board.index(0) // size)
    return (inversions + blank_row_from_bottom) % 2 == 1


def get_neighbors(state: State, size: int = BOARD_SIZE) -> list[tuple[State, str]]:
    """Return legal neighboring states and the tile movement description.

    Move descriptions name the numbered tile and the direction in which
    that tile moves into the blank space.
    """
    blank = state.index(0)
    row, column = divmod(blank, size)
    neighbors: list[tuple[State, str]] = []

    # (row change, column change, direction of the numbered tile)
    candidates = [
        (-1, 0, "Down"),
        (1, 0, "Up"),
        (0, -1, "Right"),
        (0, 1, "Left"),
    ]

    for dr, dc, tile_direction in candidates:
        new_row, new_column = row + dr, column + dc
        if 0 <= new_row < size and 0 <= new_column < size:
            tile_index = new_row * size + new_column
            tile = state[tile_index]
            updated = list(state)
            updated[blank], updated[tile_index] = updated[tile_index], updated[blank]
            neighbors.append((tuple(updated), f"Tile {tile} -> {tile_direction}"))

    return neighbors


def manhattan_distance(state: State, size: int = BOARD_SIZE) -> int:
    """Calculate the sum of Manhattan distances for all numbered tiles."""
    distance = 0
    for index, tile in enumerate(state):
        if tile == 0:
            continue
        current_row, current_column = divmod(index, size)
        goal_index = tile - 1
        goal_row, goal_column = divmod(goal_index, size)
        distance += abs(current_row - goal_row) + abs(current_column - goal_column)
    return distance


def solve_puzzle(
    start: Iterable[int],
    size: int = BOARD_SIZE,
    max_expansions: Optional[int] = MAX_EXPANSIONS,
) -> SearchResult:
    """Solve an N-puzzle with A* search and the Manhattan-distance heuristic.

    Returns the sequence of board states from start to goal. If the state is
    unsolvable or the expansion limit is reached, ``solved`` is False.
    """
    initial = validate_state(start, size)
    target = goal_state(size)

    if initial == target:
        return SearchResult(True, (initial,), (), 0, 1, "Puzzle is already solved.")

    if not is_solvable(initial, size):
        return SearchResult(False, (), (), 0, 0, "This puzzle configuration is not solvable.")

    sequence = itertools.count()
    initial_h = manhattan_distance(initial, size)
    frontier: list[tuple[int, int, int, int, State]] = [
        (initial_h, initial_h, next(sequence), 0, initial)
    ]
    cost_so_far: dict[State, int] = {initial: 0}
    parent: dict[State, tuple[State, str]] = {}
    expanded = 0
    max_frontier = 1

    while frontier:
        _, _, _, popped_cost, current = heapq.heappop(frontier)
        if popped_cost != cost_so_far.get(current):
            continue
        current_cost = popped_cost

        if current == target:
            states: list[State] = [current]
            moves: list[str] = []
            while current in parent:
                previous, move_description = parent[current]
                moves.append(move_description)
                states.append(previous)
                current = previous
            states.reverse()
            moves.reverse()
            return SearchResult(
                True,
                tuple(states),
                tuple(moves),
                expanded,
                max_frontier,
                "Solution found.",
            )

        expanded += 1
        if max_expansions is not None and expanded > max_expansions:
            return SearchResult(
                False, (), (), expanded, max_frontier,
                f"Search stopped after reaching the limit of {max_expansions:,} expanded nodes.",
            )

        for neighbor, move_description in get_neighbors(current, size):
            new_cost = current_cost + 1
            if new_cost >= cost_so_far.get(neighbor, float("inf")):
                continue

            cost_so_far[neighbor] = new_cost
            parent[neighbor] = (current, move_description)
            heuristic = manhattan_distance(neighbor, size)
            priority = new_cost + heuristic
            heapq.heappush(
                frontier,
                (priority, heuristic, next(sequence), new_cost, neighbor),
            )

        max_frontier = max(max_frontier, len(frontier))

    return SearchResult(False, (), (), expanded, max_frontier, "No solution was found.")


def scramble_state(
    size: int = BOARD_SIZE,
    steps: int = SCRAMBLE_MOVES,
    seed: Optional[int] = None,
) -> State:
    """Create a solvable puzzle by making legal random moves from the goal."""
    rng = random.Random(seed)
    current = goal_state(size)
    previous: Optional[State] = None

    for _ in range(max(0, steps)):
        options = [state for state, _ in get_neighbors(current, size) if state != previous]
        next_state = rng.choice(options)
        previous, current = current, next_state

    return current


def format_board(state: Iterable[int], size: int = BOARD_SIZE) -> str:
    """Return a neatly aligned text representation of a board."""
    board = validate_state(state, size)
    width = len(str(size * size - 1))
    separator = "+".join(["-" * (width + 2)] * size)
    rows = []
    for row in range(size):
        values = board[row * size : (row + 1) * size]
        rows.append(" | ".join((" " * width if value == 0 else str(value).rjust(width)) for value in values))
    return (f"\n {separator} \n ").join(rows)


def run_terminal_demo() -> None:
    """Scramble, solve and print the solution path in the terminal."""
    size = BOARD_SIZE
    start = scramble_state(size, SCRAMBLE_MOVES)
    print(f"N-Puzzle AI | Board: {size}x{size}")
    print("Initial board:")
    print(format_board(start, size))
    print("\nSolving with A* (Manhattan distance)...")

    result = solve_puzzle(start, size)
    print(result.message)
    print(f"Expanded nodes: {result.expanded_nodes:,}")
    print(f"Maximum frontier size: {result.max_frontier:,}")

    if result.solved:
        print(f"Solution length: {len(result.moves)} moves")
        for step, state in enumerate(result.path):
            print(f"\nStep {step}")
            if step:
                print(result.moves[step - 1])
            print(format_board(state, size))


if __name__ == "__main__":
    run_terminal_demo()
