"""
N-Queens solver using backtracking.

A solution is represented as a list where solution[row] is the column
containing the queen in that row (both indices are zero-based).

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

N = 16


@dataclass(frozen=True)
class SearchStep:
    """One event produced by the animated backtracking search."""

    action: str                  # try, reject, place, remove, solution, no_solution
    row: Optional[int]
    col: Optional[int]
    board: Tuple[int, ...]       # board[row] = queen column, or -1 if empty


def _validate_n(n: int) -> None:
    """Raise a clear error if n is not a positive integer."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("N must be a positive integer (1 or greater).")


def is_safe(board: List[int], row: int, col: int) -> bool:
    """Return True if a queen can be placed at (row, col).

    This function checks the queens already placed in earlier rows.
    Since the solver places one queen per row, row conflicts are avoided
    by construction.  Only column and diagonal conflicts need checking.
    """
    for previous_row in range(row):
        previous_col = board[previous_row]

        same_column = previous_col == col
        same_diagonal = abs(previous_col - col) == abs(previous_row - row)

        if same_column or same_diagonal:
            return False

    return True


def solve_n_queens(n: int = N) -> List[List[int]]:
    """Return all valid N-Queens solutions using backtracking.

    Each solution is a list of length n.  The value at index r gives the
    column occupied by the queen in row r.
    """
    _validate_n(n)

    solutions: List[List[int]] = []
    board = [-1] * n

    # These sets make conflict checks O(1) on average.
    used_columns = set()
    used_descending_diagonals = set()  # row - col
    used_ascending_diagonals = set()   # row + col

    def backtrack(row: int) -> None:
        if row == n:
            solutions.append(board.copy())
            return

        for col in range(n):
            descending = row - col
            ascending = row + col

            if (
                col in used_columns
                or descending in used_descending_diagonals
                or ascending in used_ascending_diagonals
            ):
                continue

            # Place a queen and mark its column and diagonals as occupied.
            board[row] = col
            used_columns.add(col)
            used_descending_diagonals.add(descending)
            used_ascending_diagonals.add(ascending)

            backtrack(row + 1)

            # Backtrack: undo the placement before trying the next column.
            board[row] = -1
            used_columns.remove(col)
            used_descending_diagonals.remove(descending)
            used_ascending_diagonals.remove(ascending)

    backtrack(0)
    return solutions


def first_solution(n: int = N) -> Optional[List[int]]:
    """Return the first solution, or None if no solution exists."""
    _validate_n(n)

    board = [-1] * n
    used_columns = set()
    used_descending_diagonals = set()
    used_ascending_diagonals = set()

    def backtrack(row: int) -> bool:
        if row == n:
            return True

        for col in range(n):
            descending = row - col
            ascending = row + col

            if (
                col in used_columns
                or descending in used_descending_diagonals
                or ascending in used_ascending_diagonals
            ):
                continue

            board[row] = col
            used_columns.add(col)
            used_descending_diagonals.add(descending)
            used_ascending_diagonals.add(ascending)

            if backtrack(row + 1):
                return True

            board[row] = -1
            used_columns.remove(col)
            used_descending_diagonals.remove(descending)
            used_ascending_diagonals.remove(ascending)

        return False

    return board.copy() if backtrack(0) else None


def iter_search_steps(n: int = N) -> Iterator[SearchStep]:
    """Yield events showing the first-solution backtracking search.

    Events are intended for a visualizer:
      - try:       examine a candidate square
      - reject:    candidate conflicts with an existing queen
      - place:     place a queen
      - remove:    remove a queen while backtracking
      - solution:  a complete solution has been found
      - no_solution: no valid arrangement exists for this N

    The generator stops after finding the first solution.
    """
    _validate_n(n)

    board = [-1] * n
    used_columns = set()
    used_descending_diagonals = set()
    used_ascending_diagonals = set()

    def backtrack(row: int) -> Iterator[SearchStep]:
        if row == n:
            yield SearchStep("solution", None, None, tuple(board))
            return True

        for col in range(n):
            yield SearchStep("try", row, col, tuple(board))

            descending = row - col
            ascending = row + col

            if (
                col in used_columns
                or descending in used_descending_diagonals
                or ascending in used_ascending_diagonals
            ):
                yield SearchStep("reject", row, col, tuple(board))
                continue

            board[row] = col
            used_columns.add(col)
            used_descending_diagonals.add(descending)
            used_ascending_diagonals.add(ascending)
            yield SearchStep("place", row, col, tuple(board))

            found = yield from backtrack(row + 1)
            if found:
                return True

            # No solution was found down this path: undo the queen.
            board[row] = -1
            used_columns.remove(col)
            used_descending_diagonals.remove(descending)
            used_ascending_diagonals.remove(ascending)
            yield SearchStep("remove", row, col, tuple(board))

        return False

    found_solution = yield from backtrack(0)
    if not found_solution:
        yield SearchStep("no_solution", None, None, tuple(board))


def format_solution(solution: List[int]) -> str:
    """Return a readable ASCII chessboard for a solution."""
    n = len(solution)
    lines = []
    for row in range(n):
        cells = ["Q" if solution[row] == col else "." for col in range(n)]
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main() -> None:
    """Print the first solution for the configured N."""
    solution = first_solution(N)

    print(f"N-Queens Problem (N = {N})")
    if solution is None:
        print("No solution exists for this board size.")
        return

    print("One valid solution:\n")
    print(format_solution(solution))
    print("\nQueen positions (row, column), using 1-based numbering:")
    for row, col in enumerate(solution, start=1):
        print(f"Queen {row}: ({row}, {col + 1})")


if __name__ == "__main__":
    main()
