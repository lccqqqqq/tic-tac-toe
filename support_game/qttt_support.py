"""Quantum tic-tac-toe reduced to a finite game on sets of classical boards (the "support game").

The quantum game
----------------
The state is a superposition of classical boards, sum_b psi_b |b>, starting from the empty board.
A move is a normalised vector a in C^9 (one amplitude per square). It acts linearly on each board b:

    live board b   ->  sum_i a_i |b + mark on i>, summed over the squares i that are empty in b
                        (a nonzero a_i on an occupied square simply deletes that branch)
    frozen board b ->  b unchanged      (frozen = already won, or full)

Boards reached by several paths add their amplitudes (interference). After 9 moves the payoff to X is
the Born-rule average of the classical payoffs (+1 X wins, -1 O wins, 0 draw) over the renormalised state.

The finite reduction
--------------------
Keep track only of WHICH boards have nonzero amplitude (the support of the state), not the amplitudes.
If a move has nonzero amplitude on the set of squares S, the new support is

    { frozen boards }  united with  { b + mark on i : b live, i in S, i empty in b },

as long as no board's amplitude cancels to zero. Cancellation needs a board reached by >= 2 paths AND
tuned amplitudes, so for generic amplitudes the support evolves exactly as above. A move is therefore just
a nonempty set of squares S, with |S| <= k for a k-site-restricted player, and the game becomes finite.

Statements like "no O-win board survives" (so X's payoff is >= 0 whatever the amplitudes) depend only on the
final support, so they can be decided by exhaustive backward induction on this finite game (see solve.py).

Illegal moves: the two rule schemes
-----------------------------------
A move "annihilates" a board when every branch of that board is deleted (all of its squares in S are taken).

    rule "all"   (scheme 1)  a move is illegal if it annihilates ALL boards, i.e. the new state is zero.
                             Frozen boards always survive, so this only bites when no board is frozen yet.
    rule "live"  (scheme 2)  a move is illegal if it annihilates all LIVE boards, i.e. there is a live board
                             but no live board keeps a descendant. This forbids, e.g., wiping out every live
                             board so that only an already-won board is left after renormalisation.

A descendant that the move itself turns into a win or a full board still counts as kept.
Everything else (partial deletion, interference, post-selection by renormalisation) is the same in both schemes.

Optional cancellation
---------------------
With may_cancel=True the mover may also delete ANY subset of the boards its move reaches by >= 2 paths.
That is more than real amplitudes allow (they can only cancel boards whose incoming contributions can be
made to sum to zero), so it is an over-generous model of destructive interference: see solve.py for how
it is used to make results robust.

Squares are numbered
    0 1 2
    3 4 5
    6 7 8
and a board is a 9-tuple with entries X = 1, O = -1, EMPTY = 0. X moves first (ply 0, 2, 4, 6, 8).
"""
import itertools
from functools import lru_cache

X, O, EMPTY = 1, -1, 0
X_WIN, O_WIN, DRAW, LIVE = "X_WIN", "O_WIN", "DRAW", "LIVE"
RULES = ("all", "live")

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),
         (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6))
EMPTY_BOARD = (EMPTY,) * 9
START = frozenset([EMPTY_BOARD])


def _symmetries():
    """The 8 symmetries of the square, each as a permutation of the squares."""
    rotate = (6, 3, 0, 7, 4, 1, 8, 5, 2)
    reflect = (2, 1, 0, 5, 4, 3, 8, 7, 6)
    out, p = [], tuple(range(9))
    for _ in range(4):
        out.append(p)
        out.append(tuple(p[reflect[i]] for i in range(9)))
        p = tuple(p[rotate[i]] for i in range(9))
    return tuple(out)


SYMMETRIES = _symmetries()


@lru_cache(maxsize=None)
def status(board):
    """X_WIN, O_WIN, DRAW (full, no line) or LIVE."""
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return X_WIN if board[a] == X else O_WIN
    return DRAW if EMPTY not in board else LIVE


def is_live(board):
    return status(board) == LIVE


def mark_for(ply):
    """X plays on even plies, O on odd plies."""
    return X if ply % 2 == 0 else O


def moves(k):
    """All moves of a k-site-restricted player: nonempty sets of at most k squares (k = 1 is classical)."""
    return [S for r in range(1, k + 1) for S in itertools.combinations(range(9), r)]


def apply_move(position, S, mark, rule="all", may_cancel=False):
    """All positions the mover can reach by playing a move with support S.

    position  : frozenset of boards (the support of the state)
    S         : tuple of squares with nonzero amplitude
    rule      : "all" or "live", which moves are illegal (see module docstring)
    may_cancel: if True, the mover may also delete any subset of the boards reached by >= 2 paths

    Returns a list of positions. Generic amplitudes give the first one. An empty list means the move is illegal.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    frozen, paths = set(), {}
    for b in position:
        if not is_live(b):
            frozen.add(b)
            continue
        for i in S:
            if b[i] == EMPTY:
                child = b[:i] + (mark,) + b[i + 1:]
                paths[child] = paths.get(child, 0) + 1

    deletable = [c for c, n in paths.items() if n >= 2]
    deletions = [()]
    if may_cancel:
        deletions += [d for r in range(1, len(deletable) + 1) for d in itertools.combinations(deletable, r)]

    had_live = any(is_live(b) for b in position)
    out = []
    for d in deletions:
        children = set(paths).difference(d)
        if rule == "all" and not frozen and not children:
            continue                     # scheme 1: the state would be zero
        if rule == "live" and had_live and not children:
            continue                     # scheme 2: every live board would be wiped out
        out.append(frozenset(frozen | children))
    return out


def canonical(position):
    """A key that is the same for positions related by a symmetry of the board."""
    return min(tuple(sorted(tuple(b[s[i]] for i in range(9)) for b in position)) for s in SYMMETRIES)

