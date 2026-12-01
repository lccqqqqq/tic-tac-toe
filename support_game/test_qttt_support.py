"""Tests for the support-game reduction and solver.  Run:  python test_qttt_support.py   (or: pytest)

The key test, test_support_matches_amplitudes, plays random games with actual complex amplitudes and checks
that the set of boards with nonzero amplitude is exactly what the support game predicts.
"""
import cmath
import math
import random

from qttt_support import (EMPTY, EMPTY_BOARD, LIVE, O, START, X, X_WIN, apply_move, canonical, is_live, mark_for,
                          status)
from solve import Solver


def board(s):
    """'XO.......' -> board tuple."""
    return tuple({"X": X, "O": O, ".": EMPTY}[c] for c in s)


# ---- exact amplitude simulation of the quantum game -----------------------------------------------------------------
def quantum_move(state, amps, mark):
    """state: {board: complex amplitude}; amps: {square: complex}. Returns the new (unnormalised) state."""
    new = {}
    for b, psi in state.items():
        if not is_live(b):
            new[b] = new.get(b, 0) + psi
            continue
        for i, a in amps.items():
            if b[i] == EMPTY:
                c = b[:i] + (mark,) + b[i + 1:]
                new[c] = new.get(c, 0) + psi * a
    return {b: psi for b, psi in new.items() if abs(psi) > 1e-12}


def random_move(rng, k):
    S = tuple(sorted(rng.sample(range(9), rng.randint(1, k))))
    raw = {i: rng.uniform(0.1, 1) * cmath.exp(2j * math.pi * rng.random()) for i in S}
    norm = math.sqrt(sum(abs(a) ** 2 for a in raw.values()))
    return S, {i: a / norm for i, a in raw.items()}


# ---- tests ------------------------------------------------------------------------------------------------------
def test_support_matches_amplitudes():
    """Generic amplitudes: the support of the true quantum state follows apply_move exactly (rule 'all' = as coded)."""
    rng = random.Random(0)
    for _ in range(300):
        state, support = {EMPTY_BOARD: 1}, START
        for ply in range(9):
            while True:
                S, amps = random_move(rng, rng.choice([1, 2, 3, 9]))
                new_state = quantum_move(state, amps, mark_for(ply))
                predicted = apply_move(support, S, mark_for(ply), "all")
                if not new_state:                    # zero state: must be illegal under scheme 1
                    assert predicted == []
                    continue
                assert predicted == [frozenset(new_state)]
                break
            state, support = new_state, predicted[0]


def test_tuned_cancellation_is_covered():
    """Destructive interference: after X{0,2}, O4 the board X0 X2 O4 can be reached by two paths.
    X{0,2,6} with opposite signs on 0 and 2 cancels it. The over-generous cancellation option must include this."""
    r = 1 / math.sqrt(2)
    state = quantum_move({EMPTY_BOARD: 1}, {0: r, 2: r}, X)
    state = quantum_move(state, {4: 1}, O)
    state = quantum_move(state, {0: 0.5, 2: -0.5, 6: r}, X)
    assert set(state) == {board("X...O.X.."), board("..X.O.X..")}
    support = START
    for S, mark in [((0, 2), X), ((4,), O)]:
        support = apply_move(support, S, mark)[0]
    generic = apply_move(support, (0, 2, 6), X)
    assert generic == [frozenset(state) | {board("X.X.O....")}]      # generic phases: all three boards survive
    assert frozenset(state) in apply_move(support, (0, 2, 6), X, may_cancel=True)


def test_zero_state_is_illegal_in_both_schemes():
    pos = frozenset([board("X........")])
    for rule in ("all", "live"):
        assert apply_move(pos, (0,), O, rule) == []
        assert apply_move(pos, (0, 1), O, rule) == [frozenset([board("XO.......")])]   # partial deletion is fine


def test_the_two_schemes_differ_on_wiping_out_live_boards():
    """A frozen X-win next to a live board. X plays only on squares taken on the live board:
    scheme 1 allows it (only the X-win survives), scheme 2 forbids it."""
    won, live = board("XXXOO...."), board("XOXO.....")
    assert status(won) == X_WIN and status(live) == LIVE
    pos = frozenset([won, live])
    assert apply_move(pos, (0, 1), X, "all") == [frozenset([won])]
    assert apply_move(pos, (0, 1), X, "live") == []
    assert apply_move(pos, (0, 4), X, "live") == [frozenset([won, board("XOXOX....")])]


def test_finishing_a_board_counts_as_keeping_it():
    """Scheme 2 forbids deleting all live boards, not turning them into wins."""
    pos = frozenset([board("XX.OO....")])
    assert apply_move(pos, (2,), X, "live") == [frozenset([board("XXXOO....")])]


def test_canonical_is_symmetry_invariant():
    a = frozenset([board("X...O....")])
    b = frozenset([board("..X.O....")])
    assert canonical(a) == canonical(b)


def test_classical_game_is_a_draw():
    for rule in ("all", "live"):
        s = Solver(1, 1, rule)
        assert s.forces("x_nonneg") and s.forces("o_nonpos")
        assert not s.forces("x_some_win") and not s.forces("o_some_win")


def test_two_site_x_against_classical_o():
    assert Solver(2, 1, "all").forces("x_wins")          # scheme 1: X forces a certain win
    assert not Solver(2, 1, "live").forces("x_wins")     # scheme 2: no longer
    assert Solver(2, 1, "live").forces("x_positive")     # ... but still payoff > 0 for any weights


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print(f"ok  {name}")
    print(f"all {len(tests)} tests passed")
