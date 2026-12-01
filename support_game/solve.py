"""Who can force what in k-site-restricted quantum tic-tac-toe, by backward induction on the support game.

See qttt_support.py for the reduction. Each GOAL below is a property of the final support. One player (the
"prover") tries to force it and the other tries to stop it. Every property is decided exactly by exhaustive search
of the finite support game (with symmetry reduction and memoisation).

How to read the answers
-----------------------
By default both players play generic amplitudes, so no board ever cancels by interference.
A player can always choose its amplitudes generically (it sees the state before moving), so:
    * "yes" means the prover can force the goal provided the opponent does not use destructive interference;
    * "no"  means the opponent can stop the prover provided the prover does not use destructive interference.
With --cancel x / o / both, that player may also delete any subset of the boards its move reaches by >= 2 paths.
That is more than real amplitudes can do, so
    * "yes" with the OPPONENT cancelling is a proof: no use of phases by the opponent can stop the prover;
    * "no" with the PROVER cancelling is a proof: no use of phases by the prover can force the goal.
--robust runs exactly these two checks for each goal and prints "yes", "no", or "?" (the answer depends on
how much cancellation real amplitudes allow).

Examples (run from anywhere):
    python solve.py                          # 2-site vs 2-site, both rule schemes side by side
    python solve.py --kx 1 --ko 1            # classical tic-tac-toe: a draw
    python solve.py --kx 2 --ko 1 --rule live --openings
    python solve.py --kx 2 --ko 2 --robust
"""
import argparse
import sys
import time
from dataclasses import dataclass

from qttt_support import (DRAW, LIVE, O, O_WIN, RULES, START, SYMMETRIES, X, X_WIN, apply_move, canonical,
                          mark_for, moves, status)

sys.setrecursionlimit(10_000)


@dataclass(frozen=True)
class Goal:
    prover: int          # X or O
    description: str
    forbidden: frozenset  # final statuses that must not occur
    required: str = None  # a final status that must occur at least once (None: no requirement)


GOALS = {
    "x_wins":     Goal(X, "X: payoff = +1",                frozenset({O_WIN, DRAW}), X_WIN),
    "x_positive": Goal(X, "X: payoff > 0 for any weights", frozenset({O_WIN}), X_WIN),
    "x_nonneg":   Goal(X, "X: payoff >= 0",                frozenset({O_WIN})),
    "x_some_win": Goal(X, "X: some X-win survives",        frozenset(), X_WIN),
    "o_some_win": Goal(O, "O: some O-win survives",        frozenset(), O_WIN),
    "o_nonpos":   Goal(O, "O: payoff <= 0",                frozenset({X_WIN})),
    "o_negative": Goal(O, "O: payoff < 0 for any weights", frozenset({X_WIN}), O_WIN),
    "o_wins":     Goal(O, "O: payoff = -1",                frozenset({X_WIN, DRAW}), O_WIN),
}


def verdict(goal, position):
    """True/False if the goal is already decided, None if it still depends on future play.

    Frozen boards can never disappear, so a forbidden frozen board decides the goal at once,
    and so does a required one when nothing is forbidden.
    """
    statuses = {status(b) for b in position}
    if statuses & goal.forbidden:
        return False
    if LIVE in statuses:
        if not goal.forbidden and goal.required in statuses:
            return True
        return None
    return goal.required is None or goal.required in statuses


class Solver:
    """Backward induction for kx-site X against ko-site O under one rule scheme.

    cancel: the players ("x", "o") allowed to delete boards reached by >= 2 paths (see module docstring).
    """

    def __init__(self, kx, ko, rule="all", cancel=()):
        self.rule = rule
        self.moves = {X: moves(kx), O: moves(ko)}
        self.may_cancel = {X: "x" in cancel, O: "o" in cancel}
        self.cache = {}

    def successors(self, position, ply):
        """[(move S, [positions it can lead to])] over all legal moves of the player to move."""
        mark = mark_for(ply)
        out = []
        for S in self.moves[mark]:
            reachable = apply_move(position, S, mark, self.rule, self.may_cancel[mark])
            if reachable:
                out.append((S, reachable))
        return out

    def forces(self, name, position=START, ply=0):
        """Can the goal's prover force it from this position, with this player to move?"""
        goal = GOALS[name]
        v = verdict(goal, position)
        if v is not None:
            return v
        key = (name, canonical(position), ply)
        if key in self.cache:
            return self.cache[key]
        options = self.successors(position, ply)
        assert options, "a player with a live board always has a legal classical move"
        results = (self.forces(name, nxt, ply + 1) for _, reachable in options for nxt in reachable)
        # the prover picks a move (and, if allowed to cancel, which outcome); the opponent must be beaten by all
        result = any(results) if mark_for(ply) == goal.prover else all(results)
        self.cache[key] = result
        return result

    def good_moves(self, name, position=START, ply=0):
        """The prover's moves from this position that keep the goal forced (call with the prover to move)."""
        return [S for S, reachable in self.successors(position, ply)
                if any(self.forces(name, nxt, ply + 1) for nxt in reachable)]


def fmt_move(S):
    return str(S[0]) if len(S) == 1 else "{" + ",".join(map(str, S)) + "}"


def up_to_symmetry(move_list):
    """Keep one move from each symmetry class (for opening moves, where the empty board is symmetric)."""
    return [S for S in move_list if S == min(tuple(sorted(p[i] for i in S)) for p in SYMMETRIES)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kx", type=int, default=2, help="max squares per X move (1 = classical)")
    ap.add_argument("--ko", type=int, default=2, help="max squares per O move (1 = classical)")
    ap.add_argument("--rule", default="both", choices=list(RULES) + ["both"],
                    help="illegal move = annihilates all boards ('all', scheme 1) "
                         "or all live boards ('live', scheme 2)")
    ap.add_argument("--cancel", default="none", choices=["none", "x", "o", "both"],
                    help="who may delete boards reached by >= 2 paths (over-generous interference)")
    ap.add_argument("--goals", default=",".join(GOALS), help="comma-separated subset of: " + ", ".join(GOALS))
    ap.add_argument("--robust", action="store_true",
                    help="for each goal: 'yes' if forced even when the opponent may cancel, 'no' if not forced even "
                         "when the prover may cancel, '?' otherwise (overrides --cancel)")
    ap.add_argument("--openings", action="store_true", help="also list X's good first moves for X's goals")
    args = ap.parse_args()

    rules = list(RULES) if args.rule == "both" else [args.rule]
    names = [g for g in args.goals.split(",") if g]
    for g in names:
        if g not in GOALS:
            ap.error(f"unknown goal {g!r}")

    solvers = {}

    def solver(rule, cancel):
        if (rule, cancel) not in solvers:
            solvers[rule, cancel] = Solver(args.kx, args.ko, rule, cancel)
        return solvers[rule, cancel]

    def answer(rule, name):
        """Returns (answer, solver whose strategy backs a 'yes')."""
        if not args.robust:
            s = solver(rule, {"none": (), "x": ("x",), "o": ("o",), "both": ("x", "o")}[args.cancel])
            return ("yes" if s.forces(name) else "no"), s
        prover, opponent = ("x", "o") if GOALS[name].prover == X else ("o", "x")
        s = solver(rule, (opponent,))
        if s.forces(name):
            return "yes", s
        return ("no" if not solver(rule, (prover,)).forces(name) else "?"), None

    mode = "robust (yes/no survive over-generous cancellation)" if args.robust else f"cancellation by: {args.cancel}"
    print(f"{args.kx}-site X vs {args.ko}-site O, {mode}")
    print(f"  {'goal':32s}" + "".join(f"  rule={r:<5s}" for r in rules))
    t0 = time.time()
    for name in names:
        answers = {r: answer(r, name) for r in rules}
        print(f"  {GOALS[name].description:32s}" + "".join(f"  {a:<10s}" for a, _ in answers.values()), flush=True)
        if args.openings and GOALS[name].prover == X:
            for r, (a, s) in answers.items():
                if a == "yes":
                    good = up_to_symmetry(s.good_moves(name))
                    print(f"      rule={r}: good X openings (up to symmetry) " + " ".join(map(fmt_move, good)))
    stored = sum(len(s.cache) for s in solvers.values())
    print(f"  ({time.time() - t0:.1f}s, {stored:,} positions stored)")


if __name__ == "__main__":
    main()
