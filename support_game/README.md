# Quantum tic-tac-toe as a finite game: the support game

Exact results for *k*-site-restricted quantum tic-tac-toe, found by tracking **which classical boards are in the
superposition** instead of their amplitudes. That turns the continuous quantum game into a finite game, which is
solved exactly by backward induction.

The code is plain Python 3 (standard library only, no dependencies).

```bash
python solve.py --kx 2 --ko 2 --robust      # 2-site X vs 2-site O, both rule schemes
python test_qttt_support.py                 # tests (about 1 s)
```

---

## The quantum game

Squares are numbered

```
0 1 2
3 4 5
6 7 8
```

* **State.** A superposition of classical boards, `|ψ⟩ = Σ_b ψ_b |b⟩`, starting from the empty board.
* **Move.** A normalised vector `a ∈ C⁹`, one amplitude per square. In the *k-site-restricted* game at most *k*
  entries are nonzero (k = 1 is ordinary tic-tac-toe). Here X and O may have different limits `kx` and `ko`.
* **How a move acts.** Linearly, board by board:
  * a **live** board `b` goes to `Σ_i a_i |b + mark on i⟩`, summed over the squares `i` that are empty in `b`.
    A nonzero `a_i` on an occupied square simply deletes that branch;
  * a **frozen** board (already won, or full) is left unchanged.
* **Interference.** Branches that reach the same board add their amplitudes, so they can reinforce or cancel.
* **Payoff.** After 9 moves the state is renormalised and X gets the Born-rule average of the classical payoffs:
  +1 for an X win, −1 for an O win, 0 for a draw. The game is zero-sum.

## The reduction: keep track of boards, not amplitudes

Call the set of boards with nonzero amplitude the **support** of the state. If a move has nonzero amplitude on the
set of squares `S`, the new support is

```
{ frozen boards }  ∪  { b + mark on i  :  b live,  i ∈ S,  i empty in b }
```

unless some board's amplitude cancels to exactly zero. Cancellation needs a board reached by at least two paths
*and* finely tuned amplitudes. A player chooses its amplitudes after seeing the state, so it can always avoid
cancellation by choosing them generically. With generic amplitudes a move is just a nonempty set of at most *k*
squares, and the game becomes **finite**.

Many questions about the payoff depend only on the final support. For example, "no board with an O win survives"
means X's payoff is ≥ 0 *whatever the amplitudes are*. Such questions are decided exactly by backward induction over
the finite game, using the 8 symmetries of the board and memoisation.

### Interference, handled conservatively

Destructive interference is not ignored. With `--cancel x`, `o` or `both`, that player may, on each of its moves,
delete **any** subset of the boards its move reaches by two or more paths. Real amplitudes cannot do more than this
(usually they can do less), so this over-estimates the player's power:

* **"yes" with the opponent cancelling** is a proof: no use of phases by the opponent stops the prover.
* **"no" with the prover cancelling** is a proof: no use of phases by the prover forces the goal.

`--robust` runs exactly these two checks for every goal and prints `yes`, `no`, or `?` (the answer would depend on how
much cancellation real amplitudes allow).

## The two rule schemes

The rule schemes differ only in which moves are **illegal**. A move *annihilates* a board when every branch of that
board is deleted, i.e. every square of `S` is already taken on that board.

| `--rule` | scheme | a move is illegal if it annihilates ... |
|---|---|---|
| `all`  | 1 | **all boards** (the new state would be zero) |
| `live` | 2 | **all live boards** (some board is live, but no live board keeps a descendant) |

Scheme 1 is the minimal rule needed for the state to make sense. Frozen boards always survive, so it only bites
before any board is frozen. Scheme 2 also forbids wiping out every live board when a frozen board exists.

Example: the position below holds a board X has already won and a live board. X now plays on squares {0, 1}, which
are both taken on the live board:

```
X X X     X O X                          X X X
O O .  +  O X O   --- X plays {0,1} -->  O O .     scheme 1: legal; after renormalising, X wins with certainty
. . .     . . .                          . . .     scheme 2: illegal, the only live board would be wiped out
```

In both schemes, partial deletion (some live boards deleted, others kept) is legal. A live board that the move turns
into a win or a draw still counts as kept.

## Goals

Each goal is a property of the final support that one player (the *prover*) tries to force:

| goal | prover | final support | meaning for X's payoff |
|---|---|---|---|
| `x_wins`     | X | only X-wins                  | = +1 |
| `x_positive` | X | no O-win, at least one X-win | > 0 for every choice of amplitudes |
| `x_nonneg`   | X | no O-win                     | ≥ 0 for every choice of amplitudes |
| `x_some_win` | X | at least one X-win           | an X win has nonzero probability |
| `o_some_win` | O | at least one O-win           | an O win has nonzero probability |
| `o_nonpos`   | O | no X-win                     | ≤ 0 for every choice of amplitudes |
| `o_negative` | O | no X-win, at least one O-win | < 0 for every choice of amplitudes |
| `o_wins`     | O | only O-wins                  | = −1 |

## Usage

```bash
python solve.py [--kx KX] [--ko KO] [--rule {all,live,both}] [--cancel {none,x,o,both}] [--robust]
                [--goals g1,g2,...] [--openings]
```

| option | default | |
|---|---|---|
| `--kx`, `--ko` | 2, 2 | max squares per move for X and O (1 = classical) |
| `--rule` | `both` | `all` (scheme 1), `live` (scheme 2), or both side by side |
| `--cancel` | `none` | who may cancel boards reached by ≥ 2 paths |
| `--robust` | off | print only answers that are proofs either way (`?` otherwise); overrides `--cancel` |
| `--goals` | all 8 | comma-separated subset of the goal names above |
| `--openings` | off | list X's first moves that force each X goal, up to symmetry |

Example:

```text
$ python solve.py --kx 2 --ko 1 --robust --openings --goals x_wins,x_positive
2-site X vs 1-site O, robust (yes/no survive over-generous cancellation)
  goal                              rule=all    rule=live
  X: payoff = +1                    yes         no
      rule=all: good X openings (up to symmetry) 0 4 {0,4} {0,8}
  X: payoff > 0 for any weights     yes         yes
      rule=all: good X openings (up to symmetry) 0 4 {0,4} {0,8}
      rule=live: good X openings (up to symmetry) 0 4 {0,8}
```

The same functions can be used from Python:

```python
from qttt_support import START, apply_move, X
from solve import Solver

s = Solver(kx=2, ko=2, rule="live", cancel=("o",))
s.forces("x_nonneg")               # True
s.good_moves("x_nonneg")           # X's first moves that keep it forced
apply_move(START, (0, 4), X)       # [frozenset({X on 0, X on 4})]
```

## Results

All entries are from `--robust`, so each `yes` and `no` is a proof, not just a statement about generic amplitudes.
Both rule schemes are shown as `scheme 1 / scheme 2` when they differ.

| goal | 1 v 1 (classical) | 1 v 2 | 2 v 1 | 2 v 2 |
|---|---|---|---|---|
| X: payoff = +1                | no  | no  | **yes / no** | no  |
| X: payoff > 0 for any weights | no  | no  | yes | no  |
| X: payoff ≥ 0                 | yes | yes | yes | yes |
| X: some X-win survives        | no  | no  | yes | yes |
| O: some O-win survives        | no  | no  | no  | no  |
| O: payoff ≤ 0                 | yes | yes | no  | no  |
| O: payoff < 0 for any weights | no  | no  | no  | no  |
| O: payoff = −1                | no  | no  | no  | no  |

What this says:

* **Classical (1 v 1):** a draw, as it should be.
* **1 v 2:** a classical X still never loses against a 2-site O, and O can still stop every X win. The value is exactly 0.
* **2 v 1:** under scheme 1, a 2-site X forces a **certain win** against a classical O. This relies on wiping out
  every live board once some board is won (like the move in the example above). Scheme 2 forbids that, and X can no longer force
  +1, but it still forces payoff > 0 for every choice of amplitudes.
* **2 v 2:** X can guarantee payoff ≥ 0 and can always keep an X-win alive, but cannot force a certain win. Whether X
  can guarantee a strictly positive payoff depends on the amplitudes, which the support game does not see.

Running times on a laptop (Apple M1): 1 v 1, 1 v 2 and 2 v 1 take a few seconds; 2 v 2 with `--robust` takes about 20 s;
3 v 3 without cancellation takes about 3.5 minutes (it gives the same answers as 2 v 2 for generic amplitudes).
The number of moves grows like `C(9, k)` and cancellation enumerates subsets, so large *k* with `--cancel` gets slow.

## Files

| file | contents |
|---|---|
| `qttt_support.py` | the game: boards, symmetries, the support update `apply_move` with both rule schemes and optional cancellation |
| `solve.py` | backward induction (`Solver`), the goals, and the command-line interface |
| `test_qttt_support.py` | tests, including random games played with real complex amplitudes to check that the true support always matches `apply_move` |
