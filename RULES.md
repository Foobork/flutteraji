# Chaturaji Rules (Flutteraji)

Flutteraji implements the **chess.com four-player Chaturaji** ruleset on an 8×8 board.

---

## 1. Players, Board & Turn Order

- **Players:** 4 — **Red**, **Blue**, **Yellow**, **Green**.
- **Turn order:** `Red → Blue → Yellow → Green` (clockwise around the board, skipping eliminated players).
- **Board:** Standard 8×8 (`a1` bottom-left, `h8` top-right).
- **Starting position (FEN):**
  ```text
  bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r
  ```
  - **Red (South):** `a1=R, b1=N, c1=B, d1=K`; pawns `a2–d2` moving North (`+rank`).
  - **Blue (West):** `a8=R, a7=N, a6=B, a5=K`; pawns `b8–b5` moving East (`+file`).
  - **Yellow (North):** `h8=R, g8=N, f8=B, e8=K`; pawns `h7–e7` moving South (`-rank`).
  - **Green (East):** `h1=R, h2=N, h3=B, h4=K`; pawns `g1–g4` moving West (`-file`).

---

## 2. Piece Movement & Promotion

- **King (`K`):** 1 square in any of the 8 directions. No castling.
- **Rook / Boat (`R`):** Slides any distance orthogonally (like a chess Rook).
- **Bishop (`B`):** Slides any distance diagonally (like a chess Bishop).
- **Knight (`N`):** Standard L-shape jump.
- **Pawn (`P`):** Moves 1 square forward in its color's direction (no initial double step, no en passant) and captures 1 square diagonally forward.
- **Promotion:** A pawn reaching its opposite board edge (`rank 8` for Red, `file h` for Blue, `rank 1` for Yellow, `file a` for Green) is automatically promoted to a **Rook / Boat (`R`)**.
- **No check legality restriction:** Kings may move into or remain in check, and are captured like any other piece.

---

## 3. Captures, Elimination & Resignation

### Capture Points
Capturing an **active** opponent piece awards points to the mover:

| Piece | Points |
|---|---:|
| Pawn (`P`) | 1 |
| Knight (`N`) | 3 |
| King (`K`) | 3 |
| Bishop (`B`) | 5 |
| Rook / Boat (`R`) | 5 |

### Elimination & Dead Pieces
- When a player's **King is captured**, that player is immediately eliminated. All of their remaining pieces become **dead (grey)** pieces: they remain on the board as blockers, can be captured by any active player, and are worth **0 points**.
- When a player **resigns**, they are eliminated and all of their pieces — **including their King** — become dead pieces on the board.
- **Dead Kings retain their 3-point value:** capturing a standing dead King still awards **+3 points**.

---

## 4. Double & Triple Check Bonus

When an active player **M** makes a non-resignation move, M can earn a bonus for simultaneously threatening multiple enemy Kings:

1. **Eligible target Kings:** Every opponent `c ≠ M` who is **still active after the move**.
   - Excluded: M's own King, any King captured on this move (already worth +3 capture points), and any standing dead King of an already eliminated player.
2. **Newly threatened King:** An eligible enemy King `K_c` is **newly threatened** by M's move if, **after the move**, there is at least one `(attacker_color d, source_square s)` pair (with `d ≠ c` and `d` active) such that:
   - **After the move:** player `d` has a live piece on square `s` attacking `K_c`'s square, **and**
   - **Before the move:** player `d` did **not** have a live piece on square `s` attacking `K_c`'s square.
3. **Points awarded to M** based on the count of **distinct** newly threatened eligible enemy Kings:
   - **0 or 1 King:** `+0` points
   - **2 Kings (Double Check):** `+1` point
   - **3 Kings (Triple Check):** `+5` points

### Clarifications & Edge Cases
- **Already-checked Kings still count if newly threatened:** If Blue's King was *already* in check before M's move, and M's move adds a *new* attacking `(color, square)` threat against Blue's King (e.g., forking Blue and Yellow, or capturing an enemy checker on `to` while attacking another King), Blue counts as newly threatened.
- **Discovered checks count (including 3rd-player sliders):** Moving a piece off `from` that unblocks either M's own slider or a **third active player's** slider (`d ≠ M, d ≠ c`) onto `K_c` counts as a new threat against `K_c`, and the bonus is awarded to M.
- **Standing unchanged threats do NOT count:** If an existing piece on square `s` was already attacking Blue's King before the move and remains unchanged while M checks Yellow's King with another piece, only Yellow is newly threatened (`1` King → `+0` points).
- **Multiple new attackers on the same King count once:** Delivering both a direct check and a discovered check to the *same* enemy King counts as `1` newly threatened King (`+0` points).

*(This exact "newly threatened by any `(active_color, square)` pair" rule matches 100% of standard chess.com Chaturaji games.)*

---

## 5. Game End, Draws & Winning

- **Last King Standing:** When only 1 active player remains, the game ends immediately. The last surviving player receives **+3 points** for every standing dead King still on the board (and does **not** receive the draw survivor bonus).
- **Draw (Threefold Repetition, 50-Move Rule, or Move Limit):** The game ends immediately in a draw with 2 or more active players remaining if any of the following occur:
  - **Threefold repetition:** The exact same board position (piece placement, dead/live flags, and player to move) occurs **3 times** since the last capture, pawn move, resignation, or double/triple check bonus.
  - **50-move rule:** **50 moves per active player** (`50 × active_players` plies — 200 plies with 4 players, 150 with 3, 100 with 2) occur without any capture, pawn move, or resignation (double/triple checks do **not** reset the 50-move clock).
  - **Ply cap:** A self-play/match game reaches the ply cap.
  - On any draw:
    - Every **active surviving player** receives **+2 points**.
    - Any **standing dead Kings** still on the board (worth 3 points each) are split evenly among the active survivors: `+(standing_dead_kings * 3) ~/ num_survivors` (integer division).
    - Eliminated players receive **+0 points**.
- **Winner:** The player with the highest total score wins (even if eliminated earlier). Ties are possible.
