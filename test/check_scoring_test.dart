import 'package:flutter_test/flutter_test.dart';
import 'package:flutteraji/chaturaji/board.dart';
import 'package:flutteraji/chaturaji/move.dart';

void main() {
  group('Check Scoring', () {
    late Board board;

    setUp(() {
      board = Board();
      board.clear();
      // Setup basic pieces for testing
      // Kings are required for liveColors
      board.liveColors = {red, blue, yellow, green};
      board.board[squaresA8] = red | king; // Red King at a8 (0)
      board.board[squaresH1] = blue | king; // Blue King at h1 (119)
      board.board[squaresA1] = yellow | king; // Yellow King at a1 (112)
      board.board[squaresH8] = green | king; // Green King at h8 (7)
      board.points = [0, 0, 0, 0];
      board.turn = red;
    });

    test('Double Check (+1 point) - Knight Fork', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[squaresA1] = red | king;

      // Kings at target squares
      board.board[34] = blue | king; // c6
      board.board[38] = yellow | king; // g6
      board.board[7] = green | king; // h8 (safe)

      // Red Knight at d3 (83).
      // Move to e5 (52).
      board.board[83] = red | knight;
      board.turn = red;

      final move = Move(83, 52);
      board.makeMove(move);

      // Knight at e5 checks c6 (Blue) and g6 (Yellow).
      // Both are NEW checks.
      expect(
        board.points[red],
        1,
        reason: "Should get +1 for double check (Knight fork)",
      );
    });

    test('Triple Check (+5 points) - Knight Fork', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[squaresA1] = red | king;

      // Kings at target squares for Knight at e5
      // Must ensure they don't attack each other!
      // c6 (34) and g6 (38) are safe.
      // f3 (85) is attacked by Knight at e5 (52 + 33 = 85).

      board.board[34] = blue | king; // c6
      board.board[38] = yellow | king; // g6
      board.board[85] = green | king; // f3

      // Red Knight at d3 (83).
      // Move to e5 (52).
      board.board[83] = red | knight;
      board.turn = red;

      final move = Move(83, 52);
      board.makeMove(move);

      expect(
        board.points[red],
        5,
        reason: "Should get +5 for triple check (Knight fork)",
      );
    });

    test('Assisted Double Check (Unblocking)', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[squaresA8] = red | king;

      // Blue King at d8 (3)
      // Green King at h4 (71)
      // Yellow King at h1 (119) - Just to be present
      board.board[3] = blue | king;
      board.board[71] = green | king;
      board.board[119] = yellow | king;

      // Yellow Rook at a4 (64). Checks rank 4 (Green King at h4).
      board.board[64] = yellow | rook;

      // Red Knight at b4 (65). Blocking Yellow Rook.
      // Knight does NOT check Green King at h4.
      board.board[65] = red | knight;

      // Red Knight moves to c6 (34). Checks Blue King at d8 (3)?
      // c6 (34) to d8 (3).
      // 34 - 3 = 31. Yes, Knight offset.
      // And unblocks Yellow Rook to check Green King.

      board.turn = red;
      final move = Move(65, 34);
      board.makeMove(move);

      expect(
        board.points[red],
        1,
        reason: "Should get +1 for assisted double check",
      );
    });

    test('Single Check (0 points)', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[squaresA8] = red | king;
      board.board[3] = blue | king; // d8

      // Red Rook moves to d4 checking Blue King
      // Ensure Blue King was NOT in check before.
      // Rook at c4 (66).
      // Move to d4 (67).
      // Checks d8 (Blue).

      board.board[66] = red | rook;
      board.turn = red;

      final move = Move(66, 67); // c4 -> d4
      board.makeMove(move);

      expect(board.points[red], 0, reason: "Single check is worth 0");
    });

    test('Double Check (+1) - Second attacker added to already-checked king', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[119] = red | king; // h1
      board.board[67] = blue | king; // d4
      board.board[64] = yellow | king; // a4
      board.board[7] = green | king; // h8
      board.board[112] = red | bishop; // a1 (already checks Blue at d4)
      board.board[114] = red | rook; // c1
      board.turn = red;

      // Red Rook c1 -> c4 newly attacks both Blue (d4) and Yellow (a4),
      // even though Blue was already in check from Red's Bishop on a1.
      board.makeMove(Move(114, 66));

      expect(
        board.points[red],
        1,
        reason: "Adding a new attacker to an already-checked king counts",
      );
    });

    test('Double Check (+1) - Already checked by 3rd player, newly checked by mover', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[119] = red | king; // h1
      board.board[67] = blue | king; // d4
      board.board[64] = yellow | king; // a4
      board.board[7] = green | king; // h8
      board.board[3] = green | rook; // d8 (already checks Blue at d4)
      board.board[114] = red | rook; // c1
      board.turn = red;

      board.makeMove(Move(114, 66)); // c1 -> c4

      expect(
        board.points[red],
        1,
        reason: "3rd-player existing check must not suppress mover's new double check",
      );
    });

    test('Double Check (+1) - Capturing an existing checker on target square', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[112] = red | king; // a1
      board.board[0] = blue | king; // a8
      board.board[22] = yellow | king; // g7
      board.board[18] = green | king; // c7
      board.board[52] = blue | bishop; // e5 (already checks Yellow at g7)
      board.board[67] = red | bishop; // d4
      board.turn = red;

      // Red Bishop d4xe5 captures Blue Bishop (+5) and creates new (Red, e5)
      // attacks on both Yellow (g7) and Green (c7) (+1 double check).
      board.makeMove(Move(67, 52));

      expect(
        board.points[red],
        6,
        reason: "Capture (+5) + Double Check (+1) when replacing enemy checker on e5",
      );
    });

    test('No Bonus (+0) - Standing unchanged check plus one new check', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[118] = red | king; // g1
      board.board[67] = blue | king; // d4
      board.board[36] = yellow | king; // e6
      board.board[16] = green | king; // a7
      board.board[112] = red | bishop; // a1 (already checks Blue at d4)
      board.board[7] = red | rook; // h8
      board.turn = red;

      // Red Rook h8 -> h6 checks Yellow (e6); Blue's attack from a1 is unchanged.
      board.makeMove(Move(7, 39));

      expect(
        board.points[red],
        0,
        reason: "Only 1 king is newly threatened; unchanged standing check does not count",
      );
    });

    test('No Bonus (+0) - Standing unchanged double check on quiet move', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[112] = red | king; // a1
      board.board[3] = blue | king; // d8
      board.board[71] = yellow | king; // h4
      board.board[16] = green | king; // a7
      board.board[67] = red | rook; // d4 (already checks Blue d8 and Yellow h4)
      board.board[102] = red | pawn; // g2
      board.turn = red;

      board.makeMove(Move(102, 86)); // g2 -> g3

      expect(
        board.points[red],
        0,
        reason: "Unchanged standing double check must not score again",
      );
    });

    test('No Bonus (+0) - Two new attackers on the same single king', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[119] = red | king; // h1
      board.board[52] = blue | king; // e5
      board.board[7] = yellow | king; // h8
      board.board[0] = green | king; // a8
      board.board[112] = red | bishop; // a1 (blocked by c3)
      board.board[82] = red | rook; // c3
      board.turn = red;

      // Red Rook c3 -> c5 gives both direct check and discovered check on Blue (e5).
      board.makeMove(Move(82, 50));

      expect(
        board.points[red],
        0,
        reason: "Two new attackers on the same king count as 1 king (+0)",
      );
    });

    test('Triple Check (+5) - Already-checked king + direct + 3rd-player discovered', () {
      board.clear();
      board.liveColors = {red, blue, yellow, green};
      board.board[119] = red | king; // h1
      board.board[64] = blue | king; // a4
      board.board[71] = yellow | king; // h4
      board.board[52] = green | king; // e5
      board.board[16] = green | rook; // a7 (already checks Blue at a4)
      board.board[112] = blue | bishop; // a1 (blocked by c3, lines up with Green at e5)
      board.board[82] = red | rook; // c3
      board.turn = red;

      // Red Rook c3 -> c4:
      //  1) Newly threatens Blue (a4, already checked by Green Rook on a7)
      //  2) Newly threatens Yellow (h4)
      //  3) Uncovers Blue Bishop (a1) onto Green (e5)
      board.makeMove(Move(82, 66));

      expect(
        board.points[red],
        5,
        reason: "All 3 live enemy kings are newly threatened (+5)",
      );
    });

    test('No Bonus (+0) - Standing dead king does not count toward double check', () {
      board.clear();
      board.liveColors = {red, yellow, green};
      board.board[112] = red | king; // a1
      board.board[34] = dead | blue | king; // c6 (dead/resigned king)
      board.board[38] = yellow | king; // g6 (live)
      board.board[7] = green | king; // h8 (safe)
      board.board[83] = red | knight; // d3
      board.turn = red;

      // Knight d3 -> e5 attacks dead Blue King (c6) and live Yellow King (g6).
      board.makeMove(Move(83, 52));

      expect(
        board.points[red],
        0,
        reason: "Dead kings are excluded from double/triple check bonuses",
      );
    });
  });
}
