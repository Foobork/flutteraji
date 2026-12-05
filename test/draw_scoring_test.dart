import 'package:flutter_test/flutter_test.dart';
import 'package:flutteraji/chaturaji/board.dart';
import 'package:flutteraji/chaturaji/move.dart';

void main() {
  group('Draw & Survivor Bonus Scoring', () {
    test('4-player threefold repetition awards +2 to all 4 active players', () {
      final board = Board()..reset();

      // 1 full cycle of knights out and back (8 plies) returns to start position (2nd occurrence)
      final cycle = [
        Move(113, 82), // Red Nb1-c3
        Move(16, 34),  // Blue Na7-c6
        Move(6, 37),   // Yellow Ng8-f6
        Move(103, 85), // Green Nh2-f3
        Move(82, 113), // Red Nc3-b1
        Move(34, 16),  // Blue Nc6-a7
        Move(37, 6),   // Yellow Nf6-g8
        Move(85, 103), // Green Nf3-h2
      ];

      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, red, reason: '2nd occurrence should not end the game');
      expect(board.points, [0, 0, 0, 0]);

      // 2nd full cycle reaches 3rd occurrence -> draw!
      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, gameOver, reason: '3rd occurrence ends game in draw');
      expect(board.points, [2, 2, 2, 2]);
    });

    test('3 survivors + 1 standing dead king awards +3 each (2 + 3/3)', () {
      final board = Board()..reset();

      // Red moves Nb1-c3, then Blue resigns leaving Blue's king standing (dead)
      board.makeMove(Move(113, 82)); // Red Nb1-c3
      board.makeMove(resignMove);    // Blue resigns -> occurrence 1 of post-resign position

      final cycle = [
        Move(6, 37),   // Yellow Ng8-f6
        Move(103, 85), // Green Nh2-f3
        Move(82, 113), // Red Nc3-b1
        Move(37, 6),   // Yellow Nf6-g8
        Move(85, 103), // Green Nf3-h2
        Move(113, 82), // Red Nb1-c3
      ];

      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, yellow, reason: '2nd occurrence should not end the game');
      expect(board.points, [0, 0, 0, 0]);

      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, gameOver);
      expect(
        board.points,
        [3, 0, 3, 3],
        reason: 'Each of 3 survivors gets +2 plus 3/3 = +1 for Blue dead king',
      );
    });

    test('2 survivors + 0 dead kings awards +2 each on threefold repetition', () {
      final board = Board()..clear();
      board.liveColors = {red, yellow};
      board.board[112] = red | king;    // a1
      board.board[113] = red | knight;  // b1
      board.board[7] = yellow | king;   // h8
      board.board[6] = yellow | knight; // g8
      board.points = [7, 0, 4, 0];
      board.turn = red;

      final cycle = [
        Move(113, 82), // Red Nb1-c3
        Move(6, 37),   // Yellow Ng8-f6
        Move(82, 113), // Red Nc3-b1
        Move(37, 6),   // Yellow Nf6-g8
      ];

      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, red);
      expect(board.points, [7, 0, 4, 0]);

      for (final m in cycle) {
        board.makeMove(m);
      }
      expect(board.turn, gameOver);
      expect(board.points, [9, 0, 6, 0]);
    });

    test('2 survivors + 2 standing dead kings awards +5 each (2 + 6/2)', () {
      final board = Board()..clear();
      board.liveColors = {red, yellow};
      board.board[112] = red | king;           // a1
      board.board[113] = red | knight;         // b1
      board.board[7] = yellow | king;          // h8
      board.board[6] = yellow | knight;        // g8
      board.board[0] = dead | blue | king;     // a8 (dead)
      board.board[119] = dead | green | king;  // h1 (dead)
      board.turn = red;

      final cycle = [
        Move(113, 82),
        Move(6, 37),
        Move(82, 113),
        Move(37, 6),
      ];

      for (final m in [...cycle, ...cycle]) {
        board.makeMove(m);
      }
      expect(board.turn, gameOver);
      expect(board.points, [5, 0, 5, 0]);
    });

    test('Last king standing gets +3 per dead king and NOT +2 draw bonus', () {
      final board = Board()..clear();
      board.liveColors = {red, yellow};
      board.board[112] = red | king;        // a1
      board.board[113] = red | rook;        // b1
      board.board[97] = yellow | king;      // b2
      board.board[0] = dead | blue | king;  // a8 (dead)
      board.turn = red;

      board.makeMove(Move(113, 97)); // Red Rxb2#
      expect(board.turn, gameOver);
      expect(
        board.points[red],
        6,
        reason: '+3 king capture + 3 standing dead king (no +2 draw bonus)',
      );
    });

    test('Loading a FEN with a dead king does not mark that color live', () {
      final board = Board();
      board.load('*bK6yK/8/8/8/8/8/8/rK6*gK 0/0/0/0 r 0');
      expect(board.liveColors, {red, yellow});
    });

    test('50-move rule triggers at 50 * liveColors plies (2p=100, 3p=150, 4p=200)', () {
      void runFiftyMoveTest(int numPlayers, int expectedPlies) {
        final board = Board()..clear();
        board.turn = red;
        board.liveColors = {red, yellow};
        board.board[96] = red | king;      // a2
        board.board[112] = red | rook;     // a1
        board.board[23] = yellow | king;   // h7
        board.board[0] = yellow | rook;    // a8
        if (numPlayers >= 3) {
          board.liveColors.add(blue);
          board.board[39] = blue | king;   // h6
          board.board[32] = blue | rook;   // a6
        }
        if (numPlayers >= 4) {
          board.liveColors.add(green);
          board.board[71] = green | king;  // h4
          board.board[64] = green | rook;  // a4
        }

        int redMoves = 0;
        int redKingSq = 96;
        int redRookSq = 112;
        int blueRookSq = 32;
        int yellowRookSq = 0;
        int greenRookSq = 64;

        for (int step = 1; step <= expectedPlies; step++) {
          late Move m;
          if (board.turn == red) {
            if (redMoves > 0 && redMoves % 8 == 0) {
              m = Move(redKingSq, redKingSq + 1);
              redKingSq++;
            } else {
              int nextSq = 112 + ((redMoves + 1) % 8);
              if (nextSq == redRookSq) nextSq = 112 + ((nextSq + 1) % 8);
              m = Move(redRookSq, nextSq);
              redRookSq = nextSq;
            }
            redMoves++;
          } else if (board.turn == blue) {
            final nextSq = (blueRookSq == 32) ? 33 : 32;
            m = Move(blueRookSq, nextSq);
            blueRookSq = nextSq;
          } else if (board.turn == yellow) {
            final nextSq = (yellowRookSq == 0) ? 1 : 0;
            m = Move(yellowRookSq, nextSq);
            yellowRookSq = nextSq;
          } else {
            final nextSq = (greenRookSq == 64) ? 65 : 64;
            m = Move(greenRookSq, nextSq);
            greenRookSq = nextSq;
          }

          board.makeMove(m);

          if (step < expectedPlies) {
            expect(board.turn, isNot(gameOver),
                reason: '$numPlayers-player 50-move should not end at ply $step');
            expect(board.halfmoveClock, step);
          } else {
            expect(board.turn, gameOver,
                reason: '$numPlayers-player 50-move should draw at ply $expectedPlies');
            expect(board.halfmoveClock, expectedPlies);
            expect(board.points[red], 2);
          }
        }
      }

      runFiftyMoveTest(2, 100);
      runFiftyMoveTest(3, 150);
      runFiftyMoveTest(4, 200);
    });

    test('50-move clock resets on pawn move, capture, and resignation, and is copied', () {
      final board = Board()..reset();
      board.makeMove(Move(113, 82)); // Red Nb1-c3 (reversible)
      board.makeMove(Move(16, 34));  // Blue Na7-c6 (reversible)
      expect(board.halfmoveClock, 2);

      final copy = Board.copy(board);
      expect(copy.halfmoveClock, 2);

      board.makeMove(Move(21, 37));  // Yellow pawn f7-f6 (irreversible)
      expect(board.halfmoveClock, 0);

      board.makeMove(Move(103, 85)); // Green Nh2-f3 (reversible)
      expect(board.halfmoveClock, 1);

      board.makeMove(resignMove);    // Red resigns (irreversible)
      expect(board.halfmoveClock, 0);
    });

    test('Double check resets threefold repetition, but does NOT reset 50-move clock', () {
      final board = Board()..clear();
      board.liveColors = {red, blue, yellow};
      board.turn = red;
      board.board[112] = red | king;    // a1
      board.board[67] = red | rook;     // d4 -> d5 (51) double-checks Blue K@d8 & Yellow K@h5
      board.board[3] = blue | king;     // d8
      board.board[32] = blue | rook;    // a6
      board.board[55] = yellow | king;  // h5
      board.board[16] = yellow | rook;  // a7

      final cycle = [
        Move(67, 51), // Red Rd4-d5++ (double check: +1 pt, resets rep, does NOT reset 50-move)
        Move(32, 33), // Blue Ra6-b6
        Move(16, 17), // Yellow Ra7-b7
        Move(51, 67), // Red Rd5-d4
        Move(33, 32), // Blue Rb6-a6
        Move(17, 16), // Yellow Rb7-a7
      ];

      // 25 full cycles = 150 plies (3 active players -> 50-move draw at ply 150)
      for (int step = 1; step <= 150; step++) {
        board.makeMove(cycle[(step - 1) % 6]);
        if (step < 150) {
          expect(board.turn, isNot(gameOver),
              reason: 'Double-check cycle should not end by repetition at ply $step');
          expect(board.halfmoveClock, step);
        } else {
          expect(board.turn, gameOver,
              reason: '50-move rule must still trigger at ply 150 despite double checks');
          expect(board.halfmoveClock, 150);
          expect(board.points, [27, 2, 2, 0]);
        }
      }
    });
  });
}
