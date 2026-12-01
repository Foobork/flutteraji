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
  });
}
