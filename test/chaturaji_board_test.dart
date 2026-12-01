// ignore_for_file: avoid_print

import 'package:flutteraji/chaturaji/board.dart';
import 'package:flutteraji/chaturaji/move.dart';
import 'package:test/test.dart';

void main() {
  test('FEN load/save', () {
    Board board = Board();
    board.load(startPosition);
    expect(board.generateFen(), startPosition);
  });

  test('generateMoves skips dead pieces on malformed FEN', () {
    final board = Board();
    // Red pieces are all dead, yet turn is set to red
    board.load('8/8/8/8/8/8/8/*rK*rR6 0/0/0/0 r 0');
    final moves = board.generateMoves();
    expect(moves, [resignMove]);
  });

  test('generateMoves guards pawn push off-board on malformed FEN', () {
    final board = Board();
    // Red pawn already on rank 8 (a8) and Blue pawn on file h (h1)
    board.load('rP7/8/8/8/8/8/8/7rK 0/0/0/0 r 0');
    final redMoves = board.generateMoves();
    expect(redMoves.where((m) => m.from == squaresA8), isEmpty);

    board.load('7bP/8/8/8/8/8/8/7bK 0/0/0/0 b 0');
    final blueMoves = board.generateMoves();
    expect(blueMoves.where((m) => m.from == squaresH8), isEmpty);
  });
}
