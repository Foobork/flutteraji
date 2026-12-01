// ignore_for_file: avoid_print

import 'dart:typed_data';

import 'package:flutteraji/chaturaji/move.dart';

const int colorMask = 0x03;
const int pieceMask = 0x1c;

const int empty = 0x00;
const int pawn = 0x04;
const int knight = 0x08;
const int bishop = 0x0c;
const int rook = 0x10;
const int king = 0x14;

const int red = 0x00;
const int blue = 0x01;
const int yellow = 0x02;
const int green = 0x03;

const int dead = 0x40;

const int gameOver = 0x80;

Map<String, int> colors = {
  'r': red,
  'b': blue,
  'y': yellow,
  'g': green,
  '*': gameOver,
};
Map<int, String> colorSymbols = {
  red: 'r',
  blue: 'b',
  yellow: 'y',
  green: 'g',
  gameOver: '*',
};

Map<String, int> pieceTypes = {
  'P': pawn,
  'N': knight,
  'B': bishop,
  'R': rook,
  'K': king,
};

Map<int, String> pieceSymbols = {
  pawn: 'P',
  knight: 'N',
  bishop: 'B',
  rook: 'R',
  king: 'K',
};

const String startPosition =
    'bRbP2yKyByNyR/bNbP2yPyPyPyP/bBbP6/bKbP6/6gPgK/6gPgB/rPrPrPrP2gPgN/rRrNrBrK2gPgR 0/0/0/0 r 0';

const int squaresA8 = 0;
const int squaresH8 = 7;
const int squaresA1 = 112;
const int squaresH1 = 119;

const List<List<int>> pawnOffsets = [
  [-16, -17, -15],
  [1, -15, 17],
  [16, 17, 15],
  [-1, 15, -17],
];

const Map<int, List<int>> pieceOffsets = {
  knight: [-18, -33, -31, -14, 18, 33, 31, 14],
  bishop: [-17, -15, 17, 15],
  rook: [-16, 1, 16, -1],
  king: [-17, -16, -15, 1, 17, 16, 15, -1],
};

class Board {
  Uint8List board = Uint8List(128);
  List<int> points = [0, 0, 0, 0];
  Set<int> liveColors = {red, blue, yellow, green};
  int turn = red;
  int ply = 0;

  /// empty constructor
  Board();

  /// copy another board
  Board.copy(Board other) {
    board.setAll(0, other.board);
    points = List<int>.from(other.points);
    liveColors = Set<int>.from(other.liveColors);
    turn = other.turn;
    ply = other.ply;
  }

  /// reset to start position
  void reset() {
    load(startPosition);
  }

  int getMaterial(int color) {
    int total = 0;
    for (int i = squaresA8; i <= squaresH1; i++) {
      if ((i & 0x88) != 0) {
        i += 7;
        continue;
      }
      final piece = board[i];
      if (piece != empty &&
          (piece & colorMask) == color &&
          (piece & dead) == 0) {
        total += capturePoints[piece & (colorMask | pieceMask)] ?? 0;
      }
    }
    return total;
  }

  /// Load a position from a FEN String
  bool load(String fen) {
    List tokens = fen.split(RegExp(r'\s+'));
    String position = tokens[0];
    var square = 0;

    clear();

    for (var i = 0; i < position.length; i++) {
      String c = position[i];

      if (c == '/') {
        square += 8;
      } else if (_isDigit(c)) {
        square += int.parse(c);
      } else {
        final deadMarker = c == '*';
        if (deadMarker) {
          c = position[++i];
        }
        final color = colors[c]!;
        final piece = pieceTypes[position[++i]]!;
        if (piece == king) {
          liveColors.add(color);
        }
        board[square] = color | piece;
        if (deadMarker) {
          board[square] |= dead;
        }
        square++;
      }
    }

    final pointStr = tokens[1].split('/');
    points[red] = int.parse(pointStr[0]);
    points[blue] = int.parse(pointStr[1]);
    points[yellow] = int.parse(pointStr[2]);
    points[green] = int.parse(pointStr[3]);

    turn = colors[tokens[2]] ?? gameOver;
    if (tokens.length > 3) {
      ply = int.parse(tokens[3]);
    } else {
      ply = 0;
    }

    return true;
  }

  /// Returns a FEN String representing the current position
  String generateFen() {
    var emptyCount = 0;
    var fen = '';

    for (var i = squaresA8; i <= squaresH1; i++) {
      if (board[i] == empty) {
        emptyCount++;
      } else {
        if (emptyCount > 0) {
          fen += emptyCount.toString();
          emptyCount = 0;
        }
        var deadMarker = (board[i] & dead) == dead ? '*' : '';
        var color = colorSymbols[board[i] & colorMask]!;
        var type = pieceSymbols[board[i] & pieceMask]!;
        fen += deadMarker + color + type;
      }

      if (((i + 1) & 0x88) != 0) {
        if (emptyCount > 0) {
          fen += emptyCount.toString();
        }

        if (i != squaresH1) {
          fen += '/';
        }

        emptyCount = 0;
        i += 8;
      }
    }

    final pointsStr =
        "${points[red]}/${points[blue]}/${points[yellow]}/${points[green]}";

    final turnStr = colorSymbols[turn]!;

    return [fen, pointsStr, turnStr, ply.toString()].join(' ');
  }

  void clear() {
    board.fillRange(0, 128, empty);
    points = [0, 0, 0, 0];
    liveColors = {};
    turn = red;
    ply = 0;
  }

  List<Move> generateMoves() {
    final moves = <Move>[];

    if (turn == gameOver) {
      return moves; // No moves possible if the game is over
    }

    for (int from = squaresA8; from <= squaresH1; from++) {
      // --- did we run off the end of the board
      if ((from & 0x88) != 0) {
        from += 7;
        continue;
      }

      final int piece = board[from];
      if (piece == empty || piece & colorMask != turn) {
        continue;
      }

      final int pieceType = piece & pieceMask;

      if (pieceType == pawn) {
        // single square, non-capturing
        final int to = from + pawnOffsets[turn][0];
        if (board[to] == empty) {
          moves.add(Move(from, to));
        }

        // pawn captures
        for (var j = 1; j < 3; j++) {
          int to = from + pawnOffsets[turn][j];
          if ((to & 0x88) != 0) continue;
          if (board[to] != empty && board[to] & colorMask != turn) {
            moves.add(Move(from, to));
          }
        }
      } else {
        for (final offset in pieceOffsets[pieceType]!) {
          int to = from;

          while (true) {
            to += offset;
            if ((to & 0x88) != 0) break;

            if (board[to] == empty) {
              moves.add(Move(from, to));
            } else {
              if (board[to] & colorMask != turn) {
                moves.add(Move(from, to));
              }
              break;
            }

            // break, if knight or king
            if (pieceType == knight || pieceType == king) break;
          }
        }
      }
    }

    moves.add(resignMove);

    return moves;
  }

  void makeMove(Move move) {
    if (move == resignMove) {
      markDead(turn);
    } else {
      // Record live enemy king squares and per-color attacker masks BEFORE the move.
      // See RULES.md §4: a live enemy king is newly threatened if, after the move,
      // any active color d != c attacks it from a square that color d did not attack it from before.
      final Map<int, int> enemyKingSq = {};
      final Map<int, Uint32List> attackersBefore = {};
      for (final color in liveColors) {
        if (color == turn) continue;
        final ksq = getKingSquare(color);
        if (ksq != -1) {
          enemyKingSq[color] = ksq;
          attackersBefore[color] = getSquareAttackers(
            ksq,
            liveColors.difference({color}),
          );
        }
      }

      final from = move.from;
      final to = move.to;

      // Points for capture
      points[turn] += (capturePoints[board[to]] ?? 0);

      // King capture
      if ((board[to] & (dead | pieceMask)) == king) {
        markDead(board[to] & colorMask);
      }

      // Move the piece
      board[to] = board[from];
      board[from] = empty;

      // Check for promotion
      if ((board[to] & pieceMask) == pawn) {
        switch (board[to] & colorMask) {
          case red:
            if (to <= 7) board[to] = red | rook;
            break;
          case blue:
            if (to % 8 == 7) board[to] = blue | rook;
            break;
          case yellow:
            if (to >= 112) board[to] = yellow | rook;
            break;
          case green:
            if (to % 8 == 0) board[to] = green | rook;
            break;
        }
      }

      // Check for double/triple checks (newly threatened live enemy kings)
      int newChecks = 0;
      for (final color in liveColors) {
        if (color == turn) continue;
        final ksq = enemyKingSq[color];
        if (ksq == null) continue;

        final before = attackersBefore[color]!;
        final after = getSquareAttackers(ksq, liveColors.difference({color}));
        bool newlyThreatened = false;
        for (int i = 0; i < 8; i++) {
          final a = after[i];
          if ((a & (a ^ before[i])) != 0) {
            newlyThreatened = true;
            break;
          }
        }
        if (newlyThreatened) {
          newChecks++;
        }
      }

      if (newChecks == 2) {
        points[turn] += 1;
      } else if (newChecks == 3) {
        points[turn] += 5;
      }
    }

    // Change turn
    ply++;
    if (liveColors.length == 1) {
      deadKingPoints(liveColors.first);
      turn = gameOver;
    } else {
      do {
        turn = (turn + 1) & colorMask;
      } while (!liveColors.contains(turn));
    }
  }

  // Points for dead kings
  void deadKingPoints(int color) {
    for (int i = squaresA8; i <= squaresH1; i++) {
      if ((i & 0x88) != 0) {
        i += 7; // skip to next row
        continue;
      }
      if ((board[i] & (dead | pieceMask)) == (dead | king)) {
        points[color] += 3;
      }
    }
  }

  // mark a color dead
  void markDead(int deadColor) {
    for (int i = squaresA8; i <= squaresH1; i++) {
      if ((i & 0x88) != 0) {
        i += 7; // skip to next row
        continue;
      }
      if (board[i] != empty && (board[i] & colorMask) == deadColor) {
        board[i] |= dead;
      }
    }
    liveColors.remove(deadColor);
  }

  // assume String is length 1
  bool _isDigit(String s) {
    final intChar = s.codeUnitAt(0);
    return intChar >= 0x30 && intChar <= 0x39; // ASCII values for '0' to '9'
  }

  int getKingSquare(int color) {
    for (int i = squaresA8; i <= squaresH1; i++) {
      if ((i & 0x88) != 0) {
        i += 7;
        continue;
      }
      if (board[i] == (color | king)) {
        return i;
      }
    }
    return -1;
  }

  bool isKingInCheck(int color) {
    final kingSquare = getKingSquare(color);
    if (kingSquare == -1) return false;
    final attackers = liveColors.difference({color});
    return isSquareAttacked(kingSquare, attackers);
  }

  bool isSquareAttacked(int square, Set<int> byColors) {
    // Check for knights
    for (final offset in pieceOffsets[knight]!) {
      final pos = square + offset;
      if ((pos & 0x88) == 0) {
        final piece = board[pos];
        if (piece != empty &&
            (piece & dead) == 0 &&
            (piece & pieceMask) == knight &&
            byColors.contains(piece & colorMask)) {
          return true;
        }
      }
    }

    // Check for kings
    for (final offset in pieceOffsets[king]!) {
      final pos = square + offset;
      if ((pos & 0x88) == 0) {
        final piece = board[pos];
        if (piece != empty &&
            (piece & dead) == 0 &&
            (piece & pieceMask) == king &&
            byColors.contains(piece & colorMask)) {
          return true;
        }
      }
    }

    // Sliding pieces (Rook, Bishop)
    final sliders = {rook: pieceOffsets[rook]!, bishop: pieceOffsets[bishop]!};

    for (final entry in sliders.entries) {
      final type = entry.key;
      final offsets = entry.value;
      for (final offset in offsets) {
        var pos = square;
        while (true) {
          pos += offset;
          if ((pos & 0x88) != 0) break;
          final piece = board[pos];
          if (piece != empty) {
            if ((piece & dead) == 0 &&
                (piece & pieceMask) == type &&
                byColors.contains(piece & colorMask)) {
              return true;
            }
            break; // Blocked by any piece
          }
        }
      }
    }

    // Check for pawns
    for (final color in byColors) {
      // Pawns capture diagonally.
      // If a pawn at 'from' captures 'to', then 'to' = 'from' + offset.
      // So 'from' = 'to' - offset.
      // We are at 'square' (target). We want to see if there is a pawn at 'square - offset'.
      // The capture offsets are indices 1 and 2 in pawnOffsets.
      for (var i = 1; i <= 2; i++) {
        final offset = pawnOffsets[color][i];
        final pos = square - offset;
        if ((pos & 0x88) == 0) {
          final piece = board[pos];
          if (piece != empty &&
              (piece & dead) == 0 &&
              (piece & pieceMask) == pawn &&
              (piece & colorMask) == color) {
            return true;
          }
        }
      }
    }

    return false;
  }

  /// Returns an 8-element bitmask (two 32-bit words per color) recording every
  /// live piece square of a color in [byColors] that attacks [square].
  /// Index `(color << 1) | (sq64 >> 5)` holds bit `1 << (sq64 & 31)`.
  Uint32List getSquareAttackers(int square, Set<int> byColors) {
    final out = Uint32List(8);

    void mark(int pos, int color) {
      final sq64 = ((pos >> 4) << 3) | (pos & 7);
      out[(color << 1) | (sq64 >> 5)] |= 1 << (sq64 & 31);
    }

    // Knights
    for (final offset in pieceOffsets[knight]!) {
      final pos = square + offset;
      if ((pos & 0x88) == 0) {
        final piece = board[pos];
        if (piece != empty &&
            (piece & dead) == 0 &&
            (piece & pieceMask) == knight) {
          final c = piece & colorMask;
          if (byColors.contains(c)) mark(pos, c);
        }
      }
    }

    // Kings
    for (final offset in pieceOffsets[king]!) {
      final pos = square + offset;
      if ((pos & 0x88) == 0) {
        final piece = board[pos];
        if (piece != empty &&
            (piece & dead) == 0 &&
            (piece & pieceMask) == king) {
          final c = piece & colorMask;
          if (byColors.contains(c)) mark(pos, c);
        }
      }
    }

    // Sliding pieces (Rook, Bishop)
    final sliders = {rook: pieceOffsets[rook]!, bishop: pieceOffsets[bishop]!};
    for (final entry in sliders.entries) {
      final type = entry.key;
      for (final offset in entry.value) {
        var pos = square;
        while (true) {
          pos += offset;
          if ((pos & 0x88) != 0) break;
          final piece = board[pos];
          if (piece != empty) {
            if ((piece & dead) == 0 && (piece & pieceMask) == type) {
              final c = piece & colorMask;
              if (byColors.contains(c)) mark(pos, c);
            }
            break; // Blocked by any piece
          }
        }
      }
    }

    // Pawns
    for (final color in byColors) {
      for (var i = 1; i <= 2; i++) {
        final offset = pawnOffsets[color][i];
        final pos = square - offset;
        if ((pos & 0x88) == 0) {
          final piece = board[pos];
          if (piece != empty &&
              (piece & dead) == 0 &&
              (piece & pieceMask) == pawn &&
              (piece & colorMask) == color) {
            mark(pos, color);
          }
        }
      }
    }

    return out;
  }
}

Map<int, int> capturePoints = {
  red | pawn: 1,
  red | knight: 3,
  red | bishop: 5,
  red | rook: 5,
  red | king: 3,
  blue | pawn: 1,
  blue | knight: 3,
  blue | bishop: 5,
  blue | rook: 5,
  blue | king: 3,
  yellow | pawn: 1,
  yellow | knight: 3,
  yellow | bishop: 5,
  yellow | rook: 5,
  yellow | king: 3,
  green | pawn: 1,
  green | knight: 3,
  green | bishop: 5,
  green | rook: 5,
  green | king: 3,
  dead | red | king: 3,
  dead | blue | king: 3,
  dead | yellow | king: 3,
  dead | green | king: 3,
};
