#include "board.h"
#include <sstream>

// --- Color / Piece char mappings ---
static uint8_t charToColor(char c) {
    switch (c) {
        case 'r': return RED;
        case 'b': return BLUE;
        case 'y': return YELLOW;
        case 'g': return GREEN;
        default:  return 0xFF;
    }
}

static char colorToChar(uint8_t c) {
    constexpr char chars[] = "rbyg";
    return (c < 4) ? chars[c] : '?';
}

static uint8_t charToPiece(char c) {
    switch (c) {
        case 'P': return PAWN;
        case 'N': return KNIGHT;
        case 'B': return BISHOP;
        case 'R': return ROOK;
        case 'K': return KING;
        default:  return 0xFF;
    }
}

static char pieceToChar(uint8_t p) {
    switch (p) {
        case PAWN:   return 'P';
        case KNIGHT: return 'N';
        case BISHOP: return 'B';
        case ROOK:   return 'R';
        case KING:   return 'K';
        default:     return '?';
    }
}

// ============================================================
// FEN Loading
// ============================================================
bool Board::load(const std::string& fen) {
    // Split by whitespace
    std::istringstream iss(fen);
    std::string position, pointsStr, turnStr;
    if (!(iss >> position >> pointsStr >> turnStr)) return false;

    clear();

    // Parse board position
    int square = 0;
    for (size_t i = 0; i < position.size(); i++) {
        char c = position[i];
        if (c == '/') {
            square += 8;  // skip to next rank (0x88 padding)
        } else if (isDigit(c)) {
            square += (c - '0');
        } else {
            bool isDead = (c == '*');
            if (isDead) {
                c = position[++i];
            }
            uint8_t color = charToColor(c);
            uint8_t piece = charToPiece(position[++i]);
            if (piece == KING) {
                if (!isDead) setColorLive(color);
            }
            board[square] = color | piece;
            if (isDead) {
                board[square] |= DEAD;
            }
            square++;
        }
    }

    // Parse points "r/b/y/g"
    std::istringstream pss(pointsStr);
    std::string tok;
    for (int i = 0; i < 4 && std::getline(pss, tok, '/'); i++) {
        points[i] = std::stoi(tok);
    }

    // Parse turn and optional ply
    turn = charToColor(turnStr[0]);
    if (iss >> tok) {
        ply = std::stoi(tok);
    } else {
        ply = 0;
    }

    nnue_acc.zero();

    if (turn != GAME_OVER) {
        posHistory[0] = computePositionHash();
        historyCount = 1;
        repStart = 0;
    }

    return true;
}

// ============================================================
// FEN Generation
// ============================================================
std::string Board::generateFen() const {
    std::string fen;
    int emptyCount = 0;

    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if (board[i] == EMPTY) {
            emptyCount++;
        } else {
            if (emptyCount > 0) {
                fen += std::to_string(emptyCount);
                emptyCount = 0;
            }
            if (board[i] & DEAD) fen += '*';
            fen += colorToChar(board[i] & COLOR_MASK);
            fen += pieceToChar(board[i] & PIECE_MASK);
        }

        if (((i + 1) & 0x88) != 0) {
            if (emptyCount > 0) {
                fen += std::to_string(emptyCount);
                emptyCount = 0;
            }
            if (i != SQ_H1) fen += '/';
            i += 8;  // skip 0x88 padding
        }
    }

    // Points
    fen += ' ';
    fen += std::to_string(points[RED]) + '/' +
           std::to_string(points[BLUE]) + '/' +
           std::to_string(points[YELLOW]) + '/' +
           std::to_string(points[GREEN]);

    // Turn
    fen += ' ';
    fen += colorToChar(turn);

    // Ply
    fen += ' ';
    fen += std::to_string(ply);

    return fen;
}

// ============================================================
// Move Generation
// ============================================================
int Board::generateMoves(Move* moves) const {
    int count = 0;

    if (turn == GAME_OVER) return 0;

    for (int from = SQ_A8; from <= SQ_H1; from++) {
        if ((from & 0x88) != 0) { from += 7; continue; }

        uint8_t piece = board[from];
        if (piece == EMPTY || (piece & COLOR_MASK) != turn) continue;
        if (piece & DEAD) continue;

        uint8_t pieceType = piece & PIECE_MASK;

        if (pieceType == PAWN) {
            // Push
            int to = from + PAWN_OFFSETS[turn][0];
            if ((to & 0x88) == 0 && board[to] == EMPTY) {
                moves[count++] = {from, to};
            }
            // Captures
            for (int j = 1; j <= 2; j++) {
                to = from + PAWN_OFFSETS[turn][j];
                if ((to & 0x88) != 0) continue;
                if (board[to] != EMPTY && (board[to] & COLOR_MASK) != turn) {
                    moves[count++] = {from, to};
                }
            }
        } else {
            const int* offsets;
            int numOffsets;
            bool slider;

            switch (pieceType) {
                case KNIGHT: offsets = KNIGHT_OFFSETS; numOffsets = 8; slider = false; break;
                case BISHOP: offsets = BISHOP_OFFSETS; numOffsets = 4; slider = true;  break;
                case ROOK:   offsets = ROOK_OFFSETS;   numOffsets = 4; slider = true;  break;
                case KING:   offsets = KING_OFFSETS;    numOffsets = 8; slider = false; break;
                default: continue;
            }

            for (int d = 0; d < numOffsets; d++) {
                int to = from;
                while (true) {
                    to += offsets[d];
                    if ((to & 0x88) != 0) break;

                    if (board[to] == EMPTY) {
                        moves[count++] = {from, to};
                    } else {
                        if ((board[to] & COLOR_MASK) != turn) {
                            moves[count++] = {from, to};
                        }
                        break;
                    }

                    if (!slider) break;
                }
            }
        }
    }

    // Resign is always an option
    moves[count++] = RESIGN_MOVE;
    return count;
}

// ============================================================
// Make Move
// ============================================================
void Board::makeMove(const Move& move, const NNUEModel* nnue) {
    if (undoCount >= 1024) return; // Safety check
    if (nnue && !nnue->loaded) nnue = nullptr;

    UndoInfo& undo = undoStack[undoCount++];
    undo.move = move;
    memcpy(undo.points, points, sizeof(points));
    undo.turn = turn;
    undo.liveColors = liveColors;
    undo.captured = EMPTY;
    undo.movedPiece = EMPTY;
    undo.promoted = 0;
    undo.newChecks = 0;
    undo.deadCount = 0;
    undo.prevRepStart = repStart;
    undo.prevHistoryCount = historyCount;
    undo.prevHalfmoveClock = halfmoveClock;

    // Ensure initial position is recorded even if board was set up manually (without load())
    if (historyCount == 0 && turn != GAME_OVER) {
        posHistory[0] = computePositionHash();
        historyCount = 1;
        repStart = 0;
    }

    // Initialize accumulator if needed
    if (nnue && !nnue_acc.initialized) {
        nnue->refresh_accumulator(*this, nnue_acc);
    }

    bool irreversible = (move == RESIGN_MOVE);

    if (move == RESIGN_MOVE) {
        markDead(turn, nnue, -1);
        undo.deadColors[undo.deadCount++] = turn;
    } else {
        // Record live enemy king squares and per-color attacker bitmasks BEFORE the move.
        // See RULES.md §4: a live enemy king is newly threatened if, after the move,
        // any active color d != c attacks it from a square that color d did not attack it from before.
        int enemyKingSq[4] = {-1, -1, -1, -1};
        uint64_t attackersBefore[4][4] = {};
        for (uint8_t color = 0; color < 4; color++) {
            if (color == turn || !isColorLive(color)) continue;
            int ksq = getKingSquare(color);
            enemyKingSq[color] = ksq;
            if (ksq != -1) {
                getSquareAttackers(ksq, liveColors & ~(1u << color), attackersBefore[color]);
            }
        }

        undo.captured = board[move.to];
        undo.movedPiece = board[move.from];
        irreversible = (undo.captured != EMPTY) || ((undo.movedPiece & PIECE_MASK) == PAWN);

        // 1. NNUE: Remove the moved piece and captured piece
        if (nnue) {
            nnue->update_feature(nnue_acc, board[move.from] & COLOR_MASK, board[move.from] & PIECE_MASK, move.from, false, false);
            if (board[move.to] != EMPTY) {
                nnue->update_feature(nnue_acc, board[move.to] & COLOR_MASK, board[move.to] & PIECE_MASK, move.to, (board[move.to] & DEAD) != 0, false);
            }
        }

        // 2. Points for capture
        if (board[move.to] != EMPTY) {
            points[turn] += capturePoints(board[move.to]);
        }

        // 3. King capture → mark color dead
        if ((board[move.to] & PIECE_MASK) == KING && !(board[move.to] & DEAD)) {
            uint8_t dc = board[move.to] & COLOR_MASK;
            // The king is physically being REMOVED from the board in the next step
            // because board[move.to] is overwritten. 
            // markDead will transition ALL OTHER pieces of dc to DEAD.
            // It will also skip move.to because we're about to put something else there.
            markDead(dc, nnue, move.to);
            undo.deadColors[undo.deadCount++] = dc;
        }

        // 4. Actually perform the move on the board
        board[move.to] = board[move.from];
        board[move.from] = EMPTY;

        // 5. Promotion
        if ((board[move.to] & PIECE_MASK) == PAWN) {
            bool promotes = false;
            switch (board[move.to] & COLOR_MASK) {
                case RED:    promotes = (move.to <= 7); break;
                case BLUE:   promotes = ((move.to & 7) == 7); break;
                case YELLOW: promotes = (move.to >= 112); break;
                case GREEN:  promotes = ((move.to & 7) == 0); break;
            }
            if (promotes) {
                undo.promoted = board[move.to];
                board[move.to] = (board[move.to] & COLOR_MASK) | ROOK;
            }
        }

        // 6. NNUE: Add the piece at its new location (after promotion)
        if (nnue) {
            nnue->update_feature(nnue_acc, board[move.to] & COLOR_MASK, board[move.to] & PIECE_MASK, move.to, false, true);
        }

        // 7. Double / triple check bonuses (newly threatened live enemy kings)
        int newChecks = 0;
        for (uint8_t color = 0; color < 4; color++) {
            if (color == turn || !isColorLive(color)) continue;
            int ksq = enemyKingSq[color];
            if (ksq == -1) continue;
            uint64_t attackersAfter[4];
            getSquareAttackers(ksq, liveColors & ~(1u << color), attackersAfter);
            bool newlyThreatened = false;
            for (int d = 0; d < 4; d++) {
                if ((attackersAfter[d] & ~attackersBefore[color][d]) != 0) {
                    newlyThreatened = true;
                    break;
                }
            }
            if (newlyThreatened) newChecks++;
        }

        if (newChecks == 2) { points[turn] += 1; undo.newChecks = 1; }
        else if (newChecks == 3) { points[turn] += 5; undo.newChecks = 5; }
    }

    // Advance turn
    if (popCount() <= 1) {
        if (popCount() == 1) {
            for (uint8_t c = 0; c < 4; c++) {
                if (isColorLive(c)) { deadKingPoints(c); break; }
            }
        }
        halfmoveClock = 0;
        turn = GAME_OVER;
    } else {
        do {
            turn = (turn + 1) & COLOR_MASK;
        } while (!isColorLive(turn));

        // Record position hash and check threefold repetition / 50-move rule
        uint64_t h = computePositionHash();
        if (historyCount < 1024) {
            posHistory[historyCount++] = h;
        }
        if (irreversible) {
            halfmoveClock = 0;
        } else {
            halfmoveClock++;
        }
        int reps = 1;
        if (irreversible || undo.newChecks > 0) {
            repStart = historyCount - 1;
        } else {
            reps = 0;
            for (int i = repStart; i < historyCount; i++) {
                if (posHistory[i] == h) reps++;
            }
        }
        if (reps >= 3 || halfmoveClock >= 50 * popCount()) {
            awardDrawPoints();
            turn = GAME_OVER;
        }
    }
    ply++;
}

// ============================================================
// Unmake Move
// ============================================
void Board::unmakeMove(const NNUEModel* nnue) {
    if (undoCount <= 0) return;
    if (nnue && !nnue->loaded) nnue = nullptr;
    UndoInfo& undo = undoStack[--undoCount];

    // NNUE: Remove the moved piece from its final location
    if (undo.move != RESIGN_MOVE && nnue) {
        nnue->update_feature(nnue_acc, board[undo.move.to] & COLOR_MASK, board[undo.move.to] & PIECE_MASK, undo.move.to, false, false);
    }

    // Restore board state for any colors marked dead
    for (int d = 0; d < undo.deadCount; d++) {
        uint8_t deadColor = undo.deadColors[d];
        for (int i = 0; i < 128; i++) {
            if (i & 0x88) { i += 7; continue; }
            if (board[i] != EMPTY && (board[i] & COLOR_MASK) == deadColor) {
                // Skip the captured king at move.to, it is restored below.
                if (nnue && (board[i] & DEAD) && (undo.move == RESIGN_MOVE || i != undo.move.to)) {
                    nnue->update_feature(nnue_acc, board[i] & COLOR_MASK, board[i] & PIECE_MASK, i, true, false);
                    nnue->update_feature(nnue_acc, board[i] & COLOR_MASK, board[i] & PIECE_MASK, i, false, true);
                }
                board[i] &= ~DEAD;
            }
        }
    }

    // NNUE: Restore moved piece and captured piece
    if (undo.move != RESIGN_MOVE && nnue) {
        nnue->update_feature(nnue_acc, undo.movedPiece & COLOR_MASK, undo.movedPiece & PIECE_MASK, undo.move.from, false, true);
        if (undo.captured != EMPTY) {
            nnue->update_feature(nnue_acc, undo.captured & COLOR_MASK, undo.captured & PIECE_MASK, undo.move.to, (undo.captured & DEAD) != 0, true);
        }
    }

    turn = undo.turn;
    liveColors = undo.liveColors;
    memcpy(points, undo.points, sizeof(points));
    repStart = undo.prevRepStart;
    historyCount = undo.prevHistoryCount;
    halfmoveClock = undo.prevHalfmoveClock;
    ply--;

    if (undo.move != RESIGN_MOVE) {
        if (undo.promoted != 0) {
            board[undo.move.to] = undo.promoted;
        }
        board[undo.move.from] = undo.movedPiece;
        board[undo.move.to] = undo.captured;
    }
}

// ============================================================
// King / Check detection
// ============================================================
int Board::getKingSquare(uint8_t color) const {
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        if (board[i] == (color | KING)) return i;
    }
    return -1;
}

bool Board::isKingInCheck(uint8_t color) const {
    int kingSq = getKingSquare(color);
    if (kingSq == -1) return false;
    uint32_t attackers = liveColors & ~(1u << color);
    return isSquareAttacked(kingSq, attackers);
}

bool Board::isSquareAttacked(int square, uint32_t byColors) const {
    return isSquareAttackedExcept(square, byColors, -1);
}

bool Board::isSquareAttackedExcept(int square, uint32_t byColors, int ignoreSq) const {
    for (int d = 0; d < 8; d++) {
        int pos = square + KNIGHT_OFFSETS[d];
        if ((pos & 0x88) == 0 && pos != ignoreSq) {
            uint8_t p = board[pos];
            if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == KNIGHT && (byColors & (1u << (p & COLOR_MASK)))) return true;
        }
    }
    for (int d = 0; d < 8; d++) {
        int pos = square + KING_OFFSETS[d];
        if ((pos & 0x88) == 0 && pos != ignoreSq) {
            uint8_t p = board[pos];
            if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == KING && (byColors & (1u << (p & COLOR_MASK)))) return true;
        }
    }
    struct { const int* offsets; int count; uint8_t type; } sliders[] = {{ROOK_OFFSETS, 4, ROOK}, {BISHOP_OFFSETS, 4, BISHOP}};
    for (auto& s : sliders) {
        for (int d = 0; d < s.count; d++) {
            int pos = square;
            while (true) {
                pos += s.offsets[d];
                if ((pos & 0x88) != 0) break;
                if (pos == ignoreSq) continue;
                uint8_t p = board[pos];
                if (p != EMPTY) {
                    if (!(p & DEAD) && (p & PIECE_MASK) == s.type && (byColors & (1u << (p & COLOR_MASK)))) return true;
                    break;
                }
            }
        }
    }
    for (uint8_t color = 0; color < 4; color++) {
        if (!(byColors & (1u << color))) continue;
        for (int j = 1; j <= 2; j++) {
            int pos = square - PAWN_OFFSETS[color][j];
            if ((pos & 0x88) == 0 && pos != ignoreSq) {
                uint8_t p = board[pos];
                if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == PAWN && (p & COLOR_MASK) == color) return true;
            }
        }
    }
    return false;
}

void Board::getSquareAttackers(int square, uint32_t byColors, uint64_t out[4]) const {
    out[0] = out[1] = out[2] = out[3] = 0;

    auto mark = [&](int pos, uint8_t color) {
        int sq64 = ((pos >> 4) << 3) | (pos & 7);
        out[color] |= (1ULL << sq64);
    };

    for (int d = 0; d < 8; d++) {
        int pos = square + KNIGHT_OFFSETS[d];
        if ((pos & 0x88) == 0) {
            uint8_t p = board[pos];
            if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == KNIGHT) {
                uint8_t c = p & COLOR_MASK;
                if (byColors & (1u << c)) mark(pos, c);
            }
        }
    }
    for (int d = 0; d < 8; d++) {
        int pos = square + KING_OFFSETS[d];
        if ((pos & 0x88) == 0) {
            uint8_t p = board[pos];
            if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == KING) {
                uint8_t c = p & COLOR_MASK;
                if (byColors & (1u << c)) mark(pos, c);
            }
        }
    }
    struct { const int* offsets; int count; uint8_t type; } sliders[] = {
        {ROOK_OFFSETS, 4, ROOK},
        {BISHOP_OFFSETS, 4, BISHOP}
    };
    for (auto& s : sliders) {
        for (int d = 0; d < s.count; d++) {
            int pos = square;
            while (true) {
                pos += s.offsets[d];
                if ((pos & 0x88) != 0) break;
                uint8_t p = board[pos];
                if (p != EMPTY) {
                    if (!(p & DEAD) && (p & PIECE_MASK) == s.type) {
                        uint8_t c = p & COLOR_MASK;
                        if (byColors & (1u << c)) mark(pos, c);
                    }
                    break;
                }
            }
        }
    }
    for (uint8_t color = 0; color < 4; color++) {
        if (!(byColors & (1u << color))) continue;
        for (int j = 1; j <= 2; j++) {
            int pos = square - PAWN_OFFSETS[color][j];
            if ((pos & 0x88) == 0) {
                uint8_t p = board[pos];
                if (p != EMPTY && !(p & DEAD) && (p & PIECE_MASK) == PAWN && (p & COLOR_MASK) == color) {
                    mark(pos, color);
                }
            }
        }
    }
}

// ============================================================
// Material
// ============================================================
int Board::getMaterial(uint8_t color) const {
    int total = 0;
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        uint8_t p = board[i];
        if (p != EMPTY && (p & COLOR_MASK) == color && !(p & DEAD)) total += capturePoints(p);
    }
    return total;
}

// ============================================================
// Internal helpers
// ============================================================
void Board::markDead(uint8_t deadColor, const NNUEModel* nnue, int skip_sq) {
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        if (board[i] != EMPTY && (board[i] & COLOR_MASK) == deadColor) {
            if (nnue && !(board[i] & DEAD) && i != skip_sq) {
                nnue->update_feature(nnue_acc, board[i] & COLOR_MASK, board[i] & PIECE_MASK, i, false, false);
                nnue->update_feature(nnue_acc, board[i] & COLOR_MASK, board[i] & PIECE_MASK, i, true, true);
            }
            board[i] |= DEAD;
        }
    }
    setColorDead(deadColor);
}

void Board::deadKingPoints(uint8_t color) {
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        if ((board[i] & (DEAD | PIECE_MASK)) == (DEAD | KING)) points[color] += 3;
    }
}

void Board::awardDrawPoints() {
    int survivors = popCount();
    if (survivors <= 1) return;

    int standingDeadKings = 0;
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        if ((board[i] & (DEAD | PIECE_MASK)) == (DEAD | KING)) {
            standingDeadKings++;
        }
    }

    // See RULES.md §5: each active survivor gets +2, plus an equal share of
    // any standing dead kings (3 points each).
    int bonus = 2 + (standingDeadKings * 3) / survivors;
    for (uint8_t c = 0; c < 4; c++) {
        if (isColorLive(c)) {
            points[c] += bonus;
        }
    }
}

namespace {
struct ZobristTable {
    uint64_t piece[64][40];
    uint64_t turnKey[4];

    static uint64_t splitmix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    ZobristTable() {
        uint64_t seed = 0x434841545552414AULL; // "CHATURAJ"
        for (int sq = 0; sq < 64; sq++) {
            for (int idx = 0; idx < 40; idx++) {
                seed = splitmix64(seed);
                piece[sq][idx] = seed;
            }
        }
        for (int t = 0; t < 4; t++) {
            seed = splitmix64(seed);
            turnKey[t] = seed;
        }
    }
};

const ZobristTable& zobrist() {
    static const ZobristTable table;
    return table;
}
} // namespace

uint64_t Board::computePositionHash() const {
    const auto& z = zobrist();
    uint64_t h = (turn < 4) ? z.turnKey[turn] : 0ULL;
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        uint8_t p = board[i];
        if (p == EMPTY) continue;
        int pt = ((p & PIECE_MASK) >> 2) - 1; // 0..4
        if (pt < 0 || pt >= 5) continue;
        int idx = ((p & DEAD) ? 20 : 0) + (p & COLOR_MASK) * 5 + pt;
        int sq64 = ((i >> 4) << 3) | (i & 7);
        h ^= z.piece[sq64][idx];
    }
    return h;
}
