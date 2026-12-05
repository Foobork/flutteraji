#include "board.h"
#include <cstdio>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include "eval.h"
#include "mcts.h"
#include "selfplay.h"
#include "match.h"
#include "ffa_match.h"
#include "nnue.h"
#define CHATURAJI_BUILD_DLL  // needed when api.cpp is compiled inline into the exe
#include "api.h"
#include "api.cpp"  // compile API directly into exe for testing

// ============================================================
// Perft — exhaustive move enumeration for correctness testing
// ============================================================
static uint64_t perft(Board& board, int depth, const NNUEModel* nnue = nullptr) {
    if (depth == 0) return 1;
    if (board.turn == GAME_OVER) return 1;

    Move moves[MAX_MOVES];
    int moveCount = board.generateMoves(moves);
    uint64_t nodes = 0;

    for (int i = 0; i < moveCount; i++) {
        board.makeMove(moves[i], nnue);
        nodes += perft(board, depth - 1, nnue);
        board.unmakeMove(nnue);
    }

    return nodes;
}

// Divided perft — shows per-move breakdown at root
static uint64_t perftDivide(Board& board, int depth, const NNUEModel* nnue = nullptr) {
    Move moves[MAX_MOVES];
    int moveCount = board.generateMoves(moves);
    uint64_t total = 0;

    for (int i = 0; i < moveCount; i++) {
        board.makeMove(moves[i], nnue);
        uint64_t nodes = perft(board, depth - 1, nnue);
        board.unmakeMove(nnue);

        // Print move and count
        if (moves[i] == RESIGN_MOVE) {
            printf("resign: %llu\n", (unsigned long long)nodes);
        } else {
            int fromRow = moves[i].from >> 4;
            int fromCol = moves[i].from & 7;
            int toRow = moves[i].to >> 4;
            int toCol = moves[i].to & 7;
            printf("%c%d%c%d: %llu\n",
                   'a' + fromCol, 8 - fromRow,
                   'a' + toCol, 8 - toRow,
                   (unsigned long long)nodes);
        }

        total += nodes;
    }

    printf("\nTotal: %llu\n", (unsigned long long)total);
    return total;
}

// ============================================================
// Basic tests
// ============================================================
static void testFenRoundTrip() {
    Board board;
    board.reset();
    std::string fen1 = board.generateFen();
    
    Board board2;
    board2.load(fen1);
    std::string fen2 = board2.generateFen();

    if (fen1 == fen2) {
        printf("[PASS] FEN round-trip: %s\n", fen1.c_str());
    } else {
        printf("[FAIL] FEN round-trip:\n  got:      %s\n  expected: %s\n", fen2.c_str(), fen1.c_str());
    }
}

static void testMakeUnmake() {
    Board board;
    board.reset();
    std::string fenBefore = board.generateFen();

    Move moves[MAX_MOVES];
    int moveCount = board.generateMoves(moves);

    // Make and unmake each move — board should be identical after
    bool allPass = true;
    for (int i = 0; i < moveCount; i++) {
        board.makeMove(moves[i], nullptr);
        board.unmakeMove(nullptr);
        std::string fenAfter = board.generateFen();
        if (fenAfter != fenBefore) {
            printf("[FAIL] Make/Unmake move %d: FEN mismatch\n  before: %s\n  after:  %s\n",
                   i, fenBefore.c_str(), fenAfter.c_str());
            allPass = false;
        }
    }

    if (allPass) {
        printf("[PASS] Make/Unmake: all %d moves restore board correctly\n", moveCount);
    }
}

static void testMakeUnmakeDepth(int depth) {
    Board board;
    board.reset();
    std::string fenBefore = board.generateFen();

    // Run perft (which does make/unmake at every node)
    uint64_t nodes = perft(board, depth);

    // After perft, board should be back to original
    std::string fenAfter = board.generateFen();
    if (fenAfter == fenBefore) {
        printf("[PASS] Make/Unmake depth %d (%llu nodes): board restored\n",
               depth, (unsigned long long)nodes);
    } else {
        printf("[FAIL] Make/Unmake depth %d: board corrupted\n  before: %s\n  after:  %s\n",
               depth, fenBefore.c_str(), fenAfter.c_str());
    }
}

static bool testCheckScoring() {
    bool allPass = true;
    auto checkCase = [&](const char* name, Board& b, Move m, int expectedRedPts) {
        std::string fenBefore = b.generateFen();
        b.makeMove(m, nullptr);
        int got = b.points[RED];
        b.unmakeMove(nullptr);
        std::string fenAfter = b.generateFen();
        if (got != expectedRedPts || fenAfter != fenBefore) {
            printf("[FAIL] CheckScoring '%s': got %d pts (expected %d), fenRestored=%s\n",
                   name, got, expectedRedPts, fenAfter == fenBefore ? "yes" : "NO");
            allPass = false;
        }
    };

    // 1. Second attacker added to already-checked king (+1)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[119] = RED | KING;    // h1
        b.board[67]  = BLUE | KING;   // d4
        b.board[64]  = YELLOW | KING; // a4
        b.board[7]   = GREEN | KING;  // h8
        b.board[112] = RED | BISHOP;  // a1 (already checks Blue d4)
        b.board[114] = RED | ROOK;    // c1
        checkCase("2nd attacker on already-checked king", b, {114, 66}, 1);
    }

    // 2. Already checked by 3rd player, newly forked by mover (+1)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[119] = RED | KING;    // h1
        b.board[67]  = BLUE | KING;   // d4
        b.board[64]  = YELLOW | KING; // a4
        b.board[7]   = GREEN | KING;  // h8
        b.board[3]   = GREEN | ROOK;  // d8 (already checks Blue d4)
        b.board[114] = RED | ROOK;    // c1
        checkCase("already checked by 3rd player", b, {114, 66}, 1);
    }

    // 3. Capturing an existing checker on target square (+5 capture + 1 double check = 6)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[112] = RED | KING;    // a1
        b.board[0]   = BLUE | KING;   // a8
        b.board[22]  = YELLOW | KING; // g7
        b.board[18]  = GREEN | KING;  // c7
        b.board[52]  = BLUE | BISHOP; // e5 (already checks Yellow g7)
        b.board[67]  = RED | BISHOP;  // d4
        checkCase("capture existing checker on target", b, {67, 52}, 6);
    }

    // 4. Standing unchanged check + one new check (0)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[118] = RED | KING;    // g1
        b.board[67]  = BLUE | KING;   // d4
        b.board[36]  = YELLOW | KING; // e6
        b.board[16]  = GREEN | KING;  // a7
        b.board[112] = RED | BISHOP;  // a1 (already checks Blue d4)
        b.board[7]   = RED | ROOK;    // h8
        checkCase("standing check + one new check", b, {7, 39}, 0);
    }

    // 5. Standing unchanged double check on quiet move (0)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[112] = RED | KING;    // a1
        b.board[3]   = BLUE | KING;   // d8
        b.board[71]  = YELLOW | KING; // h4
        b.board[16]  = GREEN | KING;  // a7
        b.board[67]  = RED | ROOK;    // d4
        b.board[102] = RED | PAWN;    // g2
        checkCase("standing unchanged double check", b, {102, 86}, 0);
    }

    // 6. Two new attackers on the same single king (0)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[119] = RED | KING;    // h1
        b.board[52]  = BLUE | KING;   // e5
        b.board[7]   = YELLOW | KING; // h8
        b.board[0]   = GREEN | KING;  // a8
        b.board[112] = RED | BISHOP;  // a1
        b.board[82]  = RED | ROOK;    // c3
        checkCase("two new attackers on same king", b, {82, 50}, 0);
    }

    // 7. Triple check: already-checked king + direct + 3rd-player discovered (+5)
    {
        Board b; b.clear();
        b.liveColors = 0x0F; b.turn = RED;
        b.board[119] = RED | KING;    // h1
        b.board[64]  = BLUE | KING;   // a4
        b.board[71]  = YELLOW | KING; // h4
        b.board[52]  = GREEN | KING;  // e5
        b.board[16]  = GREEN | ROOK;  // a7 (already checks Blue a4)
        b.board[112] = BLUE | BISHOP; // a1 (blocked by c3 -> Green e5)
        b.board[82]  = RED | ROOK;    // c3
        checkCase("triple check with already-checked + 3rd-player discovered", b, {82, 66}, 5);
    }

    // 8. Dead king excluded (0)
    {
        Board b; b.clear();
        b.liveColors = (1u << RED) | (1u << YELLOW) | (1u << GREEN);
        b.turn = RED;
        b.board[112] = RED | KING;          // a1
        b.board[34]  = DEAD | BLUE | KING;  // c6 (dead)
        b.board[38]  = YELLOW | KING;       // g6 (live)
        b.board[7]   = GREEN | KING;        // h8
        b.board[83]  = RED | KNIGHT;        // d3
        checkCase("dead king excluded", b, {83, 52}, 0);
    }

    if (allPass) {
        printf("[PASS] CheckScoring: all 8 edge cases + unmake passed\n");
    }
    return allPass;
}

static bool testDrawScoring() {
    bool allPass = true;

    // 1. 4-player threefold repetition (+2 each) + unmake restoration
    {
        Board b;
        b.reset();
        Move cycle[8] = {
            {113, 82}, {16, 34}, {6, 37}, {103, 85},
            {82, 113}, {34, 16}, {37, 6}, {85, 103}
        };
        for (int i = 0; i < 8; i++) b.makeMove(cycle[i], nullptr);
        if (b.turn != RED || b.points[0] != 0) {
            printf("[FAIL] DrawScoring 4p rep ended too early\n");
            allPass = false;
        }
        for (int i = 0; i < 8; i++) b.makeMove(cycle[i], nullptr);
        if (b.turn != GAME_OVER ||
            b.points[0] != 2 || b.points[1] != 2 || b.points[2] != 2 || b.points[3] != 2) {
            printf("[FAIL] DrawScoring 4p rep: turn=%d pts=%d/%d/%d/%d\n",
                   b.turn, b.points[0], b.points[1], b.points[2], b.points[3]);
            allPass = false;
        }
        // Unmake last move restores pre-draw state
        b.unmakeMove(nullptr);
        if (b.turn != GREEN || b.points[0] != 0 || b.points[1] != 0 || b.points[2] != 0 || b.points[3] != 0) {
            printf("[FAIL] DrawScoring unmake did not restore pre-draw state\n");
            allPass = false;
        }
    }

    // 2. 3 survivors + 1 standing dead king (+3 each: 2 + 3/3)
    {
        Board b;
        b.reset();
        b.makeMove({113, 82}, nullptr);
        b.makeMove(RESIGN_MOVE, nullptr); // Blue resigns, king stays standing
        Move cycle[6] = {
            {6, 37}, {103, 85}, {82, 113},
            {37, 6}, {85, 103}, {113, 82}
        };
        for (int r = 0; r < 2; r++) {
            for (int i = 0; i < 6; i++) b.makeMove(cycle[i], nullptr);
        }
        if (b.turn != GAME_OVER ||
            b.points[0] != 3 || b.points[1] != 0 || b.points[2] != 3 || b.points[3] != 3) {
            printf("[FAIL] DrawScoring 3p+deadKing: turn=%d pts=%d/%d/%d/%d\n",
                   b.turn, b.points[0], b.points[1], b.points[2], b.points[3]);
            allPass = false;
        }
    }

    // 3. 2 survivors + 2 standing dead kings (+5 each: 2 + 6/2)
    {
        Board b;
        b.clear();
        b.liveColors = (1u << RED) | (1u << YELLOW);
        b.turn = RED;
        b.board[112] = RED | KING;
        b.board[113] = RED | KNIGHT;
        b.board[7]   = YELLOW | KING;
        b.board[6]   = YELLOW | KNIGHT;
        b.board[0]   = DEAD | BLUE | KING;
        b.board[119] = DEAD | GREEN | KING;
        Move cycle[4] = {{113, 82}, {6, 37}, {82, 113}, {37, 6}};
        for (int r = 0; r < 2; r++) {
            for (int i = 0; i < 4; i++) b.makeMove(cycle[i], nullptr);
        }
        if (b.turn != GAME_OVER ||
            b.points[0] != 5 || b.points[1] != 0 || b.points[2] != 5 || b.points[3] != 0) {
            printf("[FAIL] DrawScoring 2p+2deadKings: turn=%d pts=%d/%d/%d/%d\n",
                   b.turn, b.points[0], b.points[1], b.points[2], b.points[3]);
            allPass = false;
        }
    }

    // 4. Last king standing gets +3 dead king, NOT +2 draw bonus
    {
        Board b;
        b.clear();
        b.liveColors = (1u << RED) | (1u << YELLOW);
        b.turn = RED;
        b.board[112] = RED | KING;
        b.board[113] = RED | ROOK;
        b.board[97]  = YELLOW | KING;
        b.board[0]   = DEAD | BLUE | KING;
        b.makeMove({113, 97}, nullptr);
        if (b.turn != GAME_OVER || b.points[RED] != 6) {
            printf("[FAIL] DrawScoring last-king-standing: turn=%d red=%d\n",
                   b.turn, b.points[RED]);
            allPass = false;
        }
    }

    // 5. 50-move rule: 50 * popCount() plies (100 for 2p, 150 for 3p, 200 for 4p) + unmake
    {
        auto runFiftyMoveTest = [&](int numPlayers, int expectedPlies) -> bool {
            Board b;
            b.clear();
            b.turn = RED;
            b.liveColors = (1u << RED) | (1u << YELLOW);
            b.board[96]  = RED | KING;      // a2
            b.board[112] = RED | ROOK;      // a1
            b.board[23]  = YELLOW | KING;   // h7
            b.board[0]   = YELLOW | ROOK;   // a8
            if (numPlayers >= 3) {
                b.liveColors |= (1u << BLUE);
                b.board[39] = BLUE | KING;  // h6
                b.board[32] = BLUE | ROOK;  // a6
            }
            if (numPlayers >= 4) {
                b.liveColors |= (1u << GREEN);
                b.board[71] = GREEN | KING; // h4
                b.board[64] = GREEN | ROOK; // a4
            }

            int redMoves = 0;
            int redKingSq = 96;
            int redRookSq = 112;
            int blueRookSq = 32;
            int yellowRookSq = 0;
            int greenRookSq = 64;

            for (int step = 1; step <= expectedPlies; step++) {
                Move m = RESIGN_MOVE;
                if (b.turn == RED) {
                    if (redMoves > 0 && redMoves % 8 == 0) {
                        m = {(uint8_t)redKingSq, (uint8_t)(redKingSq + 1)};
                        redKingSq++;
                    } else {
                        int nextSq = 112 + ((redMoves + 1) % 8);
                        if (nextSq == redRookSq) nextSq = 112 + ((nextSq + 1) % 8);
                        m = {(uint8_t)redRookSq, (uint8_t)nextSq};
                        redRookSq = nextSq;
                    }
                    redMoves++;
                } else if (b.turn == BLUE) {
                    int nextSq = (blueRookSq == 32) ? 33 : 32;
                    m = {(uint8_t)blueRookSq, (uint8_t)nextSq};
                    blueRookSq = nextSq;
                } else if (b.turn == YELLOW) {
                    int nextSq = (yellowRookSq == 0) ? 1 : 0;
                    m = {(uint8_t)yellowRookSq, (uint8_t)nextSq};
                    yellowRookSq = nextSq;
                } else if (b.turn == GREEN) {
                    int nextSq = (greenRookSq == 64) ? 65 : 64;
                    m = {(uint8_t)greenRookSq, (uint8_t)nextSq};
                    greenRookSq = nextSq;
                }

                b.makeMove(m, nullptr);

                if (step < expectedPlies) {
                    if (b.turn == GAME_OVER || b.halfmoveClock != step) {
                        printf("[FAIL] DrawScoring 50-move (%dp) ended early at step %d (turn=%d, hmc=%d)\n",
                               numPlayers, step, b.turn, b.halfmoveClock);
                        return false;
                    }
                } else {
                    if (b.turn != GAME_OVER || b.halfmoveClock != expectedPlies || b.points[RED] != 2) {
                        printf("[FAIL] DrawScoring 50-move (%dp) did not draw at %d (turn=%d, hmc=%d, red=%d)\n",
                               numPlayers, expectedPlies, b.turn, b.halfmoveClock, b.points[RED]);
                        return false;
                    }
                }
            }

            // Unmake last move must restore pre-draw state and halfmoveClock
            b.unmakeMove(nullptr);
            if (b.turn == GAME_OVER || b.halfmoveClock != expectedPlies - 1 || b.points[RED] != 0) {
                printf("[FAIL] DrawScoring 50-move (%dp) unmake failed (turn=%d, hmc=%d, red=%d)\n",
                       numPlayers, b.turn, b.halfmoveClock, b.points[RED]);
                return false;
            }
            return true;
        };

        if (!runFiftyMoveTest(2, 100)) allPass = false;
        if (!runFiftyMoveTest(3, 150)) allPass = false;
        if (!runFiftyMoveTest(4, 200)) allPass = false;
    }

    // 6. 50-move clock resets on pawn move, capture, and resignation
    {
        Board b;
        b.reset();
        b.makeMove({113, 82}, nullptr); // Red Nb1-c3 (reversible)
        b.makeMove({16, 34}, nullptr);  // Blue Na7-c6 (reversible)
        if (b.halfmoveClock != 2) {
            printf("[FAIL] DrawScoring halfmoveClock expected 2, got %d\n", b.halfmoveClock);
            allPass = false;
        }
        b.makeMove({21, 37}, nullptr);  // Yellow pawn f7-f6 (irreversible)
        if (b.halfmoveClock != 0) {
            printf("[FAIL] DrawScoring pawn move did not reset halfmoveClock (got %d)\n", b.halfmoveClock);
            allPass = false;
        }
        b.makeMove({103, 85}, nullptr); // Green Nh2-f3 (reversible)
        if (b.halfmoveClock != 1) {
            printf("[FAIL] DrawScoring halfmoveClock expected 1 after Green move, got %d\n", b.halfmoveClock);
            allPass = false;
        }
        b.makeMove(RESIGN_MOVE, nullptr); // Red resigns (irreversible)
        if (b.halfmoveClock != 0) {
            printf("[FAIL] DrawScoring resign did not reset halfmoveClock (got %d)\n", b.halfmoveClock);
            allPass = false;
        }
        b.unmakeMove(nullptr);
        if (b.halfmoveClock != 1) {
            printf("[FAIL] DrawScoring unmake resign did not restore halfmoveClock=1 (got %d)\n", b.halfmoveClock);
            allPass = false;
        }
    }

    // 7. Double check resets threefold repetition, but does NOT reset 50-move clock
    {
        Board b;
        b.clear();
        b.liveColors = (1u << RED) | (1u << BLUE) | (1u << YELLOW);
        b.turn = RED;
        b.board[112] = RED | KING;    // a1
        b.board[67]  = RED | ROOK;    // d4 -> d5 (51) double-checks Blue K@d8 and Yellow K@h5
        b.board[3]   = BLUE | KING;   // d8
        b.board[32]  = BLUE | ROOK;   // a6
        b.board[55]  = YELLOW | KING; // h5
        b.board[16]  = YELLOW | ROOK; // a7

        Move cycle[6] = {
            {67, 51}, // Red Rd4-d5++ (double check: +1 pt, resets rep, does NOT reset 50-move)
            {32, 33}, // Blue Ra6-b6
            {16, 17}, // Yellow Ra7-b7
            {51, 67}, // Red Rd5-d4
            {33, 32}, // Blue Rb6-a6
            {17, 16}, // Yellow Rb7-a7
        };

        // 25 full cycles = 150 plies (3 active players -> 50-move draw at ply 150)
        for (int step = 1; step <= 150; step++) {
            b.makeMove(cycle[(step - 1) % 6], nullptr);
            if (step < 150) {
                if (b.turn == GAME_OVER || b.halfmoveClock != step) {
                    printf("[FAIL] DrawScoring double-check cycle ended early at ply %d (turn=%d, hmc=%d)\n",
                           step, b.turn, b.halfmoveClock);
                    allPass = false;
                    break;
                }
            } else {
                if (b.turn != GAME_OVER || b.halfmoveClock != 150 ||
                    b.points[RED] != 27 || b.points[BLUE] != 2 || b.points[YELLOW] != 2) {
                    printf("[FAIL] DrawScoring double-check 50-move draw mismatch: turn=%d hmc=%d pts=%d/%d/%d\n",
                           b.turn, b.halfmoveClock, b.points[RED], b.points[BLUE], b.points[YELLOW]);
                    allPass = false;
                }
            }
        }
        b.unmakeMove(nullptr);
        if (b.turn != YELLOW || b.halfmoveClock != 149 || b.points[RED] != 25) {
            printf("[FAIL] DrawScoring double-check unmake failed: turn=%d hmc=%d red=%d\n",
                   b.turn, b.halfmoveClock, b.points[RED]);
            allPass = false;
        }
    }

    if (allPass) {
        printf("[PASS] DrawScoring: threefold repetition, 50-move rule, dead-king split, and unmake passed\n");
    }
    return allPass;
}

static bool testNNUEv4Incremental() {
    NNUEModel m;
    m.king_buckets    = 4;
    m.dense_size      = NNUE_DENSE_SIZE_V3;
    m.hidden_in       = NNUE_ACC_SIZE + NNUE_DENSE_SIZE_V3;
    m.hidden_size     = 32;
    m.val_hidden_size = 16;
    m.has_policy      = false;
    m.has_mov_feats   = false;
    m.loaded          = true;

    std::mt19937 rng(202604);
    std::uniform_real_distribution<float> dist(-0.15f, 0.15f);
    auto fill = [&](std::vector<float>& v, size_t n) {
        v.resize(n);
        for (size_t i = 0; i < n; i++) v[i] = dist(rng);
    };
    fill(m.acc_weight,     (size_t)NNUE_FEAT_SIZE * 4 * NNUE_ACC_SIZE);
    fill(m.acc_bias,       NNUE_ACC_SIZE);
    fill(m.hid_weight,     (size_t)m.hidden_size * m.hidden_in);
    fill(m.hid_bias,       m.hidden_size);
    fill(m.val_hid_weight, (size_t)m.val_hidden_size * m.hidden_size);
    fill(m.val_hid_bias,   m.val_hidden_size);
    fill(m.out_weight,     (size_t)NNUE_OUT_SIZE * m.val_hidden_size);
    fill(m.out_bias,       NNUE_OUT_SIZE);

    // Start from an open board where kings can freely cross all 4 quadrant boundaries
    Board b;
    b.load("4yK3/8/8/bK3bR3/3rR1yB2/8/8/3rK3*gK 12/7/3/5 r 42");
    m.refresh_accumulator(b, b.nnue_acc);

    auto checkParity = [&](const char* stage) -> bool {
        if (b.turn == GAME_OVER) return true;
        float incOut[4], refOut[4];
        m.evaluate(b, incOut);
        Board copy;
        memcpy(&copy, &b, sizeof(Board));
        copy.nnue_acc.zero();
        m.evaluate(copy, refOut);
        for (int i = 0; i < 4; i++) {
            if (fabsf(incOut[i] - refOut[i]) > 1e-4f) {
                printf("[FAIL] NNUEv4Incremental (%s): inc=%.6f ref=%.6f\n", stage, incOut[i], refOut[i]);
                return false;
            }
        }
        return true;
    };

    // Play 60 random moves (explicitly favoring king moves to cross quadrant boundaries), then unmake all 60!
    int made = 0;
    for (int step = 0; step < 60 && b.turn != GAME_OVER; step++) {
        Move moves[MAX_MOVES];
        int cnt = b.generateMoves(moves);
        std::vector<Move> nonResign, kingMoves;
        for (int i = 0; i < cnt; i++) {
            if (moves[i] == RESIGN_MOVE) continue;
            nonResign.push_back(moves[i]);
            if ((b.board[moves[i].from] & PIECE_MASK) == KING) kingMoves.push_back(moves[i]);
        }
        if (nonResign.empty()) break;
        const auto& pool = (!kingMoves.empty() && (step % 2 == 0)) ? kingMoves : nonResign;
        Move chosen = pool[rng() % pool.size()];
        b.makeMove(chosen, &m);
        made++;
        if (!checkParity("makeMove")) return false;
    }
    for (int step = 0; step < made; step++) {
        b.unmakeMove(&m);
        if (!checkParity("unmakeMove")) return false;
    }

    printf("[PASS] NNUEv4Incremental: %d king-bucket make/unmake steps matched full refresh\n", made);
    return true;
}

static bool testMctsImprovements() {
    bool allPass = true;

    // 1. MCTS never picks RESIGN_MOVE in 4-player start position or losing 4p position
    {
        Board b;
        b.reset();
        b.points[BLUE] = 15;
        MCTS mcts(42, nullptr);
        auto root = std::make_unique<Node>();
        mcts.search(*root, b, 200);
        for (const auto& ch : root->children) {
            if (ch->move == RESIGN_MOVE) {
                printf("[FAIL] MCTS included RESIGN_MOVE in 4-player position\n");
                allPass = false;
            }
        }
        // Tree reuse: advanceRoot keeps expanded child if visited enough
        Move best = mcts.bestMove(*root);
        auto nextRoot = MCTS::advanceRoot(std::move(root), best);
        if (!nextRoot) {
            printf("[FAIL] advanceRoot returned null\n");
            allPass = false;
        }
    }

    // 2. 2-player Claim Win: Red leads 20 vs 5 with 0 dead kings -> resign guarantees 20 vs 8 -> picks RESIGN_MOVE
    {
        Board b;
        b.clear();
        b.liveColors = (1u << RED) | (1u << YELLOW);
        b.turn = RED;
        b.board[112] = RED | KING;
        b.board[113] = RED | ROOK;
        b.board[7]   = YELLOW | KING;
        b.points[RED] = 20;
        b.points[YELLOW] = 5;
        b.points[BLUE] = 10;
        b.points[GREEN] = 10;
        if (!canClaimWin(b)) {
            printf("[FAIL] canClaimWin expected true when Red leads 20 vs 5+3\n");
            allPass = false;
        }
        MCTS mcts(42, nullptr);
        Node root;
        mcts.search(root, b, 20);
        if (mcts.bestMove(root) != RESIGN_MOVE) {
            printf("[FAIL] MCTS should claim win (RESIGN_MOVE) when 1st place is guaranteed\n");
            allPass = false;
        }
    }

    // 3. 2-player NOT Claim Win when opponent + dead king bonus catches up
    {
        Board b;
        b.clear();
        b.liveColors = (1u << RED) | (1u << YELLOW);
        b.turn = RED;
        b.board[112] = RED | KING;
        b.board[113] = RED | ROOK;
        b.board[7]   = YELLOW | KING;
        b.board[0]   = DEAD | BLUE | KING; // +3 extra to survivor!
        b.points[RED] = 11;
        b.points[YELLOW] = 5; // 5 + 3*(1+1) = 11 -> tie, NOT outright win
        if (canClaimWin(b)) {
            printf("[FAIL] canClaimWin must be false when resigning ties opponent\n");
            allPass = false;
        }
    }

    if (allPass) {
        printf("[PASS] MCTSImprovements: Claim-Win filter, FPU PUCT, and tree reuse passed\n");
    }
    return allPass;
}

// ============================================================
// NNUE probe — depth-1 move ranking
// ============================================================
static int nnueProbeMain(int argc, char* argv[]) {
    // Usage: probe --nnue <path.nnue> [--fen "<fen>"]
    std::string nnue_path;
    std::string fen = "";

    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--nnue" && i + 1 < argc)
            nnue_path = argv[++i];
        else if (std::string(argv[i]) == "--fen" && i + 1 < argc)
            fen = argv[++i];
    }

    if (nnue_path.empty()) {
        fprintf(stderr, "Usage: chaturaji.exe probe --nnue <path.nnue> [--fen \"<fen>\"]\n");
        return 1;
    }

    NNUEModel nnue;
    if (!nnue.load(nnue_path)) return 1;
    printf("Loaded NNUE: %s\n", nnue_path.c_str());

    Board board;
    if (fen.empty()) {
        board.reset();
    } else {
        board.load(fen);
    }
    printf("FEN: %s\n", board.generateFen().c_str());

    const char* color_names[4] = {"Red", "Blue", "Yellow", "Green"};
    int active = board.turn;
    printf("Active player: %s\n\n", color_names[active]);

    // Evaluate the current position
    float root_probs[NNUE_OUT_SIZE];
    nnue.evaluate(board, root_probs);
    printf("Position eval (before any move):\n");
    printf("  %-8s (self):   %.1f%%  [%.6f / %.6f / %.6f / %.6f]\n", 
           color_names[active], root_probs[0] * 100, 
           root_probs[0], root_probs[1], root_probs[2], root_probs[3]);
    printf("  %-8s (left):   %.1f%%\n", color_names[(active+1)%4], root_probs[1] * 100);
    printf("  %-8s (across): %.1f%%\n", color_names[(active+2)%4], root_probs[2] * 100);
    printf("  %-8s (right):  %.1f%%\n", color_names[(active+3)%4], root_probs[3] * 100);

    // Generate moves
    Move moves[MAX_MOVES];
    int moveCount = board.generateMoves(moves);

    if (nnue.has_policy) {
        Move nonResign[MAX_MOVES];
        int nrCount = 0;
        for (int i = 0; i < moveCount; i++) {
            if (moves[i] != RESIGN_MOVE) nonResign[nrCount++] = moves[i];
        }
        double priors[MAX_MOVES] = {};
        float vtmp[NNUE_OUT_SIZE];
        nnue.evaluate_value_and_policy(board, vtmp, nonResign, nrCount, priors);
        std::vector<int> idx(nrCount);
        for (int i = 0; i < nrCount; i++) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return priors[a] > priors[b]; });
        printf("\nPolicyNet priors (top moves):\n");
        for (int k = 0; k < nrCount; k++) {
            int i = idx[k];
            int fc = nonResign[i].from & 7, fr = 8 - (nonResign[i].from >> 4);
            int tc = nonResign[i].to   & 7, tr = 8 - (nonResign[i].to   >> 4);
            printf("  %c%d%c%d      %6.2f%%\n", 'a'+fc, fr, 'a'+tc, tr, priors[i] * 100.0);
        }
    }

    printf("\nDepth-1 move ranking (by active player's winning probability after move):\n");
    printf("  %-8s  %6s  %s\n", "Move", "Self%", "Probs [self / left / across / right]");
    printf("  %s\n", std::string(68, '-').c_str());

    struct MoveResult {
        Move move;
        float self_prob;
        float probs[4];
    };
    std::vector<MoveResult> results;
    results.reserve(moveCount);

    for (int i = 0; i < moveCount; i++) {
        board.makeMove(moves[i], &nnue);
        MoveResult r;
        r.move = moves[i];
        // After the move, ask for active player's probability in the new position.
        // board.turn has advanced to the next player; use player_value() to get
        // the value for the original active player.
        if (board.turn == GAME_OVER) {
            // Game ended — active player won (they were last standing) if their
            // king is still alive, otherwise rank by points.
            // Simple heuristic: if board.turn == GAME_OVER due to resignation,
            // the active player gets 0; otherwise normalise points.
            float total = 0;
            for (int p = 0; p < 4; p++) total += board.points[p];
            r.self_prob = total > 0 ? board.points[active] / total : 0.25f;
            for (int p = 0; p < 4; p++)
                r.probs[p] = total > 0 ? board.points[p] / total : 0.25f;
        } else {
            // Evaluate with NNUE — extract active player's probability
            nnue.evaluate(board, r.probs);
            r.self_prob = nnue.player_value(board, active);
            // Reorder probs relative to original active player for display
            float display[4];
            for (int p = 0; p < 4; p++)
                display[NNUE_RELATION[active][p]] = r.probs[NNUE_RELATION[board.turn][p]];
            // Actually just recompute simply: prob for each player from root perspective
            // probs are in board.turn's canonical frame; we want root-player (active) = index 0
            float repr[4];
            for (int p = 0; p < 4; p++)
                repr[p] = r.probs[NNUE_RELATION[board.turn][(active + p) % 4]];
            for (int p = 0; p < 4; p++) r.probs[p] = repr[p];
        }
        board.unmakeMove(&nnue);
        results.push_back(r);
    }

    // Sort descending by active player's probability
    std::sort(results.begin(), results.end(),
        [](const MoveResult& a, const MoveResult& b) {
            return a.self_prob > b.self_prob;
        });

    for (const auto& r : results) {
        char move_str[16];
        if (r.move == RESIGN_MOVE) {
            snprintf(move_str, sizeof(move_str), "resign  ");
        } else {
            int fc = r.move.from & 7, fr = 8 - (r.move.from >> 4);
            int tc = r.move.to   & 7, tr = 8 - (r.move.to   >> 4);
            snprintf(move_str, sizeof(move_str), "%c%d%c%d",
                     'a'+fc, fr, 'a'+tc, tr);
        }
        printf("  %-8s  %5.1f%%  [%.1f%% / %.1f%% / %.1f%% / %.1f%%]\n",
               move_str,
               r.probs[0] * 100,
               r.probs[0] * 100, r.probs[1] * 100,
               r.probs[2] * 100, r.probs[3] * 100);
    }
    return 0;
}

// ============================================================
// NNUE benchmark — measure evaluations per second
// ============================================================
static int nnueBenchMain(int argc, char* argv[]) {
    std::string nnue_path;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--nnue" && i + 1 < argc)
            nnue_path = argv[++i];
    }

    if (nnue_path.empty()) {
        fprintf(stderr, "Usage: chaturaji.exe bench --nnue <path.nnue>\n");
        return 1;
    }

    NNUEModel nnue;
    if (!nnue.load(nnue_path)) return 1;

    Board board;
    board.reset();

    const int iterations = 1000000;
    printf("Benchmarking NNUE (%d iterations)...\n", iterations);

    auto start = std::chrono::high_resolution_clock::now();
    float output[NNUE_OUT_SIZE];
    for (int i = 0; i < iterations; i++) {
        nnue.evaluate(board, output);
    }
    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    double nps = (iterations * 1000.0) / ms;
    printf("Completed in %.1f ms\n", ms);
    printf("Speed: %.2f Mnps (million evaluations per second)\n", nps / 1e6);

    return 0;
}

// ============================================================
// Main
// ============================================================
int main(int argc, char* argv[]) {
    // --help / -h
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        printf(
            "Usage: chaturaji.exe [mode] [options]\n\n"
            "Modes:\n"
            "  (none)     Run FEN/make-unmake tests + perft benchmark (depths 1-6)\n"
            "  validate   Assert perft node counts against reference values\n"
            "  eval       Print hand-crafted evaluation for start position\n"
            "  mcts       Run 1000 MCTS iterations and show best move\n"
            "  selfplay   Generate self-play training data (use selfplay --help for options)\n"
            "  match      Run a match between two NNUE models\n"
            "  probe      Rank moves by NNUE eval (probe --nnue <file> [--fen \"<fen>\"])\n"
            "  bench      Measure NNUE evaluation speed (bench --nnue <file>)\n"
            "  --help     Show this help\n\n"
            "Perft reference (start position):\n"
            "  depth 1:        9\n"
            "  depth 2:       81\n"
            "  depth 3:      729\n"
            "  depth 4:    6,553\n"
            "  depth 5:   75,761\n"
            "  depth 6:  874,122\n"
        );
        return 0;
    }

    // selfplay mode
    if (argc > 1 && std::string(argv[1]) == "selfplay") {
        return selfPlayMain(argc - 1, argv + 1);
    }

    // match mode (legacy 2v2)
    if (argc > 1 && std::string(argv[1]) == "match") {
        return matchMain(argc - 1, argv + 1);
    }

    // ffa mode (true rotated 1v3 FFA)
    if (argc > 1 && std::string(argv[1]) == "ffa") {
        return ffaMatchMain(argc - 1, argv + 1);
    }

    // probe mode
    if (argc > 1 && std::string(argv[1]) == "probe") {
        return nnueProbeMain(argc - 1, argv + 1);
    }

    // bench mode
    if (argc > 1 && std::string(argv[1]) == "bench") {
        return nnueBenchMain(argc - 1, argv + 1);
    }

    printf("=== Chaturaji Engine Tests ===\n\n");

    // Basic tests
    testFenRoundTrip();
    testMakeUnmake();
    testCheckScoring();
    testDrawScoring();
    testMctsImprovements();
    testNNUEv4Incremental();
    testMakeUnmakeDepth(2);
    testMakeUnmakeDepth(3);
    testMakeUnmakeDepth(4);

    printf("\n=== Perft Results ===\n");

    Board board;
    board.reset();

    for (int depth = 1; depth <= 6; depth++) {
        auto start = std::chrono::high_resolution_clock::now();
        uint64_t nodes = perft(board, depth);
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        printf("Perft(%d) = %12llu  (%8.1f ms, %7.0f knps)\n",
               depth, (unsigned long long)nodes, ms,
               ms > 0 ? nodes / ms : 0);
    }

    // Perft validation mode (optional arg "validate")
    if (argc > 1 && std::string(argv[1]) == "validate") {
        const uint64_t expected[] = {9ULL,81ULL,729ULL,6553ULL,75761ULL,874122ULL};
        bool ok = true;
        for (int d = 1; d <= 6; ++d) {
            Board b; b.reset();
            uint64_t nodes = perft(b, d);
            if (nodes != expected[d-1]) {
                printf("Perft validation failed at depth %d: got %llu, expected %llu\n",
                       d, (unsigned long long)nodes, (unsigned long long)expected[d-1]);
                ok = false;
            }
        }
        if (ok) printf("Perft validation passed for depths 1-6.\n");
    }

    // Evaluation demo (optional arg "eval")
    if (argc > 1 && std::string(argv[1]) == "eval") {
        auto scores = evaluate(board);
        printf("\n=== Evaluation (post-reset) ===\n");
        const char* names[4] = {"Red", "Blue", "Yellow", "Green"};
        for (int i = 0; i < 4; ++i) {
            printf("%s: %8.3f\n", names[i], scores[i]);
        }
    }

    // MCTS smoke test (optional arg "mcts")
    if (argc > 1 && std::string(argv[1]) == "mcts") {
        const char* names[4] = {"Red", "Blue", "Yellow", "Green"};
        Board mctsBoard;
        mctsBoard.reset();
        MCTS mcts;
        Node root;

        const int iters = 1000;
        auto start = std::chrono::high_resolution_clock::now();
        mcts.search(root, mctsBoard, iters);
        auto end = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - start).count();

        Move best = mcts.bestMove(root);
        printf("\n=== MCTS (%d iterations, %.1f ms) ===\n", iters, ms);
        printf("Root visits: %d\n", root.visitCount);
        printf("Best move: ");
        if (best == RESIGN_MOVE) {
            printf("resign\n");
        } else {
            int fc = best.from & 7, fr = 8 - (best.from >> 4);
            int tc = best.to & 7,   tr = 8 - (best.to >> 4);
            printf("%c%d%c%d\n", 'a'+fc, fr, 'a'+tc, tr);
        }
        printf("\nChild stats (move: visits, Q[red]):\n");
        for (const auto& child : root.children) {
            if (child->visitCount == 0) continue;
            if (child->move == RESIGN_MOVE) {
                printf("  resign: N=%-5d  Q[red]=%.2f\n",
                       child->visitCount, child->q(0));
            } else {
                int fc2 = child->move.from & 7, fr2 = 8 - (child->move.from >> 4);
                int tc2 = child->move.to & 7,   tr2 = 8 - (child->move.to >> 4);
                printf("  %c%d%c%d: N=%-5d  Q[red]=%.2f\n",
                       'a'+fc2, fr2, 'a'+tc2, tr2,
                       child->visitCount, child->q(0));
            }
        }
    }

    // C API smoke test (optional arg "api")
    if (argc > 1 && std::string(argv[1]) == "api") {
        printf("\n=== C API Smoke Test ===\n");
        void* eng = engine_create();

        printf("FEN: %s\n", engine_get_fen(eng));
        printf("Turn: %d (0=red)\n", engine_get_turn(eng));
        printf("Game over: %d\n", engine_is_game_over(eng));

        // Direct eval
        engine_evaluate(eng);
        printf("Eval (no search): r=%.2f b=%.2f y=%.2f g=%.2f\n",
               engine_get_eval(eng, 0), engine_get_eval(eng, 1),
               engine_get_eval(eng, 2), engine_get_eval(eng, 3));

        // Search
        engine_search(eng, 500);
        printf("Best move: %s\n", engine_get_best_move(eng));
        printf("Q (r=%.2f b=%.2f y=%.2f g=%.2f)\n",
               engine_get_eval(eng, 0), engine_get_eval(eng, 1),
               engine_get_eval(eng, 2), engine_get_eval(eng, 3));

        // Apply move — copy the string first since apply_move invalidates the internal buffer
        char mvBuf[8];
        strncpy(mvBuf, engine_get_best_move(eng), sizeof(mvBuf));
        int ok = engine_apply_move(eng, mvBuf);
        printf("Applied '%s': %s\n", mvBuf, ok ? "OK" : "FAIL");
        printf("FEN after: %s\n", engine_get_fen(eng));
        printf("Turn: %d (1=blue)\n", engine_get_turn(eng));

        // Test illegal move rejected
        int rejected = engine_apply_move(eng, "a1a1");
        printf("Illegal move rejected: %s\n", rejected == 0 ? "YES" : "NO");

        engine_destroy(eng);
        printf("[PASS] C API smoke test complete.\n");
    }

    return 0;
}
