#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include "board.h"
#include "mcts.h"
#include "nnue.h"

static std::string moveToUci(const Move& m) {
    if (m == RESIGN_MOVE) return "resign";
    char buf[8];
    buf[0] = 'a' + (m.from & 7);
    buf[1] = '8' - (m.from >> 4);
    buf[2] = 'a' + (m.to & 7);
    buf[3] = '8' - (m.to >> 4);
    buf[4] = '\0';
    return std::string(buf);
}

static bool uciToMove(const std::string& s, Move& out) {
    if (s == "resign") {
        out = RESIGN_MOVE;
        return true;
    }
    if (s.size() < 4) return false;
    int fc = s[0] - 'a', fr = '8' - s[1];
    int tc = s[2] - 'a', tr = '8' - s[3];
    if (fc < 0 || fc > 7 || fr < 0 || fr > 7 || tc < 0 || tc > 7 || tr < 0 || tr > 7)
        return false;
    out = {(fr << 4) | fc, (tr << 4) | tc};
    return true;
}

int main(int argc, char* argv[]) {
    std::string nnuePath = (argc > 1) ? argv[1] : "nnue/checkpoints/gen12.nnue";
    NNUEModel nnue;
    if (!nnue.load(nnuePath)) {
        fprintf(stderr, "Failed to load NNUE: %s\n", nnuePath.c_str());
        return 1;
    }

    Board board;
    board.reset();
    MCTS mcts(42, &nnue);
    std::unique_ptr<Node> root = std::make_unique<Node>();
    uint64_t rootHash = board.computePositionHash();
    int rootPoints[4] = {0, 0, 0, 0};

    auto resetTree = [&]() {
        root = std::make_unique<Node>();
        rootHash = board.computePositionHash();
        memcpy(rootPoints, board.points, sizeof(rootPoints));
    };

    auto treeMatches = [&]() {
        return root &&
               rootHash == board.computePositionHash() &&
               memcmp(rootPoints, board.points, sizeof(rootPoints)) == 0;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;

        if (cmd == "NEW") {
            unsigned seed = 42;
            if (iss >> seed) {
                mcts = MCTS(seed, &nnue);
            }
            board.reset();
            resetTree();
            printf("OK\n");
            fflush(stdout);
        } else if (cmd == "MOVE") {
            std::string uci;
            iss >> uci;
            Move m;
            if (!uciToMove(uci, m)) {
                printf("ERR bad_move %s\n", uci.c_str());
            } else {
                bool canReuse = treeMatches();
                board.makeMove(m, &nnue);
                if (canReuse && board.turn != GAME_OVER) {
                    root = MCTS::advanceRoot(std::move(root), m);
                    rootHash = board.computePositionHash();
                    memcpy(rootPoints, board.points, sizeof(rootPoints));
                } else {
                    resetTree();
                }
                printf("OK\n");
            }
            fflush(stdout);
        } else if (cmd == "GO") {
            int timeMs = 150;
            iss >> timeMs;
            if (board.turn == GAME_OVER) {
                printf("BEST resign 0 0\n");
                fflush(stdout);
                continue;
            }
            if (!treeMatches()) {
                resetTree();
            }
            auto t0 = std::chrono::steady_clock::now();
            int totalIters = 0;
            while (true) {
                mcts.search(*root, board, 64);
                totalIters += 64;
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
                if (elapsed >= timeMs) break;
            }
            auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            Move best = mcts.bestMove(*root);
            printf("BEST %s %d %lld\n", moveToUci(best).c_str(), totalIters, (long long)elapsedMs);
            fflush(stdout);
        } else if (cmd == "QUIT") {
            break;
        }
    }
    return 0;
}
