#pragma once
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include "board.h"
#include "mcts.h"

// ============================================================
// Self-play configuration
// ============================================================
struct SelfPlayConfig {
    int         games         = 100;   // number of games to play
    int         iters         = 400;   // full-search MCTS iterations per move
    int         fastIters     = 0;     // Playout Cap fast-search iters (0 = disabled, all moves full)
    double      fullProb      = 1.0;   // probability of full search & recording when fastIters > 0
    double      openRandProb  = 0.0;   // probability of starting with a clean random 4-ply opening
    int         tempPlies     = 8;     // plies with temperature > 0 (opening diversity)
    double      dirichletEps  = 0.20;  // root Dirichlet noise epsilon (0 = disabled)
    int         seed          = 42;
    int         threads       = 6;     // parallel worker threads
    const char* outFile       = "selfplay.txt";
    const char* nnuePath      = nullptr;
    bool        verbose       = false; // print game summaries to stderr
};

// ============================================================
// One recorded position
// ============================================================
struct PolicyVisit {
    Move move;
    int  visits;
};

struct PositionRecord {
    char   fen[256];
    int    rankPoints[4];   // filled in at game end: 6/4/2/0
    float  rootQ[4];        // MCTS evaluation (average outcome) after search
    std::vector<PolicyVisit> policy; // all non-resign legal moves & visit counts
};

// ============================================================
// Play a single game and return the list of position records
// (FEN at each ply before the move, plus final rank-points)
// ============================================================
static std::vector<PositionRecord> playSingleGame(
    const SelfPlayConfig& cfg, std::mt19937& rng, int gameIdx, NNUEModel* nnueModel)
{
    Board board;
    board.reset();
    std::vector<PositionRecord> records;
    int ply = 0;

    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    // Optional clean random 4-ply opening (excluding starting king squares so no king hangs)
    if (cfg.openRandProb > 0.0 && uni01(rng) < cfg.openRandProb) {
        static constexpr int START_KING_SQ[4] = { 115, 48, 4, 71 }; // d1, a5, e8, h4
        for (int op = 0; op < 4 && board.turn != GAME_OVER; op++) {
            Move moves[MAX_MOVES];
            int cnt = board.generateMoves(moves);
            Move clean[MAX_MOVES];
            int nClean = 0;
            for (int i = 0; i < cnt; i++) {
                if (moves[i] == RESIGN_MOVE) continue;
                bool isKing = false;
                for (int k = 0; k < 4; k++) {
                    if (moves[i].from == START_KING_SQ[k]) { isKing = true; break; }
                }
                if (!isKing) clean[nClean++] = moves[i];
            }
            if (nClean == 0) break;
            std::uniform_int_distribution<int> pick(0, nClean - 1);
            board.makeMove(clean[pick(rng)], nnueModel);
            ply++;
        }
    }

    MCTS mcts(rng(), nnueModel);  // use parent rng for child seed
    const bool useCap = (cfg.fastIters > 0 && cfg.fullProb < 1.0);

    while (board.turn != GAME_OVER) {
        bool isFull = !useCap || (uni01(rng) < cfg.fullProb);
        int moveIters = isFull ? cfg.iters : cfg.fastIters;
        double moveDir = isFull ? cfg.dirichletEps : 0.0;

        // Run MCTS from this position
        Node root;
        mcts.search(root, board, moveIters, moveDir);

        // Only record full-search positions (KataGo Playout Cap Randomization)
        if (isFull) {
            PositionRecord rec;
            std::string fen = board.generateFen();
            strncpy(rec.fen, fen.c_str(), sizeof(rec.fen) - 1);
            rec.fen[sizeof(rec.fen) - 1] = '\0';
            memset(rec.rankPoints, 0, sizeof(rec.rankPoints));
            
            // Store MCTS evaluations (root Q-values)
            if (root.visitCount > 0) {
                for (int c = 0; c < 4; c++) {
                    rec.rootQ[c] = static_cast<float>(root.qSum[c] / root.visitCount);
                }
            } else {
                for (int c = 0; c < 4; c++) rec.rootQ[c] = 3.0f;
            }

            // Store ALL non-resign legal moves and their MCTS visit counts for PolicyNet training
            rec.policy.reserve(root.children.size());
            for (const auto& child : root.children) {
                if (child->move != RESIGN_MOVE) {
                    rec.policy.push_back({child->move, child->visitCount});
                }
            }

            records.push_back(std::move(rec));
        }

        // Move selection:
        // - during opening (ply < tempPlies): sample proportional to visit^1 (temperature=1)
        // - after opening: argmax (most visited)
        Move chosen;
        if (ply < cfg.tempPlies && !root.children.empty()) {
            // Build distribution proportional to visit counts
            std::vector<double> weights;
            std::vector<Move> candidateMoves;
            for (const auto& child : root.children) {
                if (child->visitCount > 0) {
                    weights.push_back(static_cast<double>(child->visitCount));
                    candidateMoves.push_back(child->move);
                }
            }
            if (!candidateMoves.empty()) {
                std::discrete_distribution<int> dist(weights.begin(), weights.end());
                chosen = candidateMoves[dist(rng)];
            } else {
                chosen = mcts.bestMove(root);
            }
        } else {
            chosen = mcts.bestMove(root);
        }

        board.makeMove(chosen, nnueModel);
        ply++;

        // Safety valve: cap game length to avoid infinite games
        if (ply > 512) break;
    }

    // If capped with multiple active players remaining, award draw survivor points
    if (board.turn != GAME_OVER) {
        board.awardDrawPoints();
        board.turn = GAME_OVER;
    }

    // Compute final rank-points from the terminal board state
    auto rankPts = calculateRankPoints(board.points);

    // Fill rank-points into every recorded position
    for (auto& rec : records) {
        for (int c = 0; c < 4; c++) rec.rankPoints[c] = rankPts[c];
    }

    if (cfg.verbose) {
        fprintf(stderr, "Game %d: %d plies, points r=%d b=%d y=%d g=%d, ranks r=%d b=%d y=%d g=%d\n",
                gameIdx + 1, ply,
                board.points[0], board.points[1], board.points[2], board.points[3],
                rankPts[0], rankPts[1], rankPts[2], rankPts[3]);
    }

    return records;
}

// ============================================================
// Run self-play and write output file (Multi-threaded)
// ============================================================
static int runSelfPlay(const SelfPlayConfig& cfg) {
    FILE* out = fopen(cfg.outFile, "w");
    if (!out) {
        fprintf(stderr, "Error: cannot open output file: %s\n", cfg.outFile);
        return 1;
    }

    NNUEModel nnue;
    if (cfg.nnuePath) {
        if (!nnue.load(cfg.nnuePath)) {
            fprintf(stderr, "Error: failed to load NNUE from: %s\n", cfg.nnuePath);
            fclose(out);
            return 1;
        }
    }

    int numThreads = std::max(1, cfg.threads);

    fprintf(stderr, "Self-play: %d games, %d iters/move (fast=%d, fullProb=%.2f, openRand=%.2f), %d temp-plies, %d threads, seed=%d\n",
            cfg.games, cfg.iters, cfg.fastIters, cfg.fullProb, cfg.openRandProb, cfg.tempPlies, numThreads, cfg.seed);
    if (cfg.nnuePath) fprintf(stderr, "Model:     %s\n", cfg.nnuePath);
    else              fprintf(stderr, "Model:     Hand-crafted evaluator (baseline)\n");
    fprintf(stderr, "Output:    %s\n\n", cfg.outFile);

    std::atomic<int> nextGame{0};
    std::atomic<int> completedGames{0};
    std::atomic<long long> totalPositions{0};
    std::mutex outMutex;

    auto worker = [&](int threadId) {
        std::mt19937 rng(cfg.seed + threadId * 10007);
        while (true) {
            int g = nextGame.fetch_add(1);
            if (g >= cfg.games) break;

            auto records = playSingleGame(cfg, rng, g, nnue.loaded ? &nnue : nullptr);

            {
                std::lock_guard<std::mutex> lock(outMutex);
                for (const auto& rec : records) {
                    fprintf(out, "%s | %d %d %d %d | %.3f %.3f %.3f %.3f",
                            rec.fen,
                            rec.rankPoints[0], rec.rankPoints[1],
                            rec.rankPoints[2], rec.rankPoints[3],
                            rec.rootQ[0], rec.rootQ[1],
                            rec.rootQ[2], rec.rootQ[3]);
                    if (!rec.policy.empty()) {
                        fputs(" |", out);
                        for (const auto& pv : rec.policy) {
                            int fc = pv.move.from & 7, fr = 8 - (pv.move.from >> 4);
                            int tc = pv.move.to   & 7, tr = 8 - (pv.move.to   >> 4);
                            fprintf(out, " %c%d%c%d:%d",
                                    'a' + fc, fr, 'a' + tc, tr, pv.visits);
                        }
                    }
                    fputc('\n', out);
                }
                fflush(out);
            }

            totalPositions += records.size();
            int done = ++completedGames;

            if (done % 10 == 0 || done == cfg.games) {
                fprintf(stderr, "  completed %d/%d games  (%lld positions)\n",
                        done, cfg.games, totalPositions.load());
            }
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < numThreads; t++) {
        threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
        if (th.joinable()) th.join();
    }

    fclose(out);
    fprintf(stderr, "\nDone. Wrote %lld positions to %s\n", totalPositions.load(), cfg.outFile);
    return 0;
}

// ============================================================
// Parse self-play CLI arguments
// ============================================================
static int selfPlayMain(int argc, char* argv[]) {
    SelfPlayConfig cfg;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if ((arg == "--games" || arg == "-g") && i + 1 < argc) {
            cfg.games = std::stoi(argv[++i]);
        } else if ((arg == "--iters" || arg == "-n") && i + 1 < argc) {
            cfg.iters = std::stoi(argv[++i]);
        } else if ((arg == "--fast-iters") && i + 1 < argc) {
            cfg.fastIters = std::stoi(argv[++i]);
        } else if ((arg == "--full-prob") && i + 1 < argc) {
            cfg.fullProb = std::stod(argv[++i]);
        } else if ((arg == "--open-random") && i + 1 < argc) {
            cfg.openRandProb = std::stod(argv[++i]);
        } else if ((arg == "--temp-plies") && i + 1 < argc) {
            cfg.tempPlies = std::stoi(argv[++i]);
        } else if ((arg == "--dirichlet") && i + 1 < argc) {
            cfg.dirichletEps = std::stod(argv[++i]);
        } else if ((arg == "--threads" || arg == "-t") && i + 1 < argc) {
            cfg.threads = std::stoi(argv[++i]);
        } else if ((arg == "--out" || arg == "-o") && i + 1 < argc) {
            cfg.outFile = argv[++i];
        } else if ((arg == "--nnue") && i + 1 < argc) {
            cfg.nnuePath = argv[++i];
        } else if ((arg == "--seed") && i + 1 < argc) {
            cfg.seed = std::stoi(argv[++i]);
        } else if (arg == "--verbose" || arg == "-v") {
            cfg.verbose = true;
        } else if (arg == "--help" || arg == "-h") {
            printf(
                "Usage: chaturaji.exe selfplay [options]\n\n"
                "Options:\n"
                "  --games N       Number of games to play (default: 100)\n"
                "  --iters N       MCTS iterations per move (default: 400)\n"
                "  --temp-plies N  Opening plies with sampling (default: 8)\n"
                "  --threads N     Number of parallel worker threads (default: 6)\n"
                "  --out FILE      Output file path (default: selfplay.txt)\n"
                "  --nnue FILE     NNUE model file (.nnue)\n"
                "  --seed N        Random seed (default: 42)\n"
                "  --verbose       Print game summaries to stderr\n"
            );
            return 0;
        }
    }

    return runSelfPlay(cfg);
}
