#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "board.h"
#include "mcts.h"
#include "nnue.h"

struct FFAMatchConfig {
    std::string candidate;
    std::string baseline;
    int openings   = 25;   // 4 games per opening (100 games total; 200 if symmetric)
    int iters      = 1000;
    int openPlies  = 4;
    int threads    = 8;
    int seed       = 2026;
    bool symmetric = false; // if true, also play 1x baseline vs 3x candidate
    bool verbose   = false;
    MCTSConfig candMcts{};
    MCTSConfig baseMcts{};
};

struct FFAGameResult {
    double pairwise;      // chess.com FFA score in [0, 1] for candidate seat(s)
    double rankPts;       // 6/4/2/0 rank points for candidate
    int    rawPts;        // candidate raw score
    double oppRawPts;     // mean opponent raw score
    double places[4];     // fractional 1st/2nd/3rd/4th
    int    plies;
    bool   candidateSolo; // true = 1xCand vs 3xBase; false = 1xBase vs 3xCand
};

static double computePairwiseScore(const int pts[4], int seat) {
    double s = 0.0;
    for (int j = 0; j < 4; j++) {
        if (j == seat) continue;
        if (pts[seat] > pts[j]) s += 1.0;
        else if (pts[seat] == pts[j]) s += 0.5;
    }
    return s / 3.0;
}

static void computePlacements(const int pts[4], int seat, double out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0.0;
    int better = 0, tied = 0;
    for (int j = 0; j < 4; j++) {
        if (pts[j] > pts[seat]) better++;
        else if (pts[j] == pts[seat]) tied++;
    }
    double frac = 1.0 / tied;
    for (int p = better; p < better + tied; p++) {
        out[p] = frac;
    }
}

static std::vector<Move> generateRandomOpening(std::mt19937& rng, int plies) {
    Board b;
    b.reset();
    std::vector<Move> opening;
    for (int p = 0; p < plies && b.turn != GAME_OVER; p++) {
        Move moves[MAX_MOVES];
        int count = b.generateMoves(moves);
        std::vector<Move> valid;
        for (int i = 0; i < count; i++) {
            if (moves[i] != RESIGN_MOVE) valid.push_back(moves[i]);
        }
        if (valid.empty()) break;
        std::uniform_int_distribution<size_t> dist(0, valid.size() - 1);
        Move chosen = valid[dist(rng)];
        opening.push_back(chosen);
        b.makeMove(chosen);
    }
    return opening;
}

static FFAGameResult playSingleFFAGame(
    const std::vector<Move>& opening,
    int soloSeat,
    bool candidateSolo,
    int iters,
    unsigned seed,
    NNUEModel* candModel,
    NNUEModel* baseModel,
    const MCTSConfig& candMcts,
    const MCTSConfig& baseMcts)
{
    Board board;
    board.reset();
    for (const auto& m : opening) {
        board.makeMove(m);
    }

    std::mt19937 rng(seed);
    auto seatIsCand = [&](int seat) { return (seat == soloSeat) ? candidateSolo : !candidateSolo; };
    std::array<MCTS, 4> mcts = {
        MCTS(rng(), seatIsCand(0) ? candModel : baseModel, seatIsCand(0) ? candMcts : baseMcts),
        MCTS(rng(), seatIsCand(1) ? candModel : baseModel, seatIsCand(1) ? candMcts : baseMcts),
        MCTS(rng(), seatIsCand(2) ? candModel : baseModel, seatIsCand(2) ? candMcts : baseMcts),
        MCTS(rng(), seatIsCand(3) ? candModel : baseModel, seatIsCand(3) ? candMcts : baseMcts),
    };
    std::array<std::unique_ptr<Node>, 4> roots;
    for (int c = 0; c < 4; c++) roots[c] = std::make_unique<Node>();

    int ply = (int)opening.size();
    while (board.turn != GAME_OVER && ply < 400) {
        int t = board.turn;
        mcts[t].search(*roots[t], board, iters);
        Move best = mcts[t].bestMove(*roots[t]);
        board.makeMove(best);
        if (board.turn != GAME_OVER) {
            for (int c = 0; c < 4; c++) {
                roots[c] = MCTS::advanceRoot(std::move(roots[c]), best);
            }
        }
        ply++;
    }

    if (board.turn != GAME_OVER) {
        board.awardDrawPoints();
        board.turn = GAME_OVER;
    }

    auto rp = calculateRankPoints(board.points);
    FFAGameResult res{};
    res.plies = ply;
    res.candidateSolo = candidateSolo;

    if (candidateSolo) {
        res.pairwise = computePairwiseScore(board.points, soloSeat);
        res.rankPts  = (double)rp[soloSeat];
        res.rawPts   = board.points[soloSeat];
        double oppSum = 0.0;
        for (int c = 0; c < 4; c++) if (c != soloSeat) oppSum += board.points[c];
        res.oppRawPts = oppSum / 3.0;
        computePlacements(board.points, soloSeat, res.places);
    } else {
        // 1x baseline vs 3x candidate: measure candidate perspective as 1 - baseline_solo_score
        double basePw = computePairwiseScore(board.points, soloSeat);
        res.pairwise = 1.0 - basePw;
        double candRp = 0.0, candRaw = 0.0;
        for (int c = 0; c < 4; c++) {
            if (c != soloSeat) {
                candRp += rp[c];
                candRaw += board.points[c];
                double pl[4];
                computePlacements(board.points, c, pl);
                for (int p = 0; p < 4; p++) res.places[p] += pl[p] / 3.0;
            }
        }
        res.rankPts   = candRp / 3.0;
        res.rawPts    = (int)std::round(candRaw / 3.0);
        res.oppRawPts = (double)board.points[soloSeat];
    }

    return res;
}

static int runFFAMatch(const FFAMatchConfig& cfg) {
    NNUEModel candModel, baseModel;
    bool useCand = (cfg.candidate != "none");
    bool useBase = (cfg.baseline  != "none");

    if (useCand && !candModel.load(cfg.candidate)) {
        fprintf(stderr, "Error loading candidate NNUE: %s\n", cfg.candidate.c_str());
        return 1;
    }
    if (useBase && !baseModel.load(cfg.baseline)) {
        fprintf(stderr, "Error loading baseline NNUE: %s\n", cfg.baseline.c_str());
        return 1;
    }

    // Generate deterministic paired random openings
    std::mt19937 openRng(cfg.seed);
    std::vector<std::vector<Move>> openings;
    openings.reserve(cfg.openings);
    for (int o = 0; o < cfg.openings; o++) {
        openings.push_back(generateRandomOpening(openRng, cfg.openPlies));
    }

    struct Task { int openIdx; int soloSeat; bool candSolo; };
    std::vector<Task> tasks;
    for (int o = 0; o < cfg.openings; o++) {
        for (int seat = 0; seat < 4; seat++) {
            tasks.push_back({o, seat, true});
        }
        if (cfg.symmetric) {
            for (int seat = 0; seat < 4; seat++) {
                tasks.push_back({o, seat, false});
            }
        }
    }

    const int totalGames = (int)tasks.size();
    const int numThreads = std::max(1, cfg.threads);

    printf("============================================================\n");
    printf("  1v3 FFA Match (%d games, %d iters/move, %d threads)\n",
           totalGames, cfg.iters, numThreads);
    printf("============================================================\n");
    printf("Candidate : %s (hidden=%d%s | C=%.2f FPU=%.2f cBase=%.0f)\n",
           useCand ? cfg.candidate.c_str() : "Hand-crafted",
           useCand ? candModel.hidden_size : 0,
           (useCand && candModel.has_policy) ? ", policy" : "",
           cfg.candMcts.uctC, cfg.candMcts.fpuReduction, cfg.candMcts.cBase);
    printf("Baseline  : %s (hidden=%d%s | C=%.2f FPU=%.2f cBase=%.0f)\n",
           useBase ? cfg.baseline.c_str() : "Hand-crafted",
           useBase ? baseModel.hidden_size : 0,
           (useBase && baseModel.has_policy) ? ", policy" : "",
           cfg.baseMcts.uctC, cfg.baseMcts.fpuReduction, cfg.baseMcts.cBase);
    printf("Format    : %s (%d paired %d-ply openings x 4 seat rotations)\n\n",
           cfg.symmetric ? "Symmetric (1v3 + 3v1)" : "1x Candidate vs 3x Baseline",
           cfg.openings, cfg.openPlies);
    fflush(stdout);

    std::vector<FFAGameResult> results(totalGames);
    std::atomic<int> nextTask{0};
    std::atomic<int> doneCount{0};
    std::mutex printMutex;

    auto t0 = std::chrono::steady_clock::now();

    auto worker = [&](int /*tid*/) {
        while (true) {
            int idx = nextTask.fetch_add(1);
            if (idx >= totalGames) break;
            const auto& task = tasks[idx];
            unsigned gSeed = (unsigned)(cfg.seed * 10007 + idx * 7919 + 13);
            results[idx] = playSingleFFAGame(
                openings[task.openIdx],
                task.soloSeat,
                task.candSolo,
                cfg.iters,
                gSeed,
                useCand ? &candModel : nullptr,
                useBase ? &baseModel : nullptr,
                cfg.candMcts,
                cfg.baseMcts);

            int done = doneCount.fetch_add(1) + 1;
            if (cfg.verbose || done % 20 == 0 || done == totalGames) {
                std::lock_guard<std::mutex> lk(printMutex);
                double sumPw = 0.0;
                int cnt = 0;
                for (int i = 0; i < totalGames; i++) {
                    if (results[i].plies > 0) { sumPw += results[i].pairwise; cnt++; }
                }
                double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  Progress: %3d/%d games (%.1fs) | running FFA score: %.3f\n",
                       done, totalGames, sec, cnt > 0 ? sumPw / cnt : 0.5);
                fflush(stdout);
            }
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < numThreads; t++) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    auto summarize = [&](const char* label, bool filterMode, bool wantSolo) {
        std::vector<double> pws, rps;
        double rawSum = 0.0, oppRawSum = 0.0;
        double pl[4] = {0, 0, 0, 0};
        for (const auto& r : results) {
            if (filterMode && r.candidateSolo != wantSolo) continue;
            pws.push_back(r.pairwise);
            rps.push_back(r.rankPts);
            rawSum += r.rawPts;
            oppRawSum += r.oppRawPts;
            for (int p = 0; p < 4; p++) pl[p] += r.places[p];
        }
        int n = (int)pws.size();
        if (n == 0) return;

        double pwMean = 0.0, rpMean = 0.0;
        for (int i = 0; i < n; i++) { pwMean += pws[i]; rpMean += rps[i]; }
        pwMean /= n;
        rpMean /= n;

        double pwVar = 0.0, rpVar = 0.0;
        for (int i = 0; i < n; i++) {
            pwVar += (pws[i] - pwMean) * (pws[i] - pwMean);
            rpVar += (rps[i] - rpMean) * (rps[i] - rpMean);
        }
        double pw2se = (n > 1) ? 2.0 * std::sqrt(pwVar / (n - 1) / n) : 0.0;
        double rp2se = (n > 1) ? 2.0 * std::sqrt(rpVar / (n - 1) / n) : 0.0;

        printf("\n[%s] (%d games)\n", label, n);
        printf("  FFA Pairwise : %.3f +- %.3f  (0.500 = even)\n", pwMean, pw2se);
        printf("  Rank Points  : %.2f +- %.2f / 6.00  (3.00 = even)\n", rpMean, rp2se);
        printf("  Avg Raw Pts  : Candidate %.2f vs Baseline %.2f\n", rawSum / n, oppRawSum / n);
        printf("  Placements   : 1st=%.1f (%.1f%%) | 2nd=%.1f | 3rd=%.1f | 4th=%.1f\n",
               pl[0], 100.0 * pl[0] / n, pl[1], pl[2], pl[3]);

        if (!filterMode) {
            if (pwMean - pw2se > 0.500) {
                printf("  VERDICT      : PROMOTE (statistically stronger than baseline at 95%% CI)\n");
            } else if (pwMean + pw2se < 0.500) {
                printf("  VERDICT      : REJECT (statistically weaker than baseline at 95%% CI)\n");
            } else {
                printf("  VERDICT      : INCONCLUSIVE (within 95%% CI of 0.500)\n");
            }
        }
    };

    printf("\n==================== FFA MATCH RESULTS (%.1fs) ====================", elapsed);
    if (cfg.symmetric) {
        summarize("1x Candidate vs 3x Baseline", true, true);
        summarize("3x Candidate vs 1x Baseline", true, false);
    }
    summarize("OVERALL", false, true);
    printf("==================================================================\n");
    return 0;
}

static int ffaMatchMain(int argc, char* argv[]) {
    FFAMatchConfig cfg;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if ((arg == "--candidate" || arg == "--nnue1") && i + 1 < argc) cfg.candidate = argv[++i];
        else if ((arg == "--baseline" || arg == "--nnue2") && i + 1 < argc) cfg.baseline = argv[++i];
        else if (arg == "--openings" && i + 1 < argc) cfg.openings = std::stoi(argv[++i]);
        else if (arg == "--games" && i + 1 < argc) cfg.openings = std::max(1, std::stoi(argv[++i]) / 4);
        else if (arg == "--iters" && i + 1 < argc) cfg.iters = std::stoi(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) cfg.threads = std::stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) cfg.seed = std::stoi(argv[++i]);
        else if (arg == "--open-plies" && i + 1 < argc) cfg.openPlies = std::stoi(argv[++i]);
        else if (arg == "--cand-c" && i + 1 < argc) cfg.candMcts.uctC = std::stod(argv[++i]);
        else if (arg == "--cand-fpu" && i + 1 < argc) cfg.candMcts.fpuReduction = std::stod(argv[++i]);
        else if (arg == "--cand-cbase" && i + 1 < argc) cfg.candMcts.cBase = std::stod(argv[++i]);
        else if (arg == "--base-c" && i + 1 < argc) cfg.baseMcts.uctC = std::stod(argv[++i]);
        else if (arg == "--base-fpu" && i + 1 < argc) cfg.baseMcts.fpuReduction = std::stod(argv[++i]);
        else if (arg == "--base-cbase" && i + 1 < argc) cfg.baseMcts.cBase = std::stod(argv[++i]);
        else if (arg == "--symmetric") cfg.symmetric = true;
        else if (arg == "--verbose") cfg.verbose = true;
    }
    if (cfg.candidate.empty() || cfg.baseline.empty()) {
        printf("Usage: chaturaji ffa --candidate <file|none> --baseline <file|none> "
               "[--openings 25] [--iters 1000] [--threads 8] [--symmetric] [--seed 2026]\n");
        return 1;
    }
    return runFFAMatch(cfg);
}
