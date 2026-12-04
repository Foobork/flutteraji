#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <algorithm>
#include <random>
#include "board.h"
#include "eval.h"
#include "nnue.h"

// ============================================================
// MCTS Node
// ============================================================
struct Node {
    // Statistics
    int    visitCount   = 0;
    double qSum[4]      = {0.0, 0.0, 0.0, 0.0};  // cumulative rank-points per color

    // Tree structure
    Move   move;            // move that led to this node from parent (RESIGN_MOVE for root)
    Node*  parent   = nullptr;
    std::vector<std::unique_ptr<Node>> children;

    // Expansion state
    bool   expanded = false;   // true once children have been generated
    double prior    = 1.0;     // Tactical prior probability P(s, a)

    Node() : move(RESIGN_MOVE) {}
    explicit Node(Move m, Node* p, double p_prior = 1.0) : move(m), parent(p), prior(p_prior) {}

    double q(int color) const {
        return visitCount > 0 ? qSum[color] / visitCount : 0.0;
    }
};

// ============================================================
// Rank-points from final score array  (6/4/2/0, ties averaged)
// ============================================================
inline std::array<int, 4> calculateRankPoints(const int finalPoints[4]) {
    constexpr int placePoints[4] = {6, 4, 2, 0};

    // Sort indices by score descending
    int idx[4] = {0, 1, 2, 3};
    std::sort(idx, idx + 4, [&](int a, int b) {
        return finalPoints[a] > finalPoints[b];
    });

    std::array<int, 4> result = {};
    int i = 0;
    while (i < 4) {
        int j = i;
        while (j < 4 && finalPoints[idx[j]] == finalPoints[idx[i]]) j++;
        // Average place-points across tied players
        int sum = 0;
        for (int p = i; p < j; p++) sum += placePoints[p];
        int avg = sum / (j - i);
        for (int p = i; p < j; p++) result[idx[p]] = avg;
        i = j;
    }
    return result;
}

// ============================================================
// Tactical Move Scorer (MVV-LVA, Checks, Promotions, Center)
// ============================================================
inline double scoreMove(const Board& board, const Move& move) {
    if (move.from < 0 || move.to < 0) {
        return 0.0001; // RESIGN_MOVE
    }

    double score = 1.0; // Base score for quiet moves
    uint8_t movingPiece = board.board[move.from];
    uint8_t targetPiece = board.board[move.to];
    uint8_t movingType = movingPiece & PIECE_MASK;
    uint8_t targetType = targetPiece & PIECE_MASK;

    // 1. Captures (MVV-LVA)
    if (targetPiece != EMPTY) {
        int victimVal = capturePoints(targetPiece);
        int attackerVal = capturePoints(movingPiece);
        score += 50.0 + (victimVal * 20.0) - (attackerVal * 1.0);
        if (targetType == KING) {
            score += 100.0; // Extra bonus for capturing a King
        }
    }

    // 2. Pawn Promotions
    if (movingType == PAWN) {
        int r = move.to >> 4;
        int c = move.to & 0x0F;
        bool isPromotion = false;
        switch (board.turn) {
            case RED:    isPromotion = (r == 0); break;
            case BLUE:   isPromotion = (c == 7); break;
            case YELLOW: isPromotion = (r == 7); break;
            case GREEN:  isPromotion = (c == 0); break;
        }
        if (isPromotion) {
            score += 40.0;
        }
    }

    // 3. Center Control for Quiet Moves
    int toRow = move.to >> 4;
    int toCol = move.to & 0x0F;
    if ((toRow == 3 || toRow == 4) && (toCol == 3 || toCol == 4)) {
        score += 2.0;
    } else if ((toRow >= 2 && toRow <= 5) && (toCol >= 2 && toCol <= 5)) {
        score += 1.0;
    }

    // 4. King in check defense
    if (board.isKingInCheck(board.turn)) {
        if (movingType == KING) {
            score += 30.0; // King evasion
        } else if (targetPiece != EMPTY) {
            score += 25.0; // Capture checking piece
        }
    }

    return std::max(0.001, score);
}

// ============================================================
// 2-Player Claim Win Check
// ============================================================
// Returns true iff exactly 2 players are active and the side to move strictly
// guarantees outright 1st place by resigning right now (giving the sole
// survivor +3 for every standing dead king plus +3 for the resigner's king).
inline bool canClaimWin(const Board& board) {
    if (board.turn == GAME_OVER || board.popCount() != 2) return false;

    int me = board.turn;
    int opp = -1;
    for (int c = 0; c < 4; c++) {
        if (c != me && board.isColorLive(c)) {
            opp = c;
            break;
        }
    }
    if (opp == -1) return false;

    int standingDeadKings = 0;
    for (int i = SQ_A8; i <= SQ_H1; i++) {
        if ((i & 0x88) != 0) { i += 7; continue; }
        if ((board.board[i] & (DEAD | PIECE_MASK)) == (DEAD | KING)) {
            standingDeadKings++;
        }
    }

    int myPts = board.points[me];
    int oppFinalPts = board.points[opp] + 3 * (standingDeadKings + 1);
    if (myPts <= oppFinalPts) return false;

    for (int c = 0; c < 4; c++) {
        if (c != me && c != opp && myPts <= board.points[c]) return false;
    }
    return true;
}

// ============================================================
// MCTS
// ============================================================
struct MCTSConfig {
    double uctC         = 5.0;  // exploration constant on 0..6 rank-point scale (tuned for PolicyNet)
    double fpuReduction = 2.2;  // First Play Urgency penalty (tuned for PolicyNet)
    double cBase        = 0.0;  // AlphaZero dynamic c_puct base (0 = static uctC)
};

class MCTS {
public:
    static constexpr double UCT_C         = 5.0;  // exploration constant on 0..6 rank-point scale
    static constexpr double FPU_REDUCTION = 2.2;  // First Play Urgency penalty
    static constexpr double C_BASE        = 0.0;  // dynamic c_puct base (0 = disabled)
    static constexpr int    MAX_DESCENT   = 200;

    explicit MCTS(unsigned seed = 42, NNUEModel* model = nullptr, MCTSConfig cfg = {})
        : rng_(seed), nnueModel_(model), cfg_(cfg) {}

    void setNNUE(NNUEModel* model) { nnueModel_ = model; }
    void setConfig(MCTSConfig cfg) { cfg_ = cfg; }
    const MCTSConfig& config() const { return cfg_; }

    // Advance root to the child matching `move`, preserving its explored subtree.
    // Returns a fresh root if `move` was not in the tree or wasn't expanded.
    static std::unique_ptr<Node> advanceRoot(std::unique_ptr<Node> root, const Move& move) {
        if (!root || !root->expanded) return std::make_unique<Node>();
        for (auto& child : root->children) {
            if (child->move == move && child->expanded) {
                child->parent = nullptr;
                child->move = RESIGN_MOVE;
                return std::move(child);
            }
        }
        return std::make_unique<Node>();
    }

    // Run `iterations` MCTS simulations from rootBoard.
    // Caller owns the root node. If dirichletEps > 0, blends Dir(0.3) noise into root priors.
    void search(Node& root, const Board& rootBoard, int iterations, double dirichletEps = 0.0) {
        Board preparedRoot;
        memcpy(&preparedRoot, &rootBoard, sizeof(Board));
        preparedRoot.undoCount = 0;  // simulations start fresh — don't inherit game history
        if (nnueModel_ && nnueModel_->loaded && !preparedRoot.nnue_acc.initialized) {
            nnueModel_->refresh_accumulator(preparedRoot, preparedRoot.nnue_acc);
        }

        bool noiseApplied = false;
        for (int i = 0; i < iterations; i++) {
            Board board;
            memcpy(&board, &preparedRoot, sizeof(Board));
            simulate(root, board);
            if (!noiseApplied && dirichletEps > 0.0 && root.expanded && root.children.size() > 1) {
                applyDirichletNoise(root, dirichletEps, 0.3);
                noiseApplied = true;
            }
        }
    }

    // Best move at root: most visited child (ties broken by highest prior)
    Move bestMove(const Node& root) const {
        const Node* best = nullptr;
        for (const auto& child : root.children) {
            if (!best || child->visitCount > best->visitCount)
                best = child.get();
        }
        return best ? best->move : RESIGN_MOVE;
    }

private:
    std::mt19937 rng_;
    NNUEModel*   nnueModel_;
    MCTSConfig   cfg_;

    void simulate(Node& root, Board& board) {
        // ---- 1. Selection: walk down expanded nodes using PUCT + FPU ----
        Node* node = &root;
        int depth = 0;
        while (node->expanded && !node->children.empty() &&
               board.turn != GAME_OVER && depth < MAX_DESCENT) {
            node = selectChild(node, board.turn);
            board.makeMove(node->move, nnueModel_);
            depth++;
        }

        // ---- 2. Expansion + 3. Evaluation (single hidden-layer pass when PolicyNet loaded) ----
        double evalPoints[4] = {0.0, 0.0, 0.0, 0.0};
        bool evaluated = false;

        if (board.turn != GAME_OVER && !node->expanded) {
            Move moves[MAX_MOVES];
            int rawCount = board.generateMoves(moves);

            // Filter out premature RESIGN_MOVE unless 2-player Claim Win holds
            // (or no non-resign moves exist).
            const bool claimWin = canClaimWin(board);
            Move filtered[MAX_MOVES];
            int count = 0;
            if (claimWin) {
                // Claiming an outright 1st-place win dominates all other moves
                filtered[count++] = RESIGN_MOVE;
            } else {
                for (int i = 0; i < rawCount; i++) {
                    if (moves[i] != RESIGN_MOVE) {
                        filtered[count++] = moves[i];
                    }
                }
                if (count == 0 && rawCount > 0) {
                    filtered[count++] = RESIGN_MOVE;
                }
            }

            if (count > 0) {
                node->children.reserve(count);
                double priors[MAX_MOVES];

                if (nnueModel_ && nnueModel_->loaded && nnueModel_->has_policy && !claimWin) {
                    float probs[NNUE_OUT_SIZE];
                    nnueModel_->evaluate_value_and_policy(board, probs, filtered, count, priors);
                    for (int c = 0; c < 4; c++) {
                        int rel = NNUE_RELATION[board.turn][c];
                        evalPoints[c] = (double)(probs[rel] * 12.0f);
                    }
                    evaluated = true;
                } else {
                    double scoreSum = 0.0;
                    for (int i = 0; i < count; i++) {
                        priors[i] = scoreMove(board, filtered[i]);
                        scoreSum += priors[i];
                    }
                    if (scoreSum <= 0.0) scoreSum = 1.0;
                    for (int i = 0; i < count; i++) priors[i] /= scoreSum;
                }

                for (int i = 0; i < count; i++) {
                    auto child = std::make_unique<Node>(filtered[i], node, priors[i]);
                    node->children.push_back(std::move(child));
                }

                // Sort children so highest prior is at index 0
                std::sort(node->children.begin(), node->children.end(),
                    [](const std::unique_ptr<Node>& a, const std::unique_ptr<Node>& b) {
                        return a->prior > b->prior;
                    });
            }
            node->expanded = true;
        }

        // ---- 3. Evaluation (if not already computed jointly with policy above) ----
        if (!evaluated) {
            if (board.turn == GAME_OVER) {
                auto rp = calculateRankPoints(board.points);
                for (int c = 0; c < 4; c++) evalPoints[c] = (double)rp[c];
            } else if (nnueModel_ && nnueModel_->loaded) {
                float probs[NNUE_OUT_SIZE];
                nnueModel_->evaluate(board, probs);
                // NNUE predicts distribution [self, left, across, right] relative to board.turn.
                // Map back to [Red, Blue, Yellow, Green] and scale to rank-points (sum=12).
                for (int c = 0; c < 4; c++) {
                    int rel = NNUE_RELATION[board.turn][c];
                    evalPoints[c] = (double)(probs[rel] * 12.0f);
                }
            } else {
                auto evalScores = evaluate(board);
                int rounded[4];
                for (int c = 0; c < 4; c++) rounded[c] = static_cast<int>(std::round(evalScores[c]));
                auto rp = calculateRankPoints(rounded);
                for (int c = 0; c < 4; c++) evalPoints[c] = (double)rp[c];
            }
        }

        // ---- 4. Backpropagation ----
        Node* n = node;
        while (n != nullptr) {
            n->visitCount++;
            for (int c = 0; c < 4; c++) n->qSum[c] += evalPoints[c];
            n = n->parent;
        }
    }

    void applyDirichletNoise(Node& root, double eps, double alpha) {
        std::gamma_distribution<double> gamma(alpha, 1.0);
        std::vector<double> noise(root.children.size());
        double sum = 0.0;
        for (size_t i = 0; i < noise.size(); i++) {
            noise[i] = gamma(rng_);
            sum += noise[i];
        }
        if (sum <= 0.0) return;
        for (size_t i = 0; i < root.children.size(); i++) {
            root.children[i]->prior = (1.0 - eps) * root.children[i]->prior + eps * (noise[i] / sum);
        }
    }

    // PUCT child selection with First Play Urgency (FPU)
    Node* selectChild(Node* node, int turn) const {
        double bestVal = -1e18;
        Node* bestChild = nullptr;

        double sumN = 0.0;
        for (const auto& child : node->children) {
            sumN += child->visitCount;
        }
        double sqrtSumN = std::sqrt(std::max(1.0, sumN));
        double parentQ = (node->visitCount > 0) ? (node->qSum[turn] / node->visitCount) : 3.0;
        double fpuQ = std::max(0.0, parentQ - cfg_.fpuReduction);
        double cPuct = cfg_.uctC;
        if (cfg_.cBase > 0.0) {
            cPuct += 6.0 * std::log((1.0 + sumN + cfg_.cBase) / cfg_.cBase);
        }

        for (const auto& child : node->children) {
            double exploit = (child->visitCount > 0)
                ? (child->qSum[turn] / child->visitCount)
                : fpuQ;
            double explore = cPuct * child->prior * (sqrtSumN / (1.0 + child->visitCount));
            double val = exploit + explore;
            if (val > bestVal) {
                bestVal = val;
                bestChild = child.get();
            }
        }
        return bestChild ? bestChild : (node->children.empty() ? nullptr : node->children[0].get());
    }
};

