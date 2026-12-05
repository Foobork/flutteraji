#include "nnue.h"
#include "board.h"
#include <immintrin.h>

void NNUEModel::refresh_perspective(const Board& board, Accumulator& acc, int active) const {
    int ksq = board.getKingSquare(static_cast<uint8_t>(active));
    int kb  = nnue_king_bucket(ksq, active, king_buckets);
    acc.king_bucket[active] = static_cast<int8_t>(kb);

    float* v = acc.v[active];
    for (int j = 0; j < NNUE_ACC_SIZE / 8; j++) {
        _mm256_store_ps(v + j * 8, _mm256_loadu_ps(acc_bias.data() + j * 8));
    }

    const int bucket_offset = kb * NNUE_FEAT_SIZE;
    for (int sq = SQ_A8; sq <= SQ_H1; sq++) {
        if (sq & 0x88) { sq += 7; continue; }
        uint8_t piece = board.board[sq];
        if (piece == EMPTY) continue;

        int color = piece & COLOR_MASK;
        int ptype = piece & PIECE_MASK;
        bool is_dead = (piece & DEAD) != 0;
        int canon_sq = nnue_canonical_sq(sq, active);
        int base_fi;
        if (!is_dead) {
            int rel = NNUE_RELATION[active][color];
            int pid = nnue_piece_idx(ptype);
            base_fi = NNUE_ALIVE_OFFSET + rel * 5 * 64 + pid * 64 + canon_sq;
        } else {
            int dc = (ptype == KING) ? 1 : 0;
            base_fi = NNUE_DEAD_OFFSET + dc * 64 + canon_sq;
        }

        const float* row = acc_weight.data() + (size_t)(bucket_offset + base_fi) * NNUE_ACC_SIZE;
        for (int j = 0; j < NNUE_ACC_SIZE / 8; j++) {
            __m256 v_acc = _mm256_load_ps(v + j * 8);
            __m256 v_row = _mm256_loadu_ps(row + j * 8);
            _mm256_store_ps(v + j * 8, _mm256_add_ps(v_acc, v_row));
        }
    }
    acc.persp_valid[active] = true;
}

void NNUEModel::refresh_accumulator(const Board& board, Accumulator& acc) const {
    for (int p = 0; p < 4; p++) {
        refresh_perspective(board, acc, p);
    }
    acc.initialized = true;
}

void NNUEModel::update_feature(Accumulator& acc, int color, int ptype, int sq0x88, bool is_dead, bool add) const {
    if (!acc.initialized) return;

    // If a live king moves into/out of a different king quadrant bucket, invalidate
    // ONLY that king's perspective so it refreshes lazily before evaluation.
    if (king_buckets > 1 && ptype == KING && !is_dead) {
        int kb = nnue_king_bucket(sq0x88, color, king_buckets);
        if (kb != acc.king_bucket[color]) {
            acc.persp_valid[color] = false;
        }
    }

    for (int active = 0; active < 4; active++) {
        if (!acc.persp_valid[active]) continue;

        int canon_sq = nnue_canonical_sq(sq0x88, active);
        int base_fi;
        if (!is_dead) {
            int rel = NNUE_RELATION[active][color];
            int pid = nnue_piece_idx(ptype);
            base_fi = NNUE_ALIVE_OFFSET + rel * 5 * 64 + pid * 64 + canon_sq;
        } else {
            int dc = (ptype == KING) ? 1 : 0;
            base_fi = NNUE_DEAD_OFFSET + dc * 64 + canon_sq;
        }

        int fi = acc.king_bucket[active] * NNUE_FEAT_SIZE + base_fi;
        const float* row = acc_weight.data() + (size_t)fi * NNUE_ACC_SIZE;
        float* v = acc.v[active];

        if (add) {
            for (int j = 0; j < NNUE_ACC_SIZE / 8; j++) {
                __m256 v_acc = _mm256_load_ps(v + j * 8);
                __m256 v_row = _mm256_loadu_ps(row + j * 8);
                _mm256_store_ps(v + j * 8, _mm256_add_ps(v_acc, v_row));
            }
        } else {
            for (int j = 0; j < NNUE_ACC_SIZE / 8; j++) {
                __m256 v_acc = _mm256_load_ps(v + j * 8);
                __m256 v_row = _mm256_loadu_ps(row + j * 8);
                _mm256_store_ps(v + j * 8, _mm256_sub_ps(v_acc, v_row));
            }
        }
    }
}

static inline float dot_avx_h(const float* w, const float* h, int n) {
    __m256 v_sum = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 v_w = _mm256_loadu_ps(w + j);
        __m256 v_h = _mm256_load_ps(h + j);
        v_sum = _mm256_fmadd_ps(v_w, v_h, v_sum);
    }
    float sum = hsum_avx(v_sum);
    for (; j < n; j++) sum += w[j] * h[j];
    return sum;
}

static inline bool piece_directly_attacks_sq(
    const Board& board, int fromSq, int toSq, int targetSq, uint8_t pieceType, int activeColor)
{
    if (targetSq < 0 || toSq == targetSq) return false;
    if (pieceType == PAWN) {
        for (int j = 1; j <= 2; j++) {
            int pos = toSq + PAWN_OFFSETS[activeColor][j];
            if ((pos & 0x88) == 0 && pos == targetSq) return true;
        }
        return false;
    }
    if (pieceType == KNIGHT) {
        for (int d = 0; d < 8; d++) {
            int pos = toSq + KNIGHT_OFFSETS[d];
            if ((pos & 0x88) == 0 && pos == targetSq) return true;
        }
        return false;
    }
    if (pieceType == KING) {
        for (int d = 0; d < 8; d++) {
            int pos = toSq + KING_OFFSETS[d];
            if ((pos & 0x88) == 0 && pos == targetSq) return true;
        }
        return false;
    }
    // Sliders: ROOK or BISHOP
    int r1 = toSq >> 4, c1 = toSq & 7;
    int r2 = targetSq >> 4, c2 = targetSq & 7;
    int dr = r2 - r1, dc = c2 - c1;
    int step = 0;
    if (pieceType == ROOK) {
        if (dr == 0 && dc != 0) step = (dc > 0) ? 1 : -1;
        else if (dc == 0 && dr != 0) step = (dr > 0) ? 16 : -16;
        else return false;
    } else if (pieceType == BISHOP) {
        if (dr != 0 && (dr == dc || dr == -dc)) {
            step = ((dr > 0) ? 16 : -16) + ((dc > 0) ? 1 : -1);
        } else return false;
    } else {
        return false;
    }
    int pos = toSq + step;
    while ((pos & 0x88) == 0) {
        if (pos == targetSq) return true;
        if (pos != fromSq && board.board[pos] != EMPTY) return false;
        pos += step;
    }
    return false;
}

void NNUEModel::evaluate_value_and_policy(
    const Board& board,
    float output[NNUE_OUT_SIZE],
    const Move* moves,
    int count,
    double* priors) const
{
    const int active = board.turn;
    if (!board.nnue_acc.initialized) {
        refresh_accumulator(board, const_cast<Board&>(board).nnue_acc);
    } else if (!board.nnue_acc.persp_valid[active]) {
        refresh_perspective(board, const_cast<Board&>(board).nnue_acc, active);
    }
    const float* acc = board.nnue_acc.v[active];

    // 1. ClippedReLU on the accumulator (local copy to avoid mutating the board's acc)
    alignas(32) float x[288];
    __m256 v_zero = _mm256_setzero_ps();
    __m256 v_one  = _mm256_set1_ps(1.0f);
    for (int j = 0; j < NNUE_ACC_SIZE / 8; j++) {
        __m256 v_acc = _mm256_load_ps(acc + j * 8);
        v_acc = _mm256_max_ps(v_zero, _mm256_min_ps(v_one, v_acc));
        _mm256_store_ps(x + j * 8, v_acc);
    }

    // 2. Dense vector: v1/v2 (9 floats) or v3 (20 floats)
    bool alive[4] = {false, false, false, false};
    int  liveMat[4] = {0, 0, 0, 0};
    int  deadKings = 0;
    int  kingSq[4] = {-1, -1, -1, -1};
    uint32_t liveMask = 0;
    for (int sq = SQ_A8; sq <= SQ_H1; sq++) {
        if (sq & 0x88) { sq += 7; continue; }
        uint8_t p = board.board[sq];
        if (p == EMPTY) continue;
        int col = p & COLOR_MASK;
        int pt  = p & PIECE_MASK;
        if (!(p & DEAD)) {
            liveMat[col] += capturePoints(p);
            if (pt == KING) {
                alive[col] = true;
                kingSq[col] = sq;
                liveMask |= (1u << col);
            }
        } else if (pt == KING) {
            deadKings++;
        }
    }

    memset(x + NNUE_ACC_SIZE, 0, (288 - NNUE_ACC_SIZE) * sizeof(float));

    if (dense_size == NNUE_DENSE_SIZE_V3) {
        int totalLiveMat = liveMat[0] + liveMat[1] + liveMat[2] + liveMat[3];
        for (int c = 0; c < 4; c++) {
            int ci = NNUE_RELATION[active][c];
            x[NNUE_ACC_SIZE + ci]      = board.points[c] / 25.0f;
            x[NNUE_ACC_SIZE + 4 + ci]  = alive[c] ? 1.0f : 0.0f;
            x[NNUE_ACC_SIZE + 9 + ci]  = liveMat[c] / 20.0f;
            int maxOther = -1000000;
            for (int o = 0; o < 4; o++) {
                if (o != c && board.points[o] > maxOther) maxOther = board.points[o];
            }
            float lead = (board.points[c] - maxOther) / 20.0f;
            if (lead < -1.0f) lead = -1.0f;
            if (lead >  1.0f) lead =  1.0f;
            x[NNUE_ACC_SIZE + 13 + ci] = lead;
        }
        x[NNUE_ACC_SIZE + 8]  = (float)board.ply / 512.0f;
        x[NNUE_ACC_SIZE + 17] = totalLiveMat / 80.0f;
        x[NNUE_ACC_SIZE + 18] = deadKings / 3.0f;
        bool myInCheck = (kingSq[active] >= 0) &&
            board.isSquareAttacked(kingSq[active], liveMask & ~(1u << active));
        x[NNUE_ACC_SIZE + 19] = myInCheck ? 1.0f : 0.0f;
    } else {
        for (int c = 0; c < 4; c++) {
            int ci = NNUE_RELATION[active][c];
            x[NNUE_ACC_SIZE + ci]     = board.points[c] / 54.0f;
            x[NNUE_ACC_SIZE + 4 + ci] = alive[c] ? 1.0f : 0.0f;
        }
        x[NNUE_ACC_SIZE + 8] = (float)board.ply / 512.0f;
    }

    // 3. Hidden layer + ClippedReLU (supports dynamic hidden_in = 265 or 276)
    alignas(32) float h[NNUE_MAX_HIDDEN];
    const int vecChunks = hidden_in / 8;
    const int tailStart = vecChunks * 8;
    for (int i = 0; i < hidden_size; i++) {
        __m256 v_sum = _mm256_setzero_ps();
        const float* row = hid_weight.data() + (size_t)i * hidden_in;
        for (int j = 0; j < vecChunks; j++) {
            __m256 v_w = _mm256_loadu_ps(row + j * 8);
            __m256 v_x = _mm256_load_ps(x + j * 8);
            v_sum = _mm256_fmadd_ps(v_w, v_x, v_sum);
        }
        float v = hsum_avx(v_sum) + hid_bias[i];
        for (int j = tailStart; j < hidden_in; j++) {
            v += row[j] * x[j];
        }
        h[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }

    // 4. Value head (+ optional v4 dedicated 2nd hidden layer) + Softmax
    float logits[NNUE_OUT_SIZE];
    if (val_hidden_size > 0) {
        alignas(32) float vh[NNUE_MAX_VAL_HID];
        for (int i = 0; i < val_hidden_size; i++) {
            const float* row = val_hid_weight.data() + (size_t)i * hidden_size;
            float v = val_hid_bias[i] + dot_avx_h(row, h, hidden_size);
            vh[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        for (int i = 0; i < NNUE_OUT_SIZE; i++) {
            const float* row = out_weight.data() + (size_t)i * val_hidden_size;
            logits[i] = out_bias[i] + dot_avx_h(row, vh, val_hidden_size);
        }
    } else {
        for (int i = 0; i < NNUE_OUT_SIZE; i++) {
            const float* row = out_weight.data() + (size_t)i * hidden_size;
            logits[i] = out_bias[i] + dot_avx_h(row, h, hidden_size);
        }
    }

    float max_l = logits[0];
    for (int i = 1; i < NNUE_OUT_SIZE; i++) if (logits[i] > max_l) max_l = logits[i];
    float sum = 0.0f;
    for (int i = 0; i < NNUE_OUT_SIZE; i++) {
        output[i] = expf(logits[i] - max_l);
        sum += output[i];
    }
    for (int i = 0; i < NNUE_OUT_SIZE; i++) output[i] /= sum;

    // 5. Optional Policy head (evaluated only for the provided legal moves)
    if (!has_policy || !moves || !priors || count <= 0) return;

    float from_cache[NNUE_POL_FROM_SIZE];
    bool  from_valid[NNUE_POL_FROM_SIZE] = {};
    float tac_cache[NNUE_POL_TAC_SIZE];
    bool  tac_valid[NNUE_POL_TAC_SIZE] = {};

    // Precompute position-conditioned tactical move coefficients ONCE per node (v3)
    float mov_coeff[NNUE_POL_MOV_FEATS] = {};
    uint32_t enemyMask = liveMask & ~(1u << active);
    uint32_t myMask    = (1u << active);
    bool myInCheck = false;
    bool srcAtkCache[64] = {};
    bool srcAtkValid[64] = {};
    if (has_mov_feats) {
        for (int k = 0; k < NNUE_POL_MOV_FEATS; k++) {
            mov_coeff[k] = pol_mov_bias[k] +
                dot_avx_h(pol_mov_weight.data() + (size_t)k * hidden_size, h, hidden_size);
        }
        myInCheck = (kingSq[active] >= 0) && board.isSquareAttacked(kingSq[active], enemyMask);
    }

    double max_pl = -1e30;
    for (int i = 0; i < count; i++) {
        const Move& m = moves[i];
        if (m.from < 0 || m.to < 0) {
            priors[i] = -20.0;
            if (priors[i] > max_pl) max_pl = priors[i];
            continue;
        }

        int canon_from = nnue_canonical_sq(m.from, active);
        int canon_to   = nnue_canonical_sq(m.to,   active);
        uint8_t moving = board.board[m.from];
        uint8_t target = board.board[m.to];
        uint8_t movingType = moving & PIECE_MASK;
        int piece_idx  = nnue_piece_idx(movingType);
        int pto_idx    = piece_idx * 64 + canon_to;

        int cap_class = 0;
        if (target != EMPTY) {
            if ((target & DEAD) == 0) {
                cap_class = 1 + nnue_piece_idx(target & PIECE_MASK); // 1..5
            } else {
                cap_class = ((target & PIECE_MASK) == KING) ? 7 : 6;
            }
        }
        bool is_promo = (piece_idx == 0 && canon_to < 8);
        int tac_idx = cap_class + (is_promo ? 8 : 0);

        if (!from_valid[canon_from]) {
            from_cache[canon_from] = pol_from_bias[canon_from] +
                dot_avx_h(pol_from_weight.data() + (size_t)canon_from * hidden_size, h, hidden_size);
            from_valid[canon_from] = true;
        }
        if (!tac_valid[tac_idx]) {
            tac_cache[tac_idx] = pol_tac_bias[tac_idx] +
                dot_avx_h(pol_tac_weight.data() + (size_t)tac_idx * hidden_size, h, hidden_size);
            tac_valid[tac_idx] = true;
        }
        float pto_val = pol_pto_bias[pto_idx] +
            dot_avx_h(pol_pto_weight.data() + (size_t)pto_idx * hidden_size, h, hidden_size);

        float mov_val = 0.0f;
        if (has_mov_feats) {
            int from64 = ((m.from >> 4) << 3) | (m.from & 7);
            if (!srcAtkValid[from64]) {
                srcAtkCache[from64] = board.isSquareAttacked(m.from, enemyMask);
                srcAtkValid[from64] = true;
            }
            bool srcAtk = srcAtkCache[from64];
            bool dstAtk = board.isSquareAttackedExcept(m.to, enemyMask, m.from);
            bool dstDef = board.isSquareAttackedExcept(m.to, myMask, m.from);
            int  atkPts = capturePoints(moving);
            int  vicPts = (target != EMPTY) ? capturePoints(target) : 0;
            bool winTrade  = (target != EMPTY) && (!dstAtk || vicPts >= atkPts);
            bool loseHang  = dstAtk && (vicPts < atkPts);

            uint8_t postType = is_promo ? ROOK : movingType;
            int directChecks = 0;
            for (int c = 0; c < 4; c++) {
                if (c == active || !alive[c]) continue;
                if (piece_directly_attacks_sq(board, m.from, m.to, kingSq[c], postType, active)) {
                    directChecks++;
                }
            }
            if (directChecks > 3) directChecks = 3;
            bool multiCheck = (directChecks >= 2);

            int evasionCode = 0;
            if (myInCheck) {
                if (movingType == KING && !dstAtk) evasionCode = 2;
                else if (target != EMPTY) evasionCode = 1;
            }

            mov_val =
                mov_coeff[0] * (srcAtk ? 1.0f : 0.0f) +
                mov_coeff[1] * (dstAtk ? 1.0f : 0.0f) +
                mov_coeff[2] * (dstDef ? 1.0f : 0.0f) +
                mov_coeff[3] * (atkPts / 5.0f) +
                mov_coeff[4] * (vicPts / 5.0f) +
                mov_coeff[5] * (winTrade ? 1.0f : 0.0f) +
                mov_coeff[6] * (loseHang ? 1.0f : 0.0f) +
                mov_coeff[7] * (directChecks / 3.0f) +
                mov_coeff[8] * (multiCheck ? 1.0f : 0.0f) +
                mov_coeff[9] * (evasionCode / 2.0f);
        }

        double logit = (double)(from_cache[canon_from] + pto_val + tac_cache[tac_idx] + mov_val);
        priors[i] = logit;
        if (logit > max_pl) max_pl = logit;
    }

    double psum = 0.0;
    for (int i = 0; i < count; i++) {
        priors[i] = exp(priors[i] - max_pl);
        psum += priors[i];
    }
    if (psum <= 0.0) psum = 1.0;
    for (int i = 0; i < count; i++) priors[i] /= psum;
}

void NNUEModel::evaluate(const Board& board, float output[NNUE_OUT_SIZE]) const {
    evaluate_value_and_policy(board, output, nullptr, 0, nullptr);
}

float NNUEModel::player_value(const Board& board, int for_player) const {
    float probs[NNUE_OUT_SIZE];
    evaluate(board, probs);
    // probs[0] is for board.turn; probs[rel] is for for_player
    return probs[NNUE_RELATION[board.turn][for_player]];
}
