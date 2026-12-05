// nnue.h
// ------
// Chaturaji NNUE inference — C++ equivalent of Python model.py + features.py.

#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <immintrin.h>

// Forward declaration
class Board;
struct Move;

// ---------------------------------------------------------------------------
// Architecture constants — must match Python model.py / features.py
// ---------------------------------------------------------------------------
static constexpr int NNUE_FEAT_SIZE     = 1408;  // 1280 alive + 128 dead (per king bucket)
static constexpr int NNUE_MAX_BUCKETS   = 4;     // v4 king quadrant buckets (1 for v1-v3, 4 for v4)
static constexpr int NNUE_ACC_SIZE      = 256;
static constexpr int NNUE_DENSE_SIZE    = 9;     // v1/v2 default
static constexpr int NNUE_DENSE_SIZE_V3 = 20;    // v3/v4 rich dense state features
static constexpr int NNUE_MAX_DENSE     = 20;
static constexpr int NNUE_HIDDEN_IN     = NNUE_ACC_SIZE + NNUE_DENSE_SIZE;  // 265 (v1/v2)
static constexpr int NNUE_HIDDEN_SIZE   = 32;    // default (models may specify up to NNUE_MAX_HIDDEN)
static constexpr int NNUE_MAX_HIDDEN    = 256;
static constexpr int NNUE_MAX_VAL_HID   = 256;   // v4 dedicated value 2nd hidden layer max width
static constexpr int NNUE_OUT_SIZE      = 4;

// Policy head dimensions (NNUE format v2/v3/v4)
static constexpr int NNUE_POL_FROM_SIZE = 64;   // canonical from-square (0..63)
static constexpr int NNUE_POL_PTO_SIZE  = 320;  // moving piece_idx (0..4) * 64 + canonical to-square
static constexpr int NNUE_POL_TAC_SIZE  = 16;   // cap_class (0..7) + (is_promo ? 8 : 0)
static constexpr int NNUE_POL_MOV_FEATS = 10;   // v3/v4 per-move tactical features conditioned on h

static constexpr int NNUE_ALIVE_OFFSET = 0;
static constexpr int NNUE_DEAD_OFFSET  = 1280;  // 4 * 5 * 64

// Canonical rotation map: NNUE_RELATION[active_color][piece_color] = relation index
static const int NNUE_RELATION[4][4] = {
    {0, 1, 2, 3},   // RED active
    {3, 0, 1, 2},   // BLUE active
    {2, 3, 0, 1},   // YELLOW active
    {1, 2, 3, 0},   // GREEN active
};

// ---------------------------------------------------------------------------
// NNUE Accumulator — stores the first layer output for each perspective
// ---------------------------------------------------------------------------
struct Accumulator {
    alignas(32) float v[4][NNUE_ACC_SIZE];
    int8_t king_bucket[4] = {0, 0, 0, 0};
    bool persp_valid[4]   = {false, false, false, false};
    bool initialized      = false;

    void zero() {
        memset(v, 0, sizeof(v));
        for (int p = 0; p < 4; p++) {
            king_bucket[p] = 0;
            persp_valid[p] = false;
        }
        initialized = false;
    }
};

// ---------------------------------------------------------------------------
// NNUEModel — loaded weights + inference
// ---------------------------------------------------------------------------
struct NNUEModel {
    std::vector<float> acc_weight;     // [total_feat_size * NNUE_ACC_SIZE]
    std::vector<float> acc_bias;       // [NNUE_ACC_SIZE]
    std::vector<float> hid_weight;     // [hidden_size * hidden_in]
    std::vector<float> hid_bias;       // [hidden_size]
    std::vector<float> val_hid_weight; // [val_hidden_size * hidden_size] (v4)
    std::vector<float> val_hid_bias;   // [val_hidden_size] (v4)
    std::vector<float> out_weight;     // [OUT_SIZE * (val_hidden_size ? val_hidden_size : hidden_size)]
    std::vector<float> out_bias;       // [OUT_SIZE]

    // Policy head weights (populated when version >= 2)
    std::vector<float> pol_from_weight; // [64 * hidden_size]
    std::vector<float> pol_from_bias;   // [64]
    std::vector<float> pol_pto_weight;  // [320 * hidden_size]
    std::vector<float> pol_pto_bias;    // [320]
    std::vector<float> pol_tac_weight;  // [16 * hidden_size]
    std::vector<float> pol_tac_bias;    // [16]

    // Tactical per-move feature head weights (populated when version >= 3)
    std::vector<float> pol_mov_weight;  // [10 * hidden_size]
    std::vector<float> pol_mov_bias;    // [10]

    int  king_buckets    = 1;
    int  dense_size      = NNUE_DENSE_SIZE;
    int  hidden_in       = NNUE_ACC_SIZE + NNUE_DENSE_SIZE;
    int  hidden_size     = NNUE_HIDDEN_SIZE;
    int  val_hidden_size = 0;
    bool has_policy      = false;
    bool has_mov_feats   = false;
    bool loaded          = false;

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;

        char magic[9] = {};
        if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "CHATNNUE", 8) != 0) {
            fclose(f); return false;
        }

        uint32_t version, feat_size, acc_size, d_size, h_size, out_size;
        fread(&version,     4, 1, f);
        fread(&feat_size,   4, 1, f);
        fread(&acc_size,    4, 1, f);
        fread(&d_size,      4, 1, f);
        fread(&h_size,      4, 1, f);
        fread(&out_size,    4, 1, f);

        uint32_t vh_size = 0;
        if (version >= 4) {
            if (fread(&vh_size, 4, 1, f) != 1) { fclose(f); return false; }
        }

        bool feat_ok = ((int)feat_size == NNUE_FEAT_SIZE) ||
                       (version >= 4 && (int)feat_size == NNUE_FEAT_SIZE * NNUE_MAX_BUCKETS);
        bool dense_ok = ((int)d_size == NNUE_DENSE_SIZE) ||
                        (version >= 3 && (int)d_size == NNUE_DENSE_SIZE_V3);
        if ((version < 1 || version > 4) ||
            !feat_ok || (int)acc_size != NNUE_ACC_SIZE ||
            !dense_ok || (int)out_size != NNUE_OUT_SIZE ||
            h_size == 0 || (int)h_size > NNUE_MAX_HIDDEN ||
            (int)vh_size > NNUE_MAX_VAL_HID) {
            fclose(f); return false;
        }

        king_buckets    = (int)feat_size / NNUE_FEAT_SIZE;
        dense_size      = (int)d_size;
        hidden_in       = NNUE_ACC_SIZE + dense_size;
        hidden_size     = (int)h_size;
        val_hidden_size = (int)vh_size;
        has_policy      = false;
        has_mov_feats   = false;

        auto read_floats = [&](std::vector<float>& v, size_t n) -> bool {
            v.resize(n);
            return fread(v.data(), sizeof(float), n, f) == n;
        };

        int val_in = (val_hidden_size > 0) ? val_hidden_size : hidden_size;

        bool ok =
            read_floats(acc_weight, (size_t)feat_size * NNUE_ACC_SIZE) &&
            read_floats(acc_bias,   NNUE_ACC_SIZE) &&
            read_floats(hid_weight, (size_t)hidden_size * hidden_in) &&
            read_floats(hid_bias,   hidden_size);

        if (ok && val_hidden_size > 0) {
            ok =
                read_floats(val_hid_weight, (size_t)val_hidden_size * hidden_size) &&
                read_floats(val_hid_bias,   val_hidden_size);
        } else {
            val_hid_weight.clear();
            val_hid_bias.clear();
        }

        if (ok) {
            ok =
                read_floats(out_weight, (size_t)NNUE_OUT_SIZE * val_in) &&
                read_floats(out_bias,   NNUE_OUT_SIZE);
        }

        if (ok && version >= 2) {
            ok =
                read_floats(pol_from_weight, (size_t)NNUE_POL_FROM_SIZE * hidden_size) &&
                read_floats(pol_from_bias,   NNUE_POL_FROM_SIZE) &&
                read_floats(pol_pto_weight,  (size_t)NNUE_POL_PTO_SIZE * hidden_size) &&
                read_floats(pol_pto_bias,    NNUE_POL_PTO_SIZE) &&
                read_floats(pol_tac_weight,  (size_t)NNUE_POL_TAC_SIZE * hidden_size) &&
                read_floats(pol_tac_bias,    NNUE_POL_TAC_SIZE);
            if (ok) has_policy = true;
            if (ok && version >= 3) {
                ok =
                    read_floats(pol_mov_weight, (size_t)NNUE_POL_MOV_FEATS * hidden_size) &&
                    read_floats(pol_mov_bias,   NNUE_POL_MOV_FEATS);
                if (ok) has_mov_feats = true;
            } else {
                pol_mov_weight.clear(); pol_mov_bias.clear();
            }
        } else {
            pol_from_weight.clear(); pol_from_bias.clear();
            pol_pto_weight.clear();  pol_pto_bias.clear();
            pol_tac_weight.clear();  pol_tac_bias.clear();
            pol_mov_weight.clear();  pol_mov_bias.clear();
        }

        fclose(f);
        loaded = ok;
        return ok;
    }

    // Evaluate value using the incremental accumulator in the board
    void evaluate(const Board& board, float output[NNUE_OUT_SIZE]) const;

    // Evaluate BOTH value and policy priors in a single hidden-layer pass.
    // If !has_policy or count == 0, only computes value `output`.
    void evaluate_value_and_policy(
        const Board& board,
        float output[NNUE_OUT_SIZE],
        const Move* moves,
        int count,
        double* priors) const;

    // Refresh a single perspective or the entire accumulator from scratch
    void refresh_perspective(const Board& board, Accumulator& acc, int active) const;
    void refresh_accumulator(const Board& board, Accumulator& acc) const;

    // Incremental update: update a single piece's contribution to all valid perspectives
    void update_feature(Accumulator& acc, int color, int ptype, int sq0x88, bool is_dead, bool add) const;

    // Return the rank probability for `for_player` given a board position
    float player_value(const Board& board, int for_player) const;
};

// ---------------------------------------------------------------------------
// Helper functions (moved from board.h/cpp logic for NNUE specifics)
// ---------------------------------------------------------------------------

static inline int nnue_canonical_sq(int sq0x88, int active) {
    int r = sq0x88 >> 4;
    int c = sq0x88 & 0x0F;
    int nr, nc;
    switch (active) {
        case 0: nr = r;     nc = c;     break; // RED
        case 1: nr = 7 - c; nc = r;     break; // BLUE
        case 2: nr = 7 - r; nc = 7 - c; break; // YELLOW
        case 3: nr = c;     nc = 7 - r; break; // GREEN
        default: nr = r;    nc = c;     break;
    }
    return nr * 8 + nc;
}

static inline int nnue_king_bucket(int kingSq0x88, int active, int num_buckets) {
    if (num_buckets <= 1) return 0;
    if (kingSq0x88 < 0) return 2; // home quadrant fallback
    int csq = nnue_canonical_sq(kingSq0x88, active);
    int kr = csq >> 3;
    int kc = csq & 7;
    return ((kr >> 2) << 1) | (kc >> 2); // 0..3
}

static inline int nnue_piece_idx(uint8_t ptype) {
    // PAWN=0x04 -> 0, KNIGHT=0x08 -> 1, BISHOP=0x0C -> 2, ROOK=0x10 -> 3, KING=0x14 -> 4
    return (ptype >> 2) - 1;
}

static inline float hsum_avx(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
