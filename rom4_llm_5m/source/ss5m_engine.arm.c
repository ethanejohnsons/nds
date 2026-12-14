// 100% In-RAM Q4_BF16 SimpleStories-5M Llama inference engine (32-bit ARM on NDS, ZERO SD streaming!)
#include "ss5m_engine.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint32_t fnv1a(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static int tok_lookup(const Ss5mEngine *e, const char *s, size_t len) {
    uint32_t mask = SS5M_HASH_SZ - 1;
    uint32_t slot = fnv1a(s, len) & mask;
    while (e->tok_hash[slot] != -1) {
        int id = e->tok_hash[slot];
        if (e->tok_len[id] == len && memcmp(e->tok_pool + e->tok_off[id], s, len) == 0)
            return id;
        slot = (slot + 1) & mask;
    }
    return -1;
}

static size_t q4_mat_bytes(int rows, int cols) {
    size_t b = (size_t)rows * (size_t)(cols >> 5) * 18u;
    return (b + 3u) & ~3u;
}

bool ss5m_init(Ss5mEngine *e, const uint8_t *blob, size_t size) {
    memset(e, 0, sizeof(*e));
    e->rng_state = 0x9E3779B97F4A7C15ULL;
    if (size < 48) return false;
    if (rd_u32(blob) != SS5M_MAGIC) return false;

    uint32_t dim       = rd_u32(blob +  4);
    uint32_t hdim      = rd_u32(blob +  8);
    uint32_t hdim_pad  = rd_u32(blob + 12);
    uint32_t n_layers  = rd_u32(blob + 16);
    uint32_t n_heads   = rd_u32(blob + 20);
    uint32_t n_kv      = rd_u32(blob + 24);
    uint32_t vocab     = rd_u32(blob + 28);
    uint32_t off_tok   = rd_u32(blob + 32);
    uint32_t off_rms   = rd_u32(blob + 36);
    uint32_t off_emb   = rd_u32(blob + 40);
    uint32_t off_lay   = rd_u32(blob + 44);

    if (dim != SS5M_DIM || hdim != SS5M_HDIM || hdim_pad != SS5M_HDIM_PAD ||
        n_layers != SS5M_LAYERS || n_heads != SS5M_HEADS ||
        n_kv != SS5M_KV_HEADS || vocab != SS5M_VOCAB) {
        return false;
    }

    // Parse tokenizer pointers (zero-copy!)
    const uint8_t *tp = blob + off_tok;
    e->tok_off  = (const uint16_t *)(tp + 4);
    e->tok_len  = (const uint8_t  *)(tp + 4 + SS5M_VOCAB * 2);
    e->tok_pool = (const char     *)(tp + 4 + SS5M_VOCAB * 2 + SS5M_VOCAB);

    for (int i = 0; i < SS5M_HASH_SZ; i++) e->tok_hash[i] = -1;
    uint32_t mask = SS5M_HASH_SZ - 1;
    for (int id = 0; id < SS5M_VOCAB; id++) {
        uint32_t slot = fnv1a(e->tok_pool + e->tok_off[id], e->tok_len[id]) & mask;
        while (e->tok_hash[slot] != -1) slot = (slot + 1) & mask;
        e->tok_hash[slot] = (int16_t)id;
    }

    // RMS pointers
    const uint8_t *rp = blob + off_rms;
    e->rms_att   = (const float *)rp; rp += SS5M_LAYERS * SS5M_DIM * 4;
    e->rms_ffn   = (const float *)rp; rp += SS5M_LAYERS * SS5M_DIM * 4;
    e->rms_final = (const float *)rp;

    // Embedding + 6 layer weight pointers (zero-copy!)
    e->emb = blob + off_emb;
    const uint8_t *lp = blob + off_lay;
    for (int l = 0; l < SS5M_LAYERS; l++) {
        e->layers[l].wq = lp; lp += q4_mat_bytes(SS5M_DIM, SS5M_DIM);
        e->layers[l].wk = lp; lp += q4_mat_bytes(SS5M_KV_DIM, SS5M_DIM);
        e->layers[l].wv = lp; lp += q4_mat_bytes(SS5M_KV_DIM, SS5M_DIM);
        e->layers[l].wo = lp; lp += q4_mat_bytes(SS5M_DIM, SS5M_DIM);
        e->layers[l].w1 = lp; lp += q4_mat_bytes(SS5M_HDIM, SS5M_DIM);
        e->layers[l].w3 = lp; lp += q4_mat_bytes(SS5M_HDIM, SS5M_DIM);
        e->layers[l].w2 = lp; lp += q4_mat_bytes(SS5M_DIM, SS5M_HDIM_PAD);
    }
    return (size_t)(lp - blob) <= size;
}

static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    for (int i = 0; i < n; i++) o[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static void quantize_x_g32(const float *x, int n, int8_t *xq, float *xsc) {
    int ng = n >> 5;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (g << 5);
        int8_t *qg = xq + (g << 5);
        float mx = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = xg[j] < 0.0f ? -xg[j] : xg[j];
            if (a > mx) mx = a;
        }
        if (mx < 1e-12f) {
            xsc[g] = 0.0f;
            memset(qg, 0, 32);
        } else {
            xsc[g] = mx / 127.0f;
            float inv = 127.0f / mx;
            for (int j = 0; j < 32; j++) {
                float v = xg[j] * inv;
                int iv = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
                if (iv > 127) iv = 127;
                if (iv < -127) iv = -127;
                qg[j] = (int8_t)iv;
            }
        }
    }
}

// Fast 32-bit ARM Q4_BF16 group-32 matrix-vector multiply (18 bytes per 32 weights!)
static void matmul_q4_bf16(float *y, const int8_t *xq, const float *xsc,
                           const uint8_t *w_blob, int n, int d) {
    int ng = n >> 5;
    int row_bytes = ng * 18;

    for (int i = 0; i < d; i++) {
        const uint8_t *blk = w_blob + i * row_bytes;
        float acc_f = 0.0f;

        for (int g = 0; g < ng; g++) {
            uint16_t sc16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            const uint8_t *p = blk + 2;
            const int8_t *xg = xq + (g << 5);
            blk += 18;

            float gsc = bf16_to_f32(sc16) * xsc[g];
            if (gsc == 0.0f) continue;

            int32_t bacc = 0;
            for (int k = 0; k < 16; k += 4) {
                uint8_t b0 = p[k + 0];
                uint8_t b1 = p[k + 1];
                uint8_t b2 = p[k + 2];
                uint8_t b3 = p[k + 3];
                const int8_t *xk = xg + (k << 1);
                bacc += ((int32_t)(b0 & 15) - 8) * (int32_t)xk[0];
                bacc += ((int32_t)(b0 >> 4) - 8) * (int32_t)xk[1];
                bacc += ((int32_t)(b1 & 15) - 8) * (int32_t)xk[2];
                bacc += ((int32_t)(b1 >> 4) - 8) * (int32_t)xk[3];
                bacc += ((int32_t)(b2 & 15) - 8) * (int32_t)xk[4];
                bacc += ((int32_t)(b2 >> 4) - 8) * (int32_t)xk[5];
                bacc += ((int32_t)(b3 & 15) - 8) * (int32_t)xk[6];
                bacc += ((int32_t)(b3 >> 4) - 8) * (int32_t)xk[7];
            }
            acc_f += (float)bacc * gsc;
        }
        y[i] = acc_f;
    }
}

static void dequant_q4_bf16_row(const uint8_t *row, int n, float *out) {
    int ng = n >> 5;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + g * 18;
        uint16_t sc16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float sc = bf16_to_f32(sc16);
        const uint8_t *p = blk + 2;
        float *og = out + (g << 5);
        for (int k = 0; k < 16; k++) {
            uint8_t b = p[k];
            og[k * 2 + 0] = (float)((int)(b & 15) - 8) * sc;
            og[k * 2 + 1] = (float)((int)(b >> 4) - 8) * sc;
        }
    }
}

static void quantize_kv_vec(const float *v, int n, int8_t *q, float *sc_out) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = v[i] < 0.0f ? -v[i] : v[i];
        if (a > mx) mx = a;
    }
    if (mx < 1e-12f) { *sc_out = 0.0f; memset(q, 0, (size_t)n); return; }
    *sc_out = mx / 127.0f;
    float inv = 127.0f / mx;
    for (int i = 0; i < n; i++) {
        float f = v[i] * inv;
        int iv = (int)(f >= 0.0f ? f + 0.5f : f - 0.5f);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        q[i] = (int8_t)iv;
    }
}

void ss5m_forward(Ss5mEngine *e, int token, int pos, bool compute_logits) {
    if (token < 0 || token >= SS5M_VOCAB) token = 0;
    if (pos >= SS5M_SEQ) pos = SS5M_SEQ - 1;

    const int dim = SS5M_DIM;
    const int kv_dim = SS5M_KV_DIM;
    const int head_dim = SS5M_HEAD_DIM;
    const int half = head_dim / 2; // 32
    const int kv_mul = SS5M_HEADS / SS5M_KV_HEADS; // 2

    // Dequantize token embedding row directly from RAM
    const int emb_row_bytes = (dim >> 5) * 18; // 144 bytes
    dequant_q4_bf16_row(e->emb + token * emb_row_bytes, dim, e->x);

    // Compute RoPE cos/sin for this single position (32 angles -> tiny & zero RAM table!)
    float rcos[32], rsin[32];
    for (int j = 0; j < half; j++) {
        float freq = 1.0f / powf(10000.0f, (float)(2 * j) / (float)head_dim);
        float ang = (float)pos * freq;
        rcos[j] = cosf(ang);
        rsin[j] = sinf(ang);
    }

    const float inv_sqrt_hd = 1.0f / 8.0f; // 1 / sqrt(64)

    for (int l = 0; l < SS5M_LAYERS; l++) {
        const Ss5mLayer *L = &e->layers[l];

        rmsnorm(e->xb, e->x, e->rms_att + l * dim, dim);
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);

        matmul_q4_bf16(e->q,     e->xq, e->xsc, L->wq, dim, dim);
        matmul_q4_bf16(e->k_cur, e->xq, e->xsc, L->wk, dim, kv_dim);
        matmul_q4_bf16(e->v_cur, e->xq, e->xsc, L->wv, dim, kv_dim);

        // Hugging Face Llama split-half RoPE: pairs (j, j + half) inside each 64-dim head!
        for (int h = 0; h < SS5M_HEADS; h++) {
            float *qh = e->q + h * head_dim;
            for (int j = 0; j < half; j++) {
                float q0 = qh[j], q1 = qh[j + half];
                qh[j]        = q0 * rcos[j] - q1 * rsin[j];
                qh[j + half] = q1 * rcos[j] + q0 * rsin[j];
            }
        }
        for (int h = 0; h < SS5M_KV_HEADS; h++) {
            float *kh = e->k_cur + h * head_dim;
            for (int j = 0; j < half; j++) {
                float k0 = kh[j], k1 = kh[j + half];
                kh[j]        = k0 * rcos[j] - k1 * rsin[j];
                kh[j + half] = k1 * rcos[j] + k0 * rsin[j];
            }
        }

        // Quantize & store K, V into int8 GQA KV cache
        int kv_slot = l * SS5M_SEQ + pos;
        quantize_kv_vec(e->k_cur, kv_dim, e->key_q + kv_slot * kv_dim, &e->key_sc[kv_slot]);
        quantize_kv_vec(e->v_cur, kv_dim, e->val_q + kv_slot * kv_dim, &e->val_sc[kv_slot]);

        // Grouped-Query Attention (4 Q heads, 2 KV heads)
        for (int h = 0; h < SS5M_HEADS; h++) {
            const float *qh = e->q + h * head_dim;
            float *att = e->att + h * SS5M_SEQ;
            int kvh_off = (h / kv_mul) * head_dim;

            for (int t = 0; t <= pos; t++) {
                int tslot = l * SS5M_SEQ + t;
                const int8_t *kt = e->key_q + tslot * kv_dim + kvh_off;
                float ksc = e->key_sc[tslot] * inv_sqrt_hd;
                float score = 0.0f;
                for (int i = 0; i < head_dim; i++) score += qh[i] * (float)kt[i];
                att[t] = score * ksc;
            }
            softmax(att, pos + 1);

            float *xbh = e->xb + h * head_dim;
            memset(xbh, 0, (size_t)head_dim * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                int tslot = l * SS5M_SEQ + t;
                float a = att[t] * e->val_sc[tslot];
                const int8_t *vt = e->val_q + tslot * kv_dim + kvh_off;
                for (int i = 0; i < head_dim; i++) xbh[i] += a * (float)vt[i];
            }
        }

        // Attention output proj + residual
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);
        matmul_q4_bf16(e->xb2, e->xq, e->xsc, L->wo, dim, dim);
        for (int i = 0; i < dim; i++) e->x[i] += e->xb2[i];

        // SwiGLU FFN + residual
        rmsnorm(e->xb, e->x, e->rms_ffn + l * dim, dim);
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);
        matmul_q4_bf16(e->hb,  e->xq, e->xsc, L->w1, dim, SS5M_HDIM);
        matmul_q4_bf16(e->hb2, e->xq, e->xsc, L->w3, dim, SS5M_HDIM);
        for (int i = 0; i < SS5M_HDIM; i++) {
            float v = e->hb[i];
            v *= 1.0f / (1.0f + expf(-v));
            e->hb[i] = v * e->hb2[i];
        }
        // Zero-pad tail [682..703] to match padded down_proj columns
        for (int i = SS5M_HDIM; i < SS5M_HDIM_PAD; i++) e->hb[i] = 0.0f;

        quantize_x_g32(e->hb, SS5M_HDIM_PAD, e->xq, e->xsc);
        matmul_q4_bf16(e->xb, e->xq, e->xsc, L->w2, SS5M_HDIM_PAD, dim);
        for (int i = 0; i < dim; i++) e->x[i] += e->xb[i];
    }

    if (!compute_logits) return;

    rmsnorm(e->x, e->x, e->rms_final, dim);
    quantize_x_g32(e->x, dim, e->xq, e->xsc);
    matmul_q4_bf16(e->logits, e->xq, e->xsc, e->emb, dim, SS5M_VOCAB);
}

// WordPiece encoder matching SimpleStories-5M (Lowercase + Whitespace + Isolated Punct + Individual Digits)
static bool is_punct_ch(char c) {
    unsigned char u = (unsigned char)c;
    return (u >= 33 && u <= 47) || (u >= 58 && u <= 64) ||
           (u >= 91 && u <= 96) || (u >= 123 && u <= 126);
}
static bool is_digit_ch(char c) { return c >= '0' && c <= '9'; }
static bool is_space_ch(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

int ss5m_encode(const Ss5mEngine *e, const char *text, bool bos, int *out_tokens, int max_tokens) {
    int n = 0;
    if (bos && n < max_tokens) out_tokens[n++] = 1; // [EOS] used as BOS

    // Lowercase copy
    char low[256];
    int L = 0;
    while (text[L] && L < 255) {
        char c = text[L];
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        low[L++] = c;
    }
    low[L] = '\0';

    int i = 0;
    char sub[64];
    while (i < L && n < max_tokens) {
        while (i < L && is_space_ch(low[i])) i++;
        if (i >= L) break;

        // Pre-tokenize one piece: isolated punct, single digit, or contiguous letters
        int wstart = i;
        if (is_punct_ch(low[i]) || is_digit_ch(low[i])) {
            i++;
        } else {
            while (i < L && !is_space_ch(low[i]) && !is_punct_ch(low[i]) && !is_digit_ch(low[i])) i++;
        }
        int wlen = i - wstart;

        // Greedy longest-match WordPiece
        int pos = 0;
        bool bad = false;
        int tmp_toks[32];
        int tmp_n = 0;
        while (pos < wlen && tmp_n < 32) {
            int end = wlen;
            int found = -1;
            while (end > pos) {
                int slen = end - pos;
                if (pos == 0) {
                    if (slen < 60) {
                        memcpy(sub, low + wstart + pos, (size_t)slen);
                        found = tok_lookup(e, sub, (size_t)slen);
                    }
                } else {
                    if (slen + 2 < 60) {
                        sub[0] = '#'; sub[1] = '#';
                        memcpy(sub + 2, low + wstart + pos, (size_t)slen);
                        found = tok_lookup(e, sub, (size_t)(slen + 2));
                    }
                }
                if (found >= 0) break;
                end--;
            }
            if (found < 0) { bad = true; break; }
            tmp_toks[tmp_n++] = found;
            pos = end;
        }
        if (bad) {
            if (n < max_tokens) out_tokens[n++] = 0; // [UNK]
        } else {
            for (int k = 0; k < tmp_n && n < max_tokens; k++) out_tokens[n++] = tmp_toks[k];
        }
    }
    return n;
}

const char *ss5m_token_str(const Ss5mEngine *e, int token) {
    if (token < 0 || token >= SS5M_VOCAB) return "";
    return e->tok_pool + e->tok_off[token];
}

static float rng_u01(Ss5mEngine *e) {
    uint64_t x = e->rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    e->rng_state = x;
    return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}

typedef struct { float p; int idx; } ProbIdx;
static int cmp_pi_desc(const void *a, const void *b) {
    float pa = ((const ProbIdx *)a)->p, pb = ((const ProbIdx *)b)->p;
    return (pb > pa) - (pb < pa);
}

int ss5m_sample(Ss5mEngine *e, float temperature, float topp,
                const int *recent, int n_recent, float rep_penalty) {
    float *logits = e->logits;
    logits[0] = -1e9f; // never emit [UNK]

    if (rep_penalty > 1.0f && recent && n_recent > 0) {
        for (int r = 0; r < n_recent; r++) {
            int t = recent[r];
            if (t >= 2 && t < SS5M_VOCAB) {
                if (logits[t] > 0.0f) logits[t] /= rep_penalty;
                else logits[t] *= rep_penalty;
            }
        }
    }

    if (temperature <= 0.01f) {
        int best = 1; float bv = logits[1];
        for (int i = 2; i < SS5M_VOCAB; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }

    float inv_t = 1.0f / temperature;
    for (int i = 0; i < SS5M_VOCAB; i++) logits[i] *= inv_t;
    softmax(logits, SS5M_VOCAB);

    ProbIdx top[64];
    int ntop = 0;
    float min_top = -1.0f; int min_idx = 0;
    for (int i = 0; i < SS5M_VOCAB; i++) {
        float p = logits[i];
        if (ntop < 64) {
            top[ntop].p = p; top[ntop].idx = i; ntop++;
            if (ntop == 64) {
                min_top = top[0].p; min_idx = 0;
                for (int k = 1; k < 64; k++) if (top[k].p < min_top) { min_top = top[k].p; min_idx = k; }
            }
        } else if (p > min_top) {
            top[min_idx].p = p; top[min_idx].idx = i;
            min_top = top[0].p; min_idx = 0;
            for (int k = 1; k < 64; k++) if (top[k].p < min_top) { min_top = top[k].p; min_idx = k; }
        }
    }
    qsort(top, (size_t)ntop, sizeof(ProbIdx), cmp_pi_desc);

    float cum = 0.0f; int last = ntop - 1;
    for (int i = 0; i < ntop; i++) { cum += top[i].p; if (cum > topp) { last = i; break; } }
    float r = rng_u01(e) * cum, cdf = 0.0f;
    for (int i = 0; i <= last; i++) { cdf += top[i].p; if (r < cdf) return top[i].idx; }
    return top[last].idx;
}
