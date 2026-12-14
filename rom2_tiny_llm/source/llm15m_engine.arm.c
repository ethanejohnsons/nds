// Streaming Q4_0 (group-32) 15M Llama-2 Transformer inference engine (32-bit ARM on NDS)
#include "llm15m_engine.h"
#include <string.h>
#include <math.h>
#include <stdlib.h>

static uint32_t fnv1a(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void tok_hash_insert(Llm15mEngine *e, int id) {
    const char *s = e->tok_pool + e->tok_off[id];
    uint32_t mask = LLM15M_HASH_SZ - 1;
    uint32_t slot = fnv1a(s, e->tok_len[id]) & mask;
    while (e->tok_hash[slot] != -1) {
        slot = (slot + 1) & mask;
    }
    e->tok_hash[slot] = (int16_t)id;
}

static int tok_lookup(const Llm15mEngine *e, const char *s, size_t len) {
    uint32_t mask = LLM15M_HASH_SZ - 1;
    uint32_t slot = fnv1a(s, len) & mask;
    while (e->tok_hash[slot] != -1) {
        int id = e->tok_hash[slot];
        if (e->tok_len[id] == len && memcmp(e->tok_pool + e->tok_off[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

bool llm15m_open(Llm15mEngine *e, const char *path) {
    memset(e, 0, sizeof(*e));
    e->rng_state = 0x9E3779B97F4A7C15ULL;

    e->fp = fopen(path, "rb");
    if (!e->fp) return false;

    uint32_t raw_hdr[16];
    if (fread(raw_hdr, 4, 16, e->fp) != 16) { fclose(e->fp); e->fp = NULL; return false; }
    if (raw_hdr[0] != LLM15M_MAGIC) { fclose(e->fp); e->fp = NULL; return false; }

    e->hdr.dim         = raw_hdr[1];
    e->hdr.hdim        = raw_hdr[2];
    e->hdr.n_layers    = raw_hdr[3];
    e->hdr.n_heads     = raw_hdr[4];
    e->hdr.n_kv_heads  = raw_hdr[5];
    e->hdr.vocab       = raw_hdr[6];
    e->hdr.seq_len     = raw_hdr[7];
    e->hdr.group_size  = raw_hdr[8];
    e->hdr.layer_bytes = raw_hdr[9];
    e->hdr.off_tok     = raw_hdr[10];
    e->hdr.off_rms     = raw_hdr[11];
    e->hdr.off_layers  = raw_hdr[12];
    e->hdr.off_emb     = raw_hdr[13];

    if (e->hdr.dim != LLM15M_DIM || e->hdr.hdim != LLM15M_HDIM ||
        e->hdr.n_layers != LLM15M_LAYERS || e->hdr.vocab > LLM15M_MAX_VOCAB ||
        e->hdr.layer_bytes != LLM15M_LAYER_SZ) {
        fclose(e->fp); e->fp = NULL;
        return false;
    }

    // Load compacted tokenizer into RAM
    fseek(e->fp, (long)e->hdr.off_tok, SEEK_SET);
    uint32_t pool_bytes = 0;
    if (fread(&pool_bytes, 4, 1, e->fp) != 1 || pool_bytes > LLM15M_TOK_POOL) {
        fclose(e->fp); e->fp = NULL;
        return false;
    }
    uint32_t V = e->hdr.vocab;
    fread(e->tok_scores, 4, V, e->fp);
    fread(e->tok_off, 4, V, e->fp);
    uint32_t len_padded = (V + 3u) & ~3u;
    fread(e->tok_len, 1, V, e->fp);
    if (len_padded > V) fseek(e->fp, (long)(len_padded - V), SEEK_CUR);
    fread(e->tok_pool, 1, pool_bytes, e->fp);

    // Build fast hash table for BPE encoding
    for (int i = 0; i < LLM15M_HASH_SZ; i++) e->tok_hash[i] = -1;
    for (uint32_t i = 0; i < V; i++) tok_hash_insert(e, (int)i);

    // Load RMSNorm weights
    fseek(e->fp, (long)e->hdr.off_rms, SEEK_SET);
    fread(e->rms_att, 4, LLM15M_LAYERS * LLM15M_DIM, e->fp);
    fread(e->rms_ffn, 4, LLM15M_LAYERS * LLM15M_DIM, e->fp);
    fread(e->rms_final, 4, LLM15M_DIM, e->fp);

    // Pin first LLM15M_PINNED layers directly into DS RAM once at startup!
    fseek(e->fp, (long)e->hdr.off_layers, SEEK_SET);
    for (int l = 0; l < LLM15M_PINNED; l++) {
        if (fread(e->pinned_layers[l], 1, LLM15M_LAYER_SZ, e->fp) != LLM15M_LAYER_SZ) {
            fclose(e->fp); e->fp = NULL;
            return false;
        }
    }

    // Precompute RoPE sin/cos tables (head_size = 48, half = 24)
    int head_size = LLM15M_DIM / LLM15M_HEADS;
    int half = head_size / 2;
    for (int pos = 0; pos < LLM15M_SEQ; pos++) {
        for (int j = 0; j < half; j++) {
            float freq = 1.0f / powf(10000.0f, (float)(2 * j) / (float)head_size);
            float ang = (float)pos * freq;
            e->rope_cos[pos * half + j] = cosf(ang);
            e->rope_sin[pos * half + j] = sinf(ang);
        }
    }
    return true;
}

void llm15m_close(Llm15mEngine *e) {
    if (e->fp) { fclose(e->fp); e->fp = NULL; }
}

static void rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-5f);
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

// Quantize activation x[n] into group-32 int8 blocks (n % 32 == 0)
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

// Fast 32-bit ARM Q4_0 group-32 matrix-vector multiply: y[d] = W_q4[d, n] * x[n]
// Block format (20 bytes): float scale (4B) + 16 packed bytes (32 nibbles stored +8)
static void matmul_q4(float *y, const int8_t *xq, const float *xsc,
                      const uint8_t *w_blob, int n, int d) {
    int ng = n >> 5;
    int row_bytes = ng * 20;

    for (int i = 0; i < d; i++) {
        const uint8_t *blk = w_blob + i * row_bytes;
        float acc_f = 0.0f;

        for (int g = 0; g < ng; g++) {
            float wsc;
            memcpy(&wsc, blk, 4);
            const uint8_t *p = blk + 4;
            const int8_t *xg = xq + (g << 5);
            blk += 20;

            float gsc = wsc * xsc[g];
            if (gsc == 0.0f) continue;

            int32_t bacc = 0;
            // 16 packed bytes = 32 int4 weights (unrolled 4 bytes = 8 MACs per step)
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

static void dequant_q4_row(const uint8_t *row, int n, float *out) {
    int ng = n >> 5;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row + g * 20;
        float sc;
        memcpy(&sc, blk, 4);
        const uint8_t *p = blk + 4;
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
    if (mx < 1e-12f) {
        *sc_out = 0.0f;
        memset(q, 0, (size_t)n);
        return;
    }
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

bool llm15m_forward(Llm15mEngine *e, int token, int pos, bool compute_logits, LlmProgressCb cb, void *user) {
    if (!e->fp) return false;
    e->abort_requested = false;

    const int dim = LLM15M_DIM;
    const int hdim = LLM15M_HDIM;
    const int heads = LLM15M_HEADS;
    const int head_size = dim / heads; // 48
    const int half = head_size / 2;    // 24
    const int row_bytes_dim = (dim >> 5) * 20; // 180 bytes

    if (token < 0 || token >= (int)e->hdr.vocab) token = 0;
    if (pos >= LLM15M_SEQ) pos = LLM15M_SEQ - 1;

    // 1) Read single embedding row (180 bytes) from SD
    fseek(e->fp, (long)(e->hdr.off_emb + (uint32_t)token * (uint32_t)row_bytes_dim), SEEK_SET);
    uint8_t emb_row[180];
    if (fread(emb_row, 1, 180, e->fp) != 180) return false;
    dequant_q4_row(emb_row, dim, e->x);

    const float *rcos = e->rope_cos + pos * half;
    const float *rsin = e->rope_sin + pos * half;

    // Offsets inside a 622,080-byte layer buffer:
    const size_t sz_dd = (size_t)dim * (dim >> 5) * 20;   // 51,840
    const size_t sz_hd = (size_t)hdim * (dim >> 5) * 20;  // 138,240
    const size_t sz_dh = (size_t)dim * (hdim >> 5) * 20;  // 138,240

    const uint8_t *p_wq = e->stream_buf;
    const uint8_t *p_wk = p_wq + sz_dd;
    const uint8_t *p_wv = p_wk + sz_dd;
    const uint8_t *p_wo = p_wv + sz_dd;
    const uint8_t *p_w1 = p_wo + sz_dd;
    const uint8_t *p_w2 = p_w1 + sz_hd;
    const uint8_t *p_w3 = p_w2 + sz_dh;

    // 2) Run 6 transformer layers (layers 0..1 from RAM, layers 2..5 streamed sequentially from SD!)
    fseek(e->fp, (long)(e->hdr.off_layers + (uint32_t)LLM15M_PINNED * LLM15M_LAYER_SZ), SEEK_SET);

    for (int l = 0; l < LLM15M_LAYERS; l++) {
        if (cb) cb(l, LLM15M_LAYERS + 2, user);
        if (e->abort_requested) return false;

        const uint8_t *lbuf;
        if (l < LLM15M_PINNED) {
            lbuf = e->pinned_layers[l];
        } else {
            if (fread(e->stream_buf, 1, LLM15M_LAYER_SZ, e->fp) != LLM15M_LAYER_SZ) return false;
            lbuf = e->stream_buf;
        }
        p_wq = lbuf;
        p_wk = p_wq + sz_dd;
        p_wv = p_wk + sz_dd;
        p_wo = p_wv + sz_dd;
        p_w1 = p_wo + sz_dd;
        p_w2 = p_w1 + sz_hd;
        p_w3 = p_w2 + sz_dh;

        rmsnorm(e->xb, e->x, e->rms_att + l * dim, dim);
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);

        matmul_q4(e->q,     e->xq, e->xsc, p_wq, dim, dim);
        matmul_q4(e->k_cur, e->xq, e->xsc, p_wk, dim, dim);
        matmul_q4(e->v_cur, e->xq, e->xsc, p_wv, dim, dim);

        // Apply RoPE to Q and K
        for (int i = 0; i < dim; i += 2) {
            int j = (i % head_size) >> 1;
            float cr = rcos[j], ci = rsin[j];
            float q0 = e->q[i], q1 = e->q[i + 1];
            e->q[i]     = q0 * cr - q1 * ci;
            e->q[i + 1] = q0 * ci + q1 * cr;
            float k0 = e->k_cur[i], k1 = e->k_cur[i + 1];
            e->k_cur[i]     = k0 * cr - k1 * ci;
            e->k_cur[i + 1] = k0 * ci + k1 * cr;
        }

        // Store quantized K, V into int8 KV cache
        int kv_slot = l * LLM15M_SEQ + pos;
        quantize_kv_vec(e->k_cur, dim, e->key_q + kv_slot * dim, &e->key_sc[kv_slot]);
        quantize_kv_vec(e->v_cur, dim, e->val_q + kv_slot * dim, &e->val_sc[kv_slot]);

        // Multi-head attention using int8 KV cache
        float inv_sqrt_hs = 1.0f / sqrtf((float)head_size);
        for (int h = 0; h < heads; h++) {
            const float *qh = e->q + h * head_size;
            float *att = e->att + h * LLM15M_SEQ;
            int hoff = h * head_size;

            for (int t = 0; t <= pos; t++) {
                int tslot = l * LLM15M_SEQ + t;
                const int8_t *kt = e->key_q + tslot * dim + hoff;
                float ksc = e->key_sc[tslot] * inv_sqrt_hs;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += qh[i] * (float)kt[i];
                att[t] = score * ksc;
            }
            softmax(att, pos + 1);

            float *xbh = e->xb + hoff;
            memset(xbh, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                int tslot = l * LLM15M_SEQ + t;
                float a = att[t] * e->val_sc[tslot];
                const int8_t *vt = e->val_q + tslot * dim + hoff;
                for (int i = 0; i < head_size; i++) xbh[i] += a * (float)vt[i];
            }
        }

        // Output projection + residual
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);
        matmul_q4(e->xb2, e->xq, e->xsc, p_wo, dim, dim);
        for (int i = 0; i < dim; i++) e->x[i] += e->xb2[i];

        // SwiGLU FFN + residual
        rmsnorm(e->xb, e->x, e->rms_ffn + l * dim, dim);
        quantize_x_g32(e->xb, dim, e->xq, e->xsc);
        matmul_q4(e->hb,  e->xq, e->xsc, p_w1, dim, hdim);
        matmul_q4(e->hb2, e->xq, e->xsc, p_w3, dim, hdim);
        for (int i = 0; i < hdim; i++) {
            float v = e->hb[i];
            v *= 1.0f / (1.0f + expf(-v));
            e->hb[i] = v * e->hb2[i];
        }
        quantize_x_g32(e->hb, hdim, e->xq, e->xsc);
        matmul_q4(e->xb, e->xq, e->xsc, p_w2, hdim, dim);
        for (int i = 0; i < dim; i++) e->x[i] += e->xb[i];
    }

    if (!compute_logits) {
        if (cb) cb(LLM15M_LAYERS + 2, LLM15M_LAYERS + 2, user);
        return true;
    }

    // 3) Final RMSNorm + streamed output classifier (reusing stream_buf in chunks!)
    rmsnorm(e->x, e->x, e->rms_final, dim);
    quantize_x_g32(e->x, dim, e->xq, e->xsc);

    int chunk_rows = LLM15M_LAYER_SZ / row_bytes_dim; // 3456 rows per read (~622 KB)
    int V = (int)e->hdr.vocab;
    fseek(e->fp, (long)e->hdr.off_emb, SEEK_SET);

    for (int r0 = 0; r0 < V; r0 += chunk_rows) {
        if (cb) cb(LLM15M_LAYERS + (r0 * 2) / V, LLM15M_LAYERS + 2, user);
        if (e->abort_requested) return false;

        int nr = (r0 + chunk_rows <= V) ? chunk_rows : (V - r0);
        size_t bytes = (size_t)nr * (size_t)row_bytes_dim;
        if (fread(e->stream_buf, 1, bytes, e->fp) != bytes) return false;
        matmul_q4(e->logits + r0, e->xq, e->xsc, e->stream_buf, dim, nr);
    }

    if (cb) cb(LLM15M_LAYERS + 2, LLM15M_LAYERS + 2, user);
    return true;
}

int llm15m_encode(const Llm15mEngine *e, const char *text, bool bos, int *out_tokens, int max_tokens) {
    int n = 0;
    if (bos && n < max_tokens) out_tokens[n++] = 1; // BOS

    if (text[0] != '\0') {
        int sp = tok_lookup(e, " ", 1);
        if (sp >= 0 && n < max_tokens) out_tokens[n++] = sp;
    }

    for (const char *c = text; *c != '\0' && n < max_tokens; c++) {
        int id = tok_lookup(e, c, 1);
        if (id >= 0) out_tokens[n++] = id;
    }

    char buf[128];
    while (n >= 2) {
        float best_sc = -1e10f;
        int best_id = -1, best_idx = -1;
        for (int i = 0; i < n - 1; i++) {
            size_t l1 = e->tok_len[out_tokens[i]];
            size_t l2 = e->tok_len[out_tokens[i + 1]];
            if (l1 + l2 >= sizeof(buf)) continue;
            memcpy(buf, e->tok_pool + e->tok_off[out_tokens[i]], l1);
            memcpy(buf + l1, e->tok_pool + e->tok_off[out_tokens[i + 1]], l2);
            int id = tok_lookup(e, buf, l1 + l2);
            if (id >= 0 && e->tok_scores[id] > best_sc) {
                best_sc = e->tok_scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        out_tokens[best_idx] = best_id;
        for (int i = best_idx + 1; i < n - 1; i++) out_tokens[i] = out_tokens[i + 1];
        n--;
    }
    return n;
}

const char *llm15m_decode(const Llm15mEngine *e, int prev_token, int token) {
    static char byte_buf[2];
    if (token < 0 || token >= (int)e->hdr.vocab) return "";
    const char *piece = e->tok_pool + e->tok_off[token];
    if (prev_token == 1 && piece[0] == ' ') piece++;
    if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
        piece[3] != 0 && piece[4] != 0 && piece[5] == '>' && piece[6] == '\0') {
        unsigned int val = 0;
        for (int k = 3; k <= 4; k++) {
            char c = piece[k];
            val <<= 4;
            if (c >= '0' && c <= '9') val |= (unsigned)(c - '0');
            else if (c >= 'A' && c <= 'F') val |= (unsigned)(c - 'A' + 10);
            else if (c >= 'a' && c <= 'f') val |= (unsigned)(c - 'a' + 10);
        }
        byte_buf[0] = (char)val;
        byte_buf[1] = '\0';
        return byte_buf;
    }
    return piece;
}

static float rng_u01(Llm15mEngine *e) {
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

int llm15m_sample(Llm15mEngine *e, float temperature, float topp,
                  const int *recent_toks, int n_recent, float rep_penalty) {
    int n = (int)e->hdr.vocab;
    float *logits = e->logits;

    // Light repetition penalty to prevent small-model loops
    if (rep_penalty > 1.0f && recent_toks && n_recent > 0) {
        for (int r = 0; r < n_recent; r++) {
            int t = recent_toks[r];
            if (t >= 3 && t < n) {
                if (logits[t] > 0.0f) logits[t] /= rep_penalty;
                else logits[t] *= rep_penalty;
            }
        }
    }

    if (temperature <= 0.01f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < n; i++) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    float inv_t = 1.0f / temperature;
    for (int i = 0; i < n; i++) logits[i] *= inv_t;
    softmax(logits, n);

    // Top-K prefilter (keep top 64 probabilities for fast sorting on ARM9!)
    ProbIdx top[64];
    int ntop = 0;
    float min_top = -1.0f;
    int min_idx = 0;

    for (int i = 0; i < n; i++) {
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

    float cum = 0.0f;
    int last = ntop - 1;
    for (int i = 0; i < ntop; i++) {
        cum += top[i].p;
        if (cum > topp) { last = i; break; }
    }
    float r = rng_u01(e) * cum;
    float cdf = 0.0f;
    for (int i = 0; i <= last; i++) {
        cdf += top[i].p;
        if (r < cdf) return top[i].idx;
    }
    return top[last].idx;
}
