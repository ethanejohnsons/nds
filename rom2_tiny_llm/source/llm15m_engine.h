#ifndef LLM15M_ENGINE_H
#define LLM15M_ENGINE_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#define LLM15M_MAGIC     0x344C5344u // "DSL4"
#define LLM15M_DIM       288
#define LLM15M_HDIM      768
#define LLM15M_LAYERS    6
#define LLM15M_HEADS     6
#define LLM15M_SEQ       192
#define LLM15M_PINNED    2
#define LLM15M_GROUP     32
#define LLM15M_MAX_VOCAB 16384
#define LLM15M_LAYER_SZ  622080
#define LLM15M_TOK_POOL  140000
#define LLM15M_HASH_SZ   32768 // power of 2 > 2 * vocab

typedef void (*LlmProgressCb)(int stage, int total_stages, void *user);

typedef struct {
    uint32_t dim, hdim, n_layers, n_heads, n_kv_heads, vocab, seq_len;
    uint32_t group_size, layer_bytes;
    uint32_t off_tok, off_rms, off_layers, off_emb;
} Llm15mHeader;

typedef struct {
    FILE *fp;
    Llm15mHeader hdr;

    // RMS weights (14.6 KB)
    float rms_att[LLM15M_LAYERS * LLM15M_DIM];
    float rms_ffn[LLM15M_LAYERS * LLM15M_DIM];
    float rms_final[LLM15M_DIM];

    // Precomputed RoPE tables for head_size=48 (half=24) -> 256*24*4*2 = 49 KB
    float rope_cos[LLM15M_SEQ * 24];
    float rope_sin[LLM15M_SEQ * 24];

    // Compacted 15K tokenizer (~240 KB)
    float    tok_scores[LLM15M_MAX_VOCAB];
    uint32_t tok_off[LLM15M_MAX_VOCAB];
    uint8_t  tok_len[LLM15M_MAX_VOCAB];
    char     tok_pool[LLM15M_TOK_POOL];
    int16_t  tok_hash[LLM15M_HASH_SZ]; // open-addressed hash table -> vocab id or -1

    // Int8 per-vector quantized KV cache (896 KB total!)
    int8_t key_q[LLM15M_LAYERS * LLM15M_SEQ * LLM15M_DIM];
    int8_t val_q[LLM15M_LAYERS * LLM15M_SEQ * LLM15M_DIM];
    float  key_sc[LLM15M_LAYERS * LLM15M_SEQ];
    float  val_sc[LLM15M_LAYERS * LLM15M_SEQ];

    // Pinned first 2 transformer layers permanently in RAM (cuts SD reads by 33%!)
    uint8_t pinned_layers[LLM15M_PINNED][LLM15M_LAYER_SZ];

    // Reusable 607.5 KB streaming buffer (holds layer 2..5 OR a chunk of wcls rows)
    uint8_t stream_buf[LLM15M_LAYER_SZ];

    // Runtime activations & logits (~72 KB)
    float x[LLM15M_DIM];
    float xb[LLM15M_DIM];
    float xb2[LLM15M_DIM];
    float q[LLM15M_DIM];
    float k_cur[LLM15M_DIM];
    float v_cur[LLM15M_DIM];
    float hb[LLM15M_HDIM];
    float hb2[LLM15M_HDIM];
    float att[LLM15M_HEADS * LLM15M_SEQ];
    float logits[LLM15M_MAX_VOCAB];

    int8_t xq[LLM15M_HDIM];
    float  xsc[LLM15M_HDIM / LLM15M_GROUP];

    uint64_t rng_state;
    bool abort_requested;
} Llm15mEngine;

bool llm15m_open(Llm15mEngine *e, const char *path);
void llm15m_close(Llm15mEngine *e);
int  llm15m_encode(const Llm15mEngine *e, const char *text, bool bos, int *out_tokens, int max_tokens);
const char *llm15m_decode(const Llm15mEngine *e, int prev_token, int token);
bool llm15m_forward(Llm15mEngine *e, int token, int pos, bool compute_logits, LlmProgressCb cb, void *user);
int  llm15m_sample(Llm15mEngine *e, float temperature, float topp, const int *recent_toks, int n_recent, float rep_penalty);

#endif // LLM15M_ENGINE_H
