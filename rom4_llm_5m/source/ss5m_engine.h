#ifndef SS5M_ENGINE_H
#define SS5M_ENGINE_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#define SS5M_MAGIC     0x354D5353u // "SSM5"
#define SS5M_DIM       256
#define SS5M_HDIM      682
#define SS5M_HDIM_PAD  704
#define SS5M_LAYERS    6
#define SS5M_HEADS     4
#define SS5M_KV_HEADS  2
#define SS5M_KV_DIM    128
#define SS5M_HEAD_DIM  64
#define SS5M_VOCAB     4096
#define SS5M_SEQ       160
#define SS5M_GROUP     32
#define SS5M_HASH_SZ   8192

typedef struct {
    const uint8_t *wq, *wk, *wv, *wo;
    const uint8_t *w1, *w3, *w2; // gate, up, down
} Ss5mLayer;

typedef struct {
    // Zero-copy pointers into embedded ss5m_q4_bin (2.948 MB)
    const float *rms_att;
    const float *rms_ffn;
    const float *rms_final;
    const uint8_t *emb;
    Ss5mLayer layers[SS5M_LAYERS];

    // WordPiece tokenizer pointers + open-addressed hash table (16 KB)
    const uint16_t *tok_off;
    const uint8_t  *tok_len;
    const char     *tok_pool;
    int16_t         tok_hash[SS5M_HASH_SZ];

    // Int8 per-vector KV cache (317 KB total!)
    int8_t key_q[SS5M_LAYERS * SS5M_SEQ * SS5M_KV_DIM];
    int8_t val_q[SS5M_LAYERS * SS5M_SEQ * SS5M_KV_DIM];
    float  key_sc[SS5M_LAYERS * SS5M_SEQ];
    float  val_sc[SS5M_LAYERS * SS5M_SEQ];

    // Runtime activations & logits (~32 KB)
    float x[SS5M_DIM];
    float xb[SS5M_DIM];
    float xb2[SS5M_DIM];
    float q[SS5M_DIM];
    float k_cur[SS5M_KV_DIM];
    float v_cur[SS5M_KV_DIM];
    float hb[SS5M_HDIM_PAD];
    float hb2[SS5M_HDIM_PAD];
    float att[SS5M_HEADS * SS5M_SEQ];
    float logits[SS5M_VOCAB];

    int8_t xq[SS5M_HDIM_PAD];
    float  xsc[SS5M_HDIM_PAD / SS5M_GROUP];

    uint64_t rng_state;
} Ss5mEngine;

bool ss5m_init(Ss5mEngine *e, const uint8_t *blob, size_t size);
int  ss5m_encode(const Ss5mEngine *e, const char *text, bool bos, int *out_tokens, int max_tokens);
const char *ss5m_token_str(const Ss5mEngine *e, int token);
void ss5m_forward(Ss5mEngine *e, int token, int pos, bool compute_logits);
int  ss5m_sample(Ss5mEngine *e, float temperature, float topp,
                 const int *recent, int n_recent, float rep_penalty);

#endif // SS5M_ENGINE_H
