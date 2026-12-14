// Fast OpenMP C 5-Conv VGG-style CNN trainer for 16-class Quick, Draw! -> int8 NDS binary
// Includes affine (rotate/scale/shift), horizontal flip, and stroke-intensity augmentation!
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#define NUM_CLASSES 16
#define N_PER_CLASS 6500
#define N_TRAIN_PC  6000
#define N_VAL_PC    500
#define N_TRAIN     (NUM_CLASSES * N_TRAIN_PC)
#define N_VAL       (NUM_CLASSES * N_VAL_PC)

#define C1A_OUT 16
#define C1B_OUT 24
#define C2A_OUT 32
#define C2B_OUT 48
#define C3_OUT  64
#define FC1_IN  (3 * 3 * C3_OUT) // 576
#define FC1_OUT 96
#define FC2_OUT NUM_CLASSES

#define DOODLE_MAGIC_V2 0x32564E43u // "CNV2"

typedef struct {
    float c1aw[C1A_OUT * 1 * 9];       float c1ab[C1A_OUT];
    float c1bw[C1B_OUT * C1A_OUT * 9]; float c1bb[C1B_OUT];
    float c2aw[C2A_OUT * C1B_OUT * 9]; float c2ab[C2A_OUT];
    float c2bw[C2B_OUT * C2A_OUT * 9]; float c2bb[C2B_OUT];
    float c3w [C3_OUT  * C2B_OUT * 9]; float c3b [C3_OUT];
    float f1w [FC1_OUT * FC1_IN];      float f1b [FC1_OUT];
    float f2w [FC2_OUT * FC1_OUT];     float f2b [FC2_OUT];
} Model;

typedef struct {
    float c1a[C1A_OUT * 28 * 28];
    float c1b[C1B_OUT * 28 * 28];
    float p1 [C1B_OUT * 14 * 14]; uint8_t p1_idx[C1B_OUT * 14 * 14];
    float c2a[C2A_OUT * 14 * 14];
    float c2b[C2B_OUT * 14 * 14];
    float p2 [C2B_OUT * 7 * 7];   uint8_t p2_idx[C2B_OUT * 7 * 7];
    float c3 [C3_OUT  * 7 * 7];
    float p3 [C3_OUT  * 3 * 3];   uint8_t p3_idx[C3_OUT * 3 * 3];
    float f1 [FC1_OUT];
    float f2 [FC2_OUT];
    float probs[FC2_OUT];
} Act;

static uint64_t rng_s = 987654321012345ULL;
static float rand_u01(void) {
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    return (float)((rng_s * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f;
}
static float rand_n(float std) {
    float u1 = rand_u01() + 1e-7f, u2 = rand_u01();
    return std * sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void init_model(Model *m) {
    memset(m, 0, sizeof(*m));
    #define INIT_ARR(arr, fan_in) do { \
        float sd = sqrtf(2.0f / (float)(fan_in)); \
        for (size_t i = 0; i < sizeof(arr)/sizeof(float); i++) (arr)[i] = rand_n(sd); \
    } while (0)
    INIT_ARR(m->c1aw, 1 * 9);
    INIT_ARR(m->c1bw, C1A_OUT * 9);
    INIT_ARR(m->c2aw, C1B_OUT * 9);
    INIT_ARR(m->c2bw, C2A_OUT * 9);
    INIT_ARR(m->c3w,  C2B_OUT * 9);
    INIT_ARR(m->f1w,  FC1_IN);
    INIT_ARR(m->f2w,  FC1_OUT);
    #undef INIT_ARR
}

static void conv3x3_relu(const float *in, int cin, int H, int W,
                         const float *w, const float *b, float *out, int cout) {
    int HW = H * W;
    for (int oc = 0; oc < cout; oc++) {
        float bv = b[oc];
        float *o = out + oc * HW;
        const float *wk = w + oc * cin * 9;
        for (int i = 0; i < HW; i++) o[i] = bv;
        for (int ic = 0; ic < cin; ic++) {
            const float *inp = in + ic * HW;
            const float *k = wk + ic * 9;
            for (int y = 0; y < H; y++) {
                float *orow = o + y * W;
                for (int ky = -1; ky <= 1; ky++) {
                    int iy = y + ky;
                    if ((unsigned)iy >= (unsigned)H) continue;
                    const float *irow = inp + iy * W;
                    float k0 = k[(ky + 1) * 3 + 0];
                    float k1 = k[(ky + 1) * 3 + 1];
                    float k2 = k[(ky + 1) * 3 + 2];
                    orow[0] += irow[0] * k1 + irow[1] * k2;
                    for (int x = 1; x < W - 1; x++) {
                        orow[x] += irow[x - 1] * k0 + irow[x] * k1 + irow[x + 1] * k2;
                    }
                    orow[W - 1] += irow[W - 2] * k0 + irow[W - 1] * k1;
                }
            }
        }
        for (int i = 0; i < HW; i++) if (o[i] < 0.0f) o[i] = 0.0f;
    }
}

static void maxpool2x2(const float *in, int C, int H, int W, float *out, uint8_t *idx) {
    int oH = H / 2, oW = W / 2;
    for (int c = 0; c < C; c++) {
        const float *inp = in + c * H * W;
        float *op = out + c * oH * oW;
        uint8_t *ip = idx + c * oH * oW;
        for (int y = 0; y < oH; y++) {
            for (int x = 0; x < oW; x++) {
                int y0 = y * 2, x0 = x * 2;
                float best = inp[y0 * W + x0]; uint8_t bi = 0;
                float v1 = inp[y0 * W + x0 + 1]; if (v1 > best) { best = v1; bi = 1; }
                float v2 = inp[(y0 + 1) * W + x0]; if (v2 > best) { best = v2; bi = 2; }
                float v3 = inp[(y0 + 1) * W + x0 + 1]; if (v3 > best) { best = v3; bi = 3; }
                op[y * oW + x] = best;
                ip[y * oW + x] = bi;
            }
        }
    }
}

static void conv3x3_bwd(const float *in, const float *out_relu, const float *dout,
                        int cin, int H, int W, int cout,
                        const float *w, float *din, float *dw, float *db) {
    int HW = H * W;
    if (din) memset(din, 0, (size_t)cin * HW * sizeof(float));
    for (int oc = 0; oc < cout; oc++) {
        const float *orow = out_relu + oc * HW;
        const float *do_c = dout + oc * HW;
        float bsum = 0.0f;
        for (int i = 0; i < HW; i++) if (orow[i] > 0.0f) bsum += do_c[i];
        db[oc] += bsum;

        for (int ic = 0; ic < cin; ic++) {
            const float *inp = in + ic * HW;
            const float *k = w + (oc * cin + ic) * 9;
            float *dwk = dw + (oc * cin + ic) * 9;
            float *dinp = din ? (din + ic * HW) : NULL;
            for (int y = 0; y < H; y++) {
                for (int x = 0; x < W; x++) {
                    int oi = y * W + x;
                    if (orow[oi] <= 0.0f) continue;
                    float g = do_c[oi];
                    if (g == 0.0f) continue;
                    for (int ky = -1; ky <= 1; ky++) {
                        int iy = y + ky;
                        if ((unsigned)iy >= (unsigned)H) continue;
                        const float *irow = inp + iy * W;
                        float *dirow = dinp ? (dinp + iy * W) : NULL;
                        int kr = (ky + 1) * 3;
                        if (x > 0) {
                            dwk[kr + 0] += g * irow[x - 1];
                            if (dirow) dirow[x - 1] += g * k[kr + 0];
                        }
                        dwk[kr + 1] += g * irow[x];
                        if (dirow) dirow[x] += g * k[kr + 1];
                        if (x + 1 < W) {
                            dwk[kr + 2] += g * irow[x + 1];
                            if (dirow) dirow[x + 1] += g * k[kr + 2];
                        }
                    }
                }
            }
        }
    }
}

static void maxpool2x2_bwd(const float *dout, const uint8_t *idx, int C, int H, int W, float *din) {
    memset(din, 0, (size_t)C * H * W * sizeof(float));
    int oH = H / 2, oW = W / 2;
    for (int c = 0; c < C; c++) {
        const float *do_c = dout + c * oH * oW;
        const uint8_t *ip = idx + c * oH * oW;
        float *di_c = din + c * H * W;
        for (int y = 0; y < oH; y++) {
            for (int x = 0; x < oW; x++) {
                uint8_t bi = ip[y * oW + x];
                di_c[(y * 2 + (bi >> 1)) * W + (x * 2 + (bi & 1))] += do_c[y * oW + x];
            }
        }
    }
}

static int forward(const Model *m, const float *img, Act *a) {
    conv3x3_relu(img,    1,       28, 28, m->c1aw, m->c1ab, a->c1a, C1A_OUT);
    conv3x3_relu(a->c1a, C1A_OUT, 28, 28, m->c1bw, m->c1bb, a->c1b, C1B_OUT);
    maxpool2x2(a->c1b, C1B_OUT, 28, 28, a->p1, a->p1_idx);

    conv3x3_relu(a->p1,  C1B_OUT, 14, 14, m->c2aw, m->c2ab, a->c2a, C2A_OUT);
    conv3x3_relu(a->c2a, C2A_OUT, 14, 14, m->c2bw, m->c2bb, a->c2b, C2B_OUT);
    maxpool2x2(a->c2b, C2B_OUT, 14, 14, a->p2, a->p2_idx);

    conv3x3_relu(a->p2,  C2B_OUT, 7, 7, m->c3w, m->c3b, a->c3, C3_OUT);
    maxpool2x2(a->c3, C3_OUT, 7, 7, a->p3, a->p3_idx);

    for (int i = 0; i < FC1_OUT; i++) {
        float acc = m->f1b[i];
        const float *row = m->f1w + i * FC1_IN;
        for (int j = 0; j < FC1_IN; j++) acc += row[j] * a->p3[j];
        a->f1[i] = acc > 0.0f ? acc : 0.0f;
    }
    float mx = -1e9f; int pred = 0;
    for (int i = 0; i < FC2_OUT; i++) {
        float acc = m->f2b[i];
        const float *row = m->f2w + i * FC1_OUT;
        for (int j = 0; j < FC1_OUT; j++) acc += row[j] * a->f1[j];
        a->f2[i] = acc;
        if (acc > mx) { mx = acc; pred = i; }
    }
    float sum = 0.0f;
    for (int i = 0; i < FC2_OUT; i++) { a->probs[i] = expf(a->f2[i] - mx); sum += a->probs[i]; }
    for (int i = 0; i < FC2_OUT; i++) a->probs[i] /= sum;
    return pred;
}

static void backward_one(const Model *m, const float *img, int label, const Act *a, Model *g) {
    float df2[FC2_OUT];
    for (int i = 0; i < FC2_OUT; i++) df2[i] = a->probs[i] - (i == label ? 1.0f : 0.0f);

    float df1[FC1_OUT] = {0};
    for (int i = 0; i < FC2_OUT; i++) {
        g->f2b[i] += df2[i];
        float *gw = g->f2w + i * FC1_OUT;
        const float *w = m->f2w + i * FC1_OUT;
        for (int j = 0; j < FC1_OUT; j++) { gw[j] += df2[i] * a->f1[j]; df1[j] += df2[i] * w[j]; }
    }

    float dp3[FC1_IN] = {0};
    for (int i = 0; i < FC1_OUT; i++) {
        if (a->f1[i] <= 0.0f) continue;
        float d = df1[i];
        g->f1b[i] += d;
        float *gw = g->f1w + i * FC1_IN;
        const float *w = m->f1w + i * FC1_IN;
        for (int j = 0; j < FC1_IN; j++) { gw[j] += d * a->p3[j]; dp3[j] += d * w[j]; }
    }

    float dc3[C3_OUT * 7 * 7];
    maxpool2x2_bwd(dp3, a->p3_idx, C3_OUT, 7, 7, dc3);
    float dp2[C2B_OUT * 7 * 7];
    conv3x3_bwd(a->p2, a->c3, dc3, C2B_OUT, 7, 7, C3_OUT, m->c3w, dp2, g->c3w, g->c3b);

    float dc2b[C2B_OUT * 14 * 14];
    maxpool2x2_bwd(dp2, a->p2_idx, C2B_OUT, 14, 14, dc2b);
    float dc2a[C2A_OUT * 14 * 14];
    conv3x3_bwd(a->c2a, a->c2b, dc2b, C2A_OUT, 14, 14, C2B_OUT, m->c2bw, dc2a, g->c2bw, g->c2bb);
    float dp1[C1B_OUT * 14 * 14];
    conv3x3_bwd(a->p1, a->c2a, dc2a, C1B_OUT, 14, 14, C2A_OUT, m->c2aw, dp1, g->c2aw, g->c2ab);

    float dc1b[C1B_OUT * 28 * 28];
    maxpool2x2_bwd(dp1, a->p1_idx, C1B_OUT, 28, 28, dc1b);
    float dc1a[C1A_OUT * 28 * 28];
    conv3x3_bwd(a->c1a, a->c1b, dc1b, C1A_OUT, 28, 28, C1B_OUT, m->c1bw, dc1a, g->c1bw, g->c1bb);
    conv3x3_bwd(img, a->c1a, dc1a, 1, 28, 28, C1A_OUT, m->c1aw, NULL, g->c1aw, g->c1ab);
}

// Fast per-sample augmentation: flip, rotate +-14 deg, scale 0.85..1.08, shift +-1.5px, stroke thickness/gamma
static void augment_img(const uint8_t *raw, uint32_t seed, float img[784]) {
    #define NEXT_F() ((seed = seed * 1664525u + 1013904223u), ((float)(seed >> 8) / 16777216.0f))
    int flip = (NEXT_F() < 0.5f) ? 1 : 0;
    float angle = (NEXT_F() * 2.0f - 1.0f) * 0.24f; // +-14 deg
    float inv_scale = 1.0f / (0.86f + NEXT_F() * 0.22f);
    float tx = (NEXT_F() * 2.0f - 1.0f) * 1.5f;
    float ty = (NEXT_F() * 2.0f - 1.0f) * 1.5f;
    float gain = 0.72f + NEXT_F() * 0.58f; // simulates thinner/thicker stylus ink!
    float ca = cosf(angle) * inv_scale;
    float sa = sinf(angle) * inv_scale;
    #undef NEXT_F

    for (int y = 0; y < 28; y++) {
        float dy = (float)y - 13.5f - ty;
        for (int x = 0; x < 28; x++) {
            float dx = (float)x - 13.5f - tx;
            float sx = dx * ca - dy * sa + 13.5f;
            float sy = dx * sa + dy * ca + 13.5f;
            if (flip) sx = 27.0f - sx;
            int ix = (int)floorf(sx), iy = (int)floorf(sy);
            float fx = sx - ix, fy = sy - iy;
            float val = 0.0f;
            if ((unsigned)ix < 27 && (unsigned)iy < 27) {
                float p00 = raw[iy * 28 + ix];
                float p10 = raw[iy * 28 + ix + 1];
                float p01 = raw[(iy + 1) * 28 + ix];
                float p11 = raw[(iy + 1) * 28 + ix + 1];
                val = ((p00 * (1 - fx) + p10 * fx) * (1 - fy) +
                       (p01 * (1 - fx) + p11 * fx) * fy) * (1.0f / 255.0f);
            }
            val *= gain;
            if (val > 1.0f) val = 1.0f;
            img[y * 28 + x] = val;
        }
    }
}

static void save_q8_layer(FILE *f, const float *w, int rows, int cols, const float *b) {
    float *sc = malloc((size_t)rows * sizeof(float));
    int8_t *q = malloc((size_t)rows * cols);
    for (int r = 0; r < rows; r++) {
        float mx = 0.0f;
        for (int c = 0; c < cols; c++) {
            float a = fabsf(w[r * cols + c]);
            if (a > mx) mx = a;
        }
        sc[r] = mx > 1e-12f ? (mx / 127.0f) : 1.0f;
        float inv = 1.0f / sc[r];
        for (int c = 0; c < cols; c++) {
            int iv = (int)roundf(w[r * cols + c] * inv);
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            q[r * cols + c] = (int8_t)iv;
        }
    }
    fwrite(sc, sizeof(float), (size_t)rows, f);
    fwrite(b,  sizeof(float), (size_t)rows, f);
    fwrite(q,  1, (size_t)rows * cols, f);
    int pad = (4 - ((rows * cols) & 3)) & 3;
    uint8_t z[4] = {0};
    if (pad) fwrite(z, 1, (size_t)pad, f);
    free(sc); free(q);
}

int main(void) {
    const char *x_path = "/home/ethan/.gemini/antigravity/scratch/nds-toolkit/scripts/quickdraw/x_uint8.bin";
    const char *y_path = "/home/ethan/.gemini/antigravity/scratch/nds-toolkit/scripts/quickdraw/y_uint8.bin";
    const char *out_path = "/home/ethan/.gemini/antigravity/scratch/nds-toolkit/rom3_doodle_ai/data/doodle_cnn_q8.bin";

    int total = NUM_CLASSES * N_PER_CLASS;
    uint8_t *X_all = malloc((size_t)total * 784);
    uint8_t *y_all = malloc((size_t)total);
    FILE *fx = fopen(x_path, "rb"); fread(X_all, 1, (size_t)total * 784, fx); fclose(fx);
    FILE *fy = fopen(y_path, "rb"); fread(y_all, 1, (size_t)total, fy); fclose(fy);

    int *tr_idx = malloc(N_TRAIN * sizeof(int));
    int *va_idx = malloc(N_VAL * sizeof(int));
    int ti = 0, vi = 0;
    for (int c = 0; c < NUM_CLASSES; c++) {
        for (int i = 0; i < N_PER_CLASS; i++) {
            int gidx = c * N_PER_CLASS + i;
            if (i < N_TRAIN_PC) tr_idx[ti++] = gidx;
            else va_idx[vi++] = gidx;
        }
    }

    static Model mod, adam_m, adam_v;
    init_model(&mod);
    memset(&adam_m, 0, sizeof(adam_m));
    memset(&adam_v, 0, sizeof(adam_v));
    size_t n_params = sizeof(Model) / sizeof(float);
    printf("VGG-5 CNN parameters: %zu (%.1f KB in int8)\n", n_params, n_params / 1024.0f);

    int batch = 64;
    int epochs = 10;
    int step = 0;
    float base_lr = 0.002f;

    int max_threads = omp_get_max_threads();
    Model *t_grads = calloc((size_t)max_threads, sizeof(Model));
    printf("Training on %d augmented samples (val=%d) with %d threads...\n", N_TRAIN, N_VAL, max_threads);

    for (int ep = 0; ep < epochs; ep++) {
        for (int i = N_TRAIN - 1; i > 0; i--) {
            int j = (int)(rand_u01() * (i + 1));
            int tmp = tr_idx[i]; tr_idx[i] = tr_idx[j]; tr_idx[j] = tmp;
        }
        float lr = base_lr * 0.5f * (1.0f + cosf(3.1415926f * ep / epochs));
        if (lr < 1e-4f) lr = 1e-4f;

        double tr_loss = 0.0;
        int tr_ok = 0;

        for (int b0 = 0; b0 < N_TRAIN; b0 += batch) {
            int bsz = (b0 + batch <= N_TRAIN) ? batch : (N_TRAIN - b0);
            memset(t_grads, 0, (size_t)max_threads * sizeof(Model));
            double bloss = 0.0;
            int bok = 0;

            #pragma omp parallel for reduction(+:bloss,bok)
            for (int bi = 0; bi < bsz; bi++) {
                int tid = omp_get_thread_num();
                int idx = tr_idx[b0 + bi];
                const uint8_t *raw = X_all + (size_t)idx * 784;
                int lbl = y_all[idx];
                float img[784];
                augment_img(raw, (uint32_t)(idx * 2654435761u ^ (ep * 997 + bi * 131)), img);

                Act act;
                int pred = forward(&mod, img, &act);
                if (pred == lbl) bok++;
                bloss += -logf(act.probs[lbl] + 1e-7f);
                backward_one(&mod, img, lbl, &act, &t_grads[tid]);
            }

            tr_loss += bloss;
            tr_ok += bok;
            step++;

            float *pw = (float *)&mod, *pm = (float *)&adam_m, *pv = (float *)&adam_v;
            float b1 = 0.9f, b2 = 0.999f;
            float bc1 = 1.0f - powf(b1, (float)step);
            float bc2 = 1.0f - powf(b2, (float)step);
            float inv_bsz = 1.0f / (float)bsz;

            for (size_t i = 0; i < n_params; i++) {
                float g = 0.0f;
                for (int t = 0; t < max_threads; t++) g += ((float *)&t_grads[t])[i];
                g = g * inv_bsz + 1e-4f * pw[i];
                pm[i] = b1 * pm[i] + (1.0f - b1) * g;
                pv[i] = b2 * pv[i] + (1.0f - b2) * g * g;
                pw[i] -= lr * (pm[i] / bc1) / (sqrtf(pv[i] / bc2) + 1e-8f);
            }
        }

        int va_ok = 0;
        #pragma omp parallel for reduction(+:va_ok)
        for (int i = 0; i < N_VAL; i++) {
            int idx = va_idx[i];
            const uint8_t *raw = X_all + (size_t)idx * 784;
            float img[784];
            for (int k = 0; k < 784; k++) img[k] = raw[k] * (1.0f / 255.0f);
            Act act;
            if (forward(&mod, img, &act) == y_all[idx]) va_ok++;
        }

        printf("Epoch %2d/%d | lr=%.4f | train_loss=%.3f train_acc=%.2f%% | val_acc=%.2f%%\n",
               ep + 1, epochs, lr, tr_loss / N_TRAIN, 100.0 * tr_ok / N_TRAIN, 100.0 * va_ok / N_VAL);
        fflush(stdout);
    }

    FILE *fo = fopen(out_path, "wb");
    uint32_t hdr[8] = { DOODLE_MAGIC_V2, C1A_OUT, C1B_OUT, C2A_OUT, C2B_OUT, C3_OUT, FC1_OUT, FC2_OUT };
    fwrite(hdr, sizeof(uint32_t), 8, fo);
    save_q8_layer(fo, mod.c1aw, C1A_OUT, 1 * 9,       mod.c1ab);
    save_q8_layer(fo, mod.c1bw, C1B_OUT, C1A_OUT * 9, mod.c1bb);
    save_q8_layer(fo, mod.c2aw, C2A_OUT, C1B_OUT * 9, mod.c2ab);
    save_q8_layer(fo, mod.c2bw, C2B_OUT, C2A_OUT * 9, mod.c2bb);
    save_q8_layer(fo, mod.c3w,  C3_OUT,  C2B_OUT * 9, mod.c3b);
    save_q8_layer(fo, mod.f1w,  FC1_OUT, FC1_IN,      mod.f1b);
    save_q8_layer(fo, mod.f2w,  FC2_OUT, FC1_OUT,     mod.f2b);
    long fsz = ftell(fo);
    fclose(fo);
    printf("Exported VGG-5 quantized CNN to %s (%ld bytes, %.1f KB)\n", out_path, fsz, fsz / 1024.0f);

    free(t_grads); free(tr_idx); free(va_idx); free(X_all); free(y_all);
    return 0;
}
