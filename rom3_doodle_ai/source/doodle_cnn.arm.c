// Non-blocking cooperative int8 5-Conv VGG-style CNN inference engine (32-bit ARM on NDS)
#include "doodle_cnn.h"
#include <string.h>
#include <math.h>

const char *const DOODLE_NAMES[DOODLE_CLASSES] = {
    "Cat", "House", "Tree", "Car",
    "Star", "Sun", "Fish", "Apple",
    "Clock", "Umbrella", "Airplane", "Lightning",
    "Flower", "Smiley", "Mug", "Sword"
};

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static const uint8_t *parse_layer(const uint8_t *p, QLayer *l, int rows, int cols) {
    l->scales = (const float *)p; p += (size_t)rows * 4;
    l->biases = (const float *)p; p += (size_t)rows * 4;
    l->q      = (const int8_t *)p;
    size_t qbytes = (size_t)rows * cols;
    size_t pad = (4 - (qbytes & 3)) & 3;
    p += qbytes + pad;
    return p;
}

bool doodle_cnn_init(DoodleCnn *net, const uint8_t *data, size_t size) {
    memset(net, 0, sizeof(*net));
    if (size < 32) return false;
    if (rd_u32(data) != DOODLE_MAGIC_V2) return false;
    if (rd_u32(data +  4) != CNN_C1A ||
        rd_u32(data +  8) != CNN_C1B ||
        rd_u32(data + 12) != CNN_C2A ||
        rd_u32(data + 16) != CNN_C2B ||
        rd_u32(data + 20) != CNN_C3  ||
        rd_u32(data + 24) != CNN_FC1_OUT ||
        rd_u32(data + 28) != DOODLE_CLASSES) {
        return false;
    }
    const uint8_t *p = data + 32;
    p = parse_layer(p, &net->c1a, CNN_C1A, 1 * 9);
    p = parse_layer(p, &net->c1b, CNN_C1B, CNN_C1A * 9);
    p = parse_layer(p, &net->c2a, CNN_C2A, CNN_C1B * 9);
    p = parse_layer(p, &net->c2b, CNN_C2B, CNN_C2A * 9);
    p = parse_layer(p, &net->c3,  CNN_C3,  CNN_C2B * 9);
    p = parse_layer(p, &net->f1,  CNN_FC1_OUT, CNN_FC1_IN);
    p = parse_layer(p, &net->f2,  DOODLE_CLASSES, CNN_FC1_OUT);
    net->stage = CNN_IDLE;
    return (size_t)(p - data) <= size;
}

static float quantize_act(const float *in, int n, int8_t *out) {
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = in[i] < 0.0f ? -in[i] : in[i];
        if (a > mx) mx = a;
    }
    if (mx < 1e-12f) {
        memset(out, 0, (size_t)n);
        return 0.0f;
    }
    float sc = mx / 127.0f;
    float inv = 127.0f / mx;
    for (int i = 0; i < n; i++) {
        float v = in[i] * inv;
        int iv = (int)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        out[i] = (int8_t)iv;
    }
    return sc;
}

static inline int32_t conv_px(const int8_t *in_q, const int8_t *wk, int cin, int H, int W, int HW, int x, int y) {
    int32_t acc = 0;
    for (int ic = 0; ic < cin; ic++) {
        const int8_t *inp = in_q + ic * HW;
        const int8_t *k = wk + ic * 9;
        for (int ky = -1; ky <= 1; ky++) {
            int iy = y + ky;
            if ((unsigned)iy >= (unsigned)H) continue;
            const int8_t *irow = inp + iy * W;
            const int8_t *krow = k + (ky + 1) * 3;
            if (x > 0) acc += (int32_t)irow[x - 1] * (int32_t)krow[0];
            acc += (int32_t)irow[x] * (int32_t)krow[1];
            if (x + 1 < W) acc += (int32_t)irow[x + 1] * (int32_t)krow[2];
        }
    }
    return acc;
}

// Compute a slice of output channels [oc0 .. oc1) for conv3x3 + ReLU
static void conv3x3_relu_slice(const int8_t *in_q, float in_sc, int cin, int H, int W,
                               const QLayer *l, float *out, int oc0, int oc1) {
    int HW = H * W;
    for (int oc = oc0; oc < oc1; oc++) {
        float sc = l->scales[oc] * in_sc;
        float bias = l->biases[oc];
        const int8_t *wk = l->q + oc * cin * 9;
        float *op = out + oc * HW;
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                int32_t acc = conv_px(in_q, wk, cin, H, W, HW, x, y);
                float val = (float)acc * sc + bias;
                op[y * W + x] = val > 0.0f ? val : 0.0f;
            }
        }
    }
}

// Compute a slice of output channels [oc0 .. oc1) for fused conv3x3 + ReLU + 2x2 MaxPool
static void conv3x3_relu_pool2x2_slice(const int8_t *in_q, float in_sc, int cin, int H, int W,
                                       const QLayer *l, float *out, int oc0, int oc1) {
    int oH = H / 2, oW = W / 2;
    int HW = H * W;
    for (int oc = oc0; oc < oc1; oc++) {
        float sc = l->scales[oc] * in_sc;
        float bias = l->biases[oc];
        const int8_t *wk = l->q + oc * cin * 9;
        float *op = out + oc * oH * oW;
        for (int py = 0; py < oH; py++) {
            for (int px = 0; px < oW; px++) {
                float best = 0.0f;
                for (int dy = 0; dy < 2; dy++) {
                    int y = py * 2 + dy;
                    for (int dx = 0; dx < 2; dx++) {
                        int x = px * 2 + dx;
                        int32_t acc = conv_px(in_q, wk, cin, H, W, HW, x, y);
                        float val = (float)acc * sc + bias;
                        if (val > best) best = val;
                    }
                }
                op[py * oW + px] = best;
            }
        }
    }
}

static void fc_q8(const int8_t *in_q, float in_sc, int n_in,
                  const QLayer *l, float *out, int n_out, bool relu) {
    for (int i = 0; i < n_out; i++) {
        const int8_t *row = l->q + i * n_in;
        int32_t acc = 0;
        int j = 0;
        for (; j <= n_in - 4; j += 4) {
            acc += (int32_t)row[j + 0] * (int32_t)in_q[j + 0];
            acc += (int32_t)row[j + 1] * (int32_t)in_q[j + 1];
            acc += (int32_t)row[j + 2] * (int32_t)in_q[j + 2];
            acc += (int32_t)row[j + 3] * (int32_t)in_q[j + 3];
        }
        for (; j < n_in; j++) acc += (int32_t)row[j] * (int32_t)in_q[j];
        float v = (float)acc * (l->scales[i] * in_sc) + l->biases[i];
        if (relu && v < 0.0f) v = 0.0f;
        out[i] = v;
    }
}

void doodle_cnn_start(DoodleCnn *net, const uint8_t img28[784]) {
    for (int i = 0; i < 784; i++) net->qbuf[i] = (int8_t)((img28[i] * 127) / 255);
    net->cur_in_sc = 1.0f / 127.0f;
    net->stage = CNN_STAGE_C1A;
    net->oc_cursor = 0;
}

// Runs ONE tiny work slice (~3-6 ms on 67 MHz ARM9) so stylus drawing stays locked at 60 FPS!
bool doodle_cnn_step(DoodleCnn *net) {
    switch (net->stage) {
        case CNN_STAGE_C1A: {
            // 16 channels, cin=1, 28x28 -> super light: 8 channels/slice (2 slices total)
            int oc0 = net->oc_cursor;
            int oc1 = oc0 + 8; if (oc1 > CNN_C1A) oc1 = CNN_C1A;
            conv3x3_relu_slice(net->qbuf, net->cur_in_sc, 1, 28, 28, &net->c1a, net->buf_a, oc0, oc1);
            net->oc_cursor = oc1;
            if (oc1 >= CNN_C1A) {
                net->cur_in_sc = quantize_act(net->buf_a, CNN_C1A * 28 * 28, net->qbuf);
                net->stage = CNN_STAGE_C1B;
                net->oc_cursor = 0;
            }
            return false;
        }
        case CNN_STAGE_C1B: {
            // 24 channels, cin=16, 28x28 -> heaviest layer: 2 channels/slice (12 slices)
            int oc0 = net->oc_cursor;
            int oc1 = oc0 + 2; if (oc1 > CNN_C1B) oc1 = CNN_C1B;
            conv3x3_relu_pool2x2_slice(net->qbuf, net->cur_in_sc, CNN_C1A, 28, 28, &net->c1b, net->buf_b, oc0, oc1);
            net->oc_cursor = oc1;
            if (oc1 >= CNN_C1B) {
                net->cur_in_sc = quantize_act(net->buf_b, CNN_C1B * 14 * 14, net->qbuf);
                net->stage = CNN_STAGE_C2A;
                net->oc_cursor = 0;
            }
            return false;
        }
        case CNN_STAGE_C2A: {
            // 32 channels, cin=24, 14x14 -> 4 channels/slice (8 slices)
            int oc0 = net->oc_cursor;
            int oc1 = oc0 + 4; if (oc1 > CNN_C2A) oc1 = CNN_C2A;
            conv3x3_relu_slice(net->qbuf, net->cur_in_sc, CNN_C1B, 14, 14, &net->c2a, net->buf_a, oc0, oc1);
            net->oc_cursor = oc1;
            if (oc1 >= CNN_C2A) {
                net->cur_in_sc = quantize_act(net->buf_a, CNN_C2A * 14 * 14, net->qbuf);
                net->stage = CNN_STAGE_C2B;
                net->oc_cursor = 0;
            }
            return false;
        }
        case CNN_STAGE_C2B: {
            // 48 channels, cin=32, 14x14 -> 4 channels/slice (12 slices)
            int oc0 = net->oc_cursor;
            int oc1 = oc0 + 4; if (oc1 > CNN_C2B) oc1 = CNN_C2B;
            conv3x3_relu_pool2x2_slice(net->qbuf, net->cur_in_sc, CNN_C2A, 14, 14, &net->c2b, net->buf_b, oc0, oc1);
            net->oc_cursor = oc1;
            if (oc1 >= CNN_C2B) {
                net->cur_in_sc = quantize_act(net->buf_b, CNN_C2B * 7 * 7, net->qbuf);
                net->stage = CNN_STAGE_C3;
                net->oc_cursor = 0;
            }
            return false;
        }
        case CNN_STAGE_C3: {
            // 64 channels, cin=48, 7x7 -> 16 channels/slice (4 slices)
            int oc0 = net->oc_cursor;
            int oc1 = oc0 + 16; if (oc1 > CNN_C3) oc1 = CNN_C3;
            conv3x3_relu_pool2x2_slice(net->qbuf, net->cur_in_sc, CNN_C2B, 7, 7, &net->c3, net->buf_a, oc0, oc1);
            net->oc_cursor = oc1;
            if (oc1 >= CNN_C3) {
                net->cur_in_sc = quantize_act(net->buf_a, CNN_FC1_IN, net->qbuf);
                net->stage = CNN_STAGE_FC;
                net->oc_cursor = 0;
            }
            return false;
        }
        case CNN_STAGE_FC: {
            fc_q8(net->qbuf, net->cur_in_sc, CNN_FC1_IN, &net->f1, net->buf_b, CNN_FC1_OUT, true);
            float sc4 = quantize_act(net->buf_b, CNN_FC1_OUT, net->qbuf);
            float logits[DOODLE_CLASSES];
            fc_q8(net->qbuf, sc4, CNN_FC1_OUT, &net->f2, logits, DOODLE_CLASSES, false);

            float mx = logits[0]; int best = 0;
            for (int i = 1; i < DOODLE_CLASSES; i++) if (logits[i] > mx) { mx = logits[i]; best = i; }
            float sum = 0.0f;
            for (int i = 0; i < DOODLE_CLASSES; i++) { net->probs[i] = expf(logits[i] - mx); sum += net->probs[i]; }
            float inv = 1.0f / sum;
            for (int i = 0; i < DOODLE_CLASSES; i++) net->probs[i] *= inv;
            net->pred = best;
            net->stage = CNN_STAGE_DONE;
            return true;
        }
        default:
            return false;
    }
}

int doodle_cnn_infer(DoodleCnn *net, const uint8_t img28[784], float probs_out[DOODLE_CLASSES]) {
    doodle_cnn_start(net, img28);
    while (!doodle_cnn_step(net)) {}
    memcpy(probs_out, net->probs, sizeof(net->probs));
    return net->pred;
}
