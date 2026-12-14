#ifndef DOODLE_CNN_H
#define DOODLE_CNN_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#define DOODLE_MAGIC_V2 0x32564E43u // "CNV2"
#define DOODLE_CLASSES  16
#define CNN_C1A         16
#define CNN_C1B         24
#define CNN_C2A         32
#define CNN_C2B         48
#define CNN_C3          64
#define CNN_FC1_IN      576
#define CNN_FC1_OUT     96

extern const char *const DOODLE_NAMES[DOODLE_CLASSES];

typedef struct {
    const float *scales;
    const float *biases;
    const int8_t *q;
} QLayer;

typedef enum {
    CNN_IDLE = 0,
    CNN_STAGE_C1A,
    CNN_STAGE_C1B,
    CNN_STAGE_C2A,
    CNN_STAGE_C2B,
    CNN_STAGE_C3,
    CNN_STAGE_FC,
    CNN_STAGE_DONE
} CnnStage;

typedef struct {
    QLayer c1a, c1b, c2a, c2b, c3, f1, f2;

    // Scratch buffers (kept static in struct, ~120 KB total)
    float buf_a[CNN_C1A * 28 * 28];
    float buf_b[CNN_C2A * 14 * 14];
    int8_t qbuf[CNN_C1A * 28 * 28];

    // Incremental non-blocking inference state (runs 1 tiny slice per frame!)
    CnnStage stage;
    int oc_cursor;
    float cur_in_sc;
    float probs[DOODLE_CLASSES];
    int pred;
} DoodleCnn;

bool doodle_cnn_init(DoodleCnn *net, const uint8_t *data, size_t size);

// Synchronous full inference (used for native validation tests)
int  doodle_cnn_infer(DoodleCnn *net, const uint8_t img28[784], float probs_out[DOODLE_CLASSES]);

// Non-blocking cooperative inference API (keeps stylus drawing locked at 60 FPS!)
void doodle_cnn_start(DoodleCnn *net, const uint8_t img28[784]);
bool doodle_cnn_step(DoodleCnn *net); // returns true on the frame when inference finishes!

#endif // DOODLE_CNN_H
