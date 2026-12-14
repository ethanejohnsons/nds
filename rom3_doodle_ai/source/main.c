// ROM 3: DS Doodle AI — Real-Time 16-Class Stylus Drawing Classifier (Quick, Draw! CNN)
#include <nds.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ds_gfx.h"
#include "doodle_cnn.h"
#include "doodle_cnn_q8_bin.h"

#define CANV_SIZE 140
#define CANV_X    10
#define CANV_Y    24

static DualFB fb;
static DoodleCnn cnn;
static bool fat_ok = false;

// High-res drawing canvas (0 = blank, 255 = ink) + 1-step undo buffer
static u8 canvas[CANV_SIZE * CANV_SIZE];
static u8 undo_buf[CANV_SIZE * CANV_SIZE];
static u8 ai_input[28 * 28];

static float probs[DOODLE_CLASSES];
static int sorted_idx[DOODLE_CLASSES];
static bool has_ink = false;
static bool has_result = false;
static bool dirty_infer = false;
static bool infer_running = false;
static u32 infer_start_frame = 0;
static float infer_ms = 0.0f;
static int brush_r = 3;
static u32 frame_cnt = 0;

// Game mode ("Quick, Draw!" 20-second challenge)
static bool game_mode = false;
static int target_cls = 0;
static int game_score = 0;
static int game_streak = 0;
static int game_timer = 0;   // frames remaining (20s = 1200 frames)
static int win_pause = 0;    // celebration banner frames
static int match_streak = 0; // consecutive matching inferences
static u32 rng_seed = 0x1337C0DEu;

static char status_msg[44] = "Draw a doodle on the sketchpad!";

static u32 next_rng(void) {
    rng_seed ^= rng_seed << 13;
    rng_seed ^= rng_seed >> 17;
    rng_seed ^= rng_seed << 5;
    return rng_seed;
}

static void play_sfx(u16 freq, int vol) {
    soundPlayPSG(DutyCycle_50, freq, vol, 64);
}
static int sfx_timer = 0;

static void clear_canvas(void) {
    memcpy(undo_buf, canvas, sizeof(canvas));
    memset(canvas, 0, sizeof(canvas));
    memset(ai_input, 0, sizeof(ai_input));
    memset(probs, 0, sizeof(probs));
    has_ink = false;
    has_result = false;
    dirty_infer = false;
    infer_running = false;
    cnn.stage = CNN_IDLE;
    match_streak = 0;
}

static void start_next_round(void) {
    clear_canvas();
    int next = (int)(next_rng() % DOODLE_CLASSES);
    if (next == target_cls) next = (next + 1) % DOODLE_CLASSES;
    target_cls = next;
    game_timer = 20 * 60; // 20 seconds
    win_pause = 0;
    match_streak = 0;
    snprintf(status_msg, sizeof(status_msg), "Draw: %s!", DOODLE_NAMES[target_cls]);
}

static void draw_ink_dot(int cx, int cy, int r) {
    int r2 = r * r;
    for (int dy = -r; dy <= r; dy++) {
        int y = cy + dy;
        if ((unsigned)y >= CANV_SIZE) continue;
        for (int dx = -r; dx <= r; dx++) {
            int x = cx + dx;
            if ((unsigned)x >= CANV_SIZE) continue;
            if (dx * dx + dy * dy <= r2) {
                canvas[y * CANV_SIZE + x] = 255;
            }
        }
    }
    has_ink = true;
}

static void draw_ink_line(int x0, int y0, int x1, int y1, int r) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (1) {
        draw_ink_dot(x0, y0, r);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

// Crop bounding box, pad & center into 28x28 matching Google Quick, Draw! exact 26x26 fill + AA
static void preprocess_to_28x28(void) {
    int min_x = CANV_SIZE, min_y = CANV_SIZE, max_x = -1, max_y = -1;
    for (int y = 0; y < CANV_SIZE; y++) {
        const u8 *row = canvas + y * CANV_SIZE;
        for (int x = 0; x < CANV_SIZE; x++) {
            if (row[x]) {
                if (x < min_x) min_x = x;
                if (x > max_x) max_x = x;
                if (y < min_y) min_y = y;
                if (y > max_y) max_y = y;
            }
        }
    }
    if (max_x < min_x) {
        memset(ai_input, 0, sizeof(ai_input));
        has_ink = false;
        return;
    }

    int bw = max_x - min_x + 1;
    int bh = max_y - min_y + 1;
    int side = bw > bh ? bw : bh;
    if (side < 20) side = 20;

    // Fit bounding box into 26x26 inside 28x28 (1px border — exact Quick, Draw! geometry!)
    float scale = (float)side / 26.0f;
    float cx = (min_x + max_x) * 0.5f;
    float cy = (min_y + max_y) * 0.5f;

    static u8 raw28[784];
    for (int ty = 0; ty < 28; ty++) {
        float sy0 = cy + ((float)ty - 14.0f) * scale;
        float sy1 = sy0 + scale;
        int iy0 = (int)floorf(sy0);
        int iy1 = (int)ceilf(sy1);
        if (iy1 <= iy0) iy1 = iy0 + 1;

        for (int tx = 0; tx < 28; tx++) {
            float sx0 = cx + ((float)tx - 14.0f) * scale;
            float sx1 = sx0 + scale;
            int ix0 = (int)floorf(sx0);
            int ix1 = (int)ceilf(sx1);
            if (ix1 <= ix0) ix1 = ix0 + 1;

            int sum = 0, cnt = 0;
            for (int y = iy0; y < iy1; y++) {
                for (int x = ix0; x < ix1; x++) {
                    if ((unsigned)x < CANV_SIZE && (unsigned)y < CANV_SIZE) {
                        sum += canvas[y * CANV_SIZE + x];
                    }
                    cnt++;
                }
            }
            int val = cnt > 0 ? (sum / cnt) : 0;
            // Gentle contrast lift for thin stylus lines
            val = (val * 5) / 4;
            if (val > 255) val = 255;
            raw28[ty * 28 + tx] = (u8)val;
        }
    }

    // Light 3x3 anti-aliasing kernel to match Quick, Draw! smooth vector rasterization
    for (int y = 0; y < 28; y++) {
        for (int x = 0; x < 28; x++) {
            int c = raw28[y * 28 + x] * 4;
            int n = 4;
            if (x > 0)  { c += raw28[y * 28 + (x - 1)]; n++; }
            if (x < 27) { c += raw28[y * 28 + (x + 1)]; n++; }
            if (y > 0)  { c += raw28[(y - 1) * 28 + x]; n++; }
            if (y < 27) { c += raw28[(y + 1) * 28 + x]; n++; }
            int v = (c * 5) / (n * 4);
            if (v > 255) v = 255;
            ai_input[y * 28 + x] = (u8)v;
        }
    }
}

static void start_async_inference(void) {
    preprocess_to_28x28();
    if (!has_ink) {
        infer_running = false;
        cnn.stage = CNN_IDLE;
        return;
    }
    doodle_cnn_start(&cnn, ai_input);
    infer_running = true;
    infer_start_frame = frame_cnt;
}

static void finish_async_inference(void) {
    infer_running = false;
    cnn.stage = CNN_IDLE;
    if (!has_ink) return;

    memcpy(probs, cnn.probs, sizeof(probs));
    has_result = true;
    u32 elapsed_frames = frame_cnt - infer_start_frame;
    if (elapsed_frames < 1) elapsed_frames = 1;
    infer_ms = (float)elapsed_frames * (1000.0f / 60.0f);

    // Sort class indices by descending probability
    for (int i = 0; i < DOODLE_CLASSES; i++) sorted_idx[i] = i;
    for (int i = 0; i < DOODLE_CLASSES - 1; i++) {
        for (int j = i + 1; j < DOODLE_CLASSES; j++) {
            if (probs[sorted_idx[j]] > probs[sorted_idx[i]]) {
                int tmp = sorted_idx[i];
                sorted_idx[i] = sorted_idx[j];
                sorted_idx[j] = tmp;
            }
        }
    }

    if (game_mode && win_pause == 0) {
        if (sorted_idx[0] == target_cls && probs[target_cls] >= 0.45f) {
            match_streak++;
            if (match_streak >= 1) {
                game_score += 100 + (game_timer / 12);
                game_streak++;
                win_pause = 95;
                snprintf(status_msg, sizeof(status_msg), "YES! It's a %s! (+streak %d)", DOODLE_NAMES[target_cls], game_streak);
                play_sfx(1046, 70);
                sfx_timer = 12;
            }
        } else {
            match_streak = 0;
        }
    }
}

static void save_doodle_bmp(void) {
    if (!fat_ok) { snprintf(status_msg, sizeof(status_msg), "No SD/FAT available"); return; }
    FILE *f = fopen("/doodle_art.bmp", "wb");
    if (!f) { snprintf(status_msg, sizeof(status_msg), "Error writing BMP"); return; }
    int w = CANV_SIZE, h = CANV_SIZE;
    u32 row_bytes = (u32)(w * 3); // 140 * 3 = 420 (multiple of 4!)
    u32 img_size = row_bytes * (u32)h;
    u32 file_size = 54 + img_size;
    u8 hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    memcpy(hdr + 2, &file_size, 4);
    u32 off = 54; memcpy(hdr + 10, &off, 4);
    u32 dib = 40; memcpy(hdr + 14, &dib, 4);
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    u16 planes = 1, bpp = 24;
    memcpy(hdr + 26, &planes, 2);
    memcpy(hdr + 28, &bpp, 2);
    memcpy(hdr + 34, &img_size, 4);
    fwrite(hdr, 1, 54, f);
    static u8 line[CANV_SIZE * 3];
    for (int y = h - 1; y >= 0; y--) {
        for (int x = 0; x < w; x++) {
            u8 v = (u8)(255 - canvas[y * w + x]);
            line[x * 3 + 0] = v;
            line[x * 3 + 1] = v;
            line[x * 3 + 2] = v;
        }
        fwrite(line, 1, row_bytes, f);
    }
    fclose(f);
    snprintf(status_msg, sizeof(status_msg), "Saved /doodle_art.bmp!");
}

// ---------- UI Layout & Rendering ----------
static const UiBtn BOT_BTNS[6] = {
    {158,  24, 92, 20, "MODE: FREE"},
    {158,  48, 92, 20, "BRUSH: MED"},
    {158,  72, 92, 20, "UNDO"},
    {158,  96, 92, 20, "CLEAR"},
    {158, 120, 92, 20, "SKIP / NEXT"},
    {158, 144, 92, 20, "SAVE BMP"}
};

static void draw_top_screen(void) {
    gfx_clear(fb.top, COL_BG);

    // Header
    gfx_rect(fb.top, 0, 0, SCREEN_W, 18, COL_PANEL);
    gfx_rect(fb.top, 0, 18, SCREEN_W, 1, COL_BORDER);
    gfx_text(fb.top, 6, 5, "DS DOODLE AI v2 (VGG-5)", COL_ACCENT);
    if (infer_running) {
        gfx_circle_fill(fb.top, 186, 9, 3, ((frame_cnt >> 2) & 1) ? COL_GREEN : COL_YELLOW);
    }
    gfx_printf(fb.top, 198, 5, COL_MUTED, "%4.0fms", infer_ms);

    if (game_mode) {
        // Challenge banner
        u16 banner_col = win_pause > 0 ? COL_GREEN : (game_timer < 300 ? COL_RED : COL_PANEL2);
        gfx_rect(fb.top, 6, 23, 244, 28, banner_col);
        gfx_box(fb.top, 6, 23, 244, 28, COL_ACCENT);
        if (win_pause > 0) {
            gfx_text_s(fb.top, 14, 29, "AI GUESSED IT!", COL_BLACK, 2);
        } else {
            char prompt[24];
            snprintf(prompt, sizeof(prompt), "DRAW: %s", DOODLE_NAMES[target_cls]);
            gfx_text_s(fb.top, 12, 30, prompt, COL_WHITE, 2);
            gfx_printf(fb.top, 204, 33, game_timer < 300 ? COL_WHITE : COL_YELLOW, "%2ds", (game_timer + 59) / 60);
        }
        gfx_printf(fb.top, 8, 55, COL_ACCENT, "SCORE: %d   STREAK: %d", game_score, game_streak);
    } else {
        // Top-1 Hero Prediction
        gfx_rect(fb.top, 6, 23, 174, 42, COL_PANEL);
        gfx_box(fb.top, 6, 23, 174, 42, COL_BORDER);
        if (has_result) {
            int top0 = sorted_idx[0];
            int pct = (int)(probs[top0] * 100.0f + 0.5f);
            gfx_text(fb.top, 12, 27, infer_running ? "UPDATING..." : "TOP GUESS:", COL_MUTED);
            gfx_text_s(fb.top, 12, 39, DOODLE_NAMES[top0], pct >= 50 ? COL_GREEN : COL_YELLOW, 2);
            gfx_printf(fb.top, 134, 45, COL_WHITE, "%3d%%", pct);
        } else if (has_ink) {
            gfx_text(fb.top, 12, 31, "Analyzing sketch...", COL_YELLOW);
            gfx_text(fb.top, 12, 46, "Keep drawing freely!", COL_MUTED);
        } else {
            gfx_text(fb.top, 12, 31, "Draw anything below!", COL_WHITE);
            gfx_text(fb.top, 12, 46, "CNN runs live in bg", COL_MUTED);
        }
    }

    // Live 28x28 "AI Vision" preview box (top-right, 2x scaled = 56x56)
    int vx = 188, vy = game_mode ? 58 : 23;
    gfx_rect(fb.top, vx - 2, vy - 2, 60, 68, COL_PANEL);
    gfx_box(fb.top, vx - 2, vy - 2, 60, 68, COL_BORDER);
    for (int y = 0; y < 28; y++) {
        for (int x = 0; x < 28; x++) {
            u8 v = ai_input[y * 28 + x];
            u16 c = rgb8(v, v, v);
            gfx_rect(fb.top, vx + x * 2, vy + y * 2, 2, 2, c);
        }
    }
    gfx_text(fb.top, vx + 3, vy + 57, "AI 28x28", COL_MUTED);

    // Top-5 Probability Bars
    int by0 = 72;
    gfx_text(fb.top, 8, by0 - 1, "TOP 5 PREDICTIONS:", COL_MUTED);
    for (int k = 0; k < 5; k++) {
        int cls = sorted_idx[k];
        int pct = has_result ? (int)(probs[cls] * 100.0f + 0.5f) : 0;
        int y = by0 + 10 + k * 14;
        gfx_printf(fb.top, 8, y + 2, k == 0 && has_result ? COL_WHITE : COL_TEXT, "%-9s", DOODLE_NAMES[cls]);
        gfx_rect(fb.top, 66, y + 1, 86, 10, COL_PANEL);
        int bw = (pct * 84) / 100;
        u16 bc = k == 0 ? COL_GREEN : (k == 1 ? COL_ACCENT : COL_PURPLE);
        if (bw > 0) gfx_rect(fb.top, 67, y + 2, bw, 8, bc);
        gfx_box(fb.top, 66, y + 1, 86, 10, COL_BORDER);
        gfx_printf(fb.top, 156, y + 2, COL_MUTED, "%2d%%", pct);
    }

    // Class cheat-sheet footer on top screen
    gfx_rect(fb.top, 0, 155, SCREEN_W, 37, COL_PANEL);
    gfx_rect(fb.top, 0, 155, SCREEN_W, 1, COL_BORDER);
    gfx_text(fb.top, 4, 159, "Cat House Tree Car Star Sun Fish Apple", COL_MUTED);
    gfx_text(fb.top, 4, 169, "Clock Umbrella Plane Bolt Flower Smiley", COL_MUTED);
    gfx_text(fb.top, 4, 179, "Mug Sword   |  A:Clear  B:Undo  Y:Mode", COL_ACCENT);
}

static void draw_bot_screen(void) {
    gfx_clear(fb.bot, COL_BG);

    // Top bar
    gfx_rect(fb.bot, 0, 0, SCREEN_W, 18, COL_PANEL);
    gfx_rect(fb.bot, 0, 18, SCREEN_W, 1, COL_BORDER);
    gfx_text(fb.bot, 6, 5, status_msg, COL_YELLOW);

    // Sketchpad (crisp paper background + dark ink!)
    gfx_box(fb.bot, CANV_X - 2, CANV_Y - 2, CANV_SIZE + 4, CANV_SIZE + 4, COL_ACCENT);
    gfx_box(fb.bot, CANV_X - 1, CANV_Y - 1, CANV_SIZE + 2, CANV_SIZE + 2, COL_BLACK);
    for (int y = 0; y < CANV_SIZE; y++) {
        u16 *dst = &fb.bot[(CANV_Y + y) * SCREEN_W + CANV_X];
        const u8 *src = &canvas[y * CANV_SIZE];
        for (int x = 0; x < CANV_SIZE; x++) {
            dst[x] = src[x] ? rgb8(18, 22, 34) : rgb8(245, 247, 252);
        }
    }

    // Side control buttons
    for (int i = 0; i < 6; i++) {
        UiBtn b = BOT_BTNS[i];
        bool act = false;
        u16 acc = COL_ACCENT;
        if (i == 0) {
            b.label = game_mode ? "MODE: GAME" : "MODE: FREE";
            act = game_mode;
            acc = COL_GREEN;
        } else if (i == 1) {
            b.label = brush_r <= 2 ? "BRUSH: THIN" : (brush_r <= 3 ? "BRUSH: MED" : "BRUSH: BOLD");
            acc = COL_PURPLE;
        } else if (i == 3) {
            acc = COL_RED;
        } else if (i == 4) {
            b.label = game_mode ? "SKIP WORD" : "INFER NOW";
            acc = COL_YELLOW;
        }
        gfx_btn(fb.bot, &b, act, acc);
    }

    // Bottom hint strip
    gfx_rect(fb.bot, 0, 174, SCREEN_W, 18, COL_PANEL);
    gfx_rect(fb.bot, 0, 174, SCREEN_W, 1, COL_BORDER);
    gfx_text(fb.bot, 8, 179, "Sketch with stylus! AI updates live.", COL_MUTED);
}

static int prev_x = -1, prev_y = -1;

static void handle_input(void) {
    scanKeys();
    u32 down = keysDown();
    u32 held = keysHeld();
    u32 up   = keysUp();
    touchPosition tp;
    touchRead(&tp);

    if (down & KEY_A) { clear_canvas(); snprintf(status_msg, sizeof(status_msg), "Canvas cleared!"); }
    if (down & KEY_B) {
        memcpy(canvas, undo_buf, sizeof(canvas));
        dirty_infer = true;
        snprintf(status_msg, sizeof(status_msg), "Undid last stroke");
    }
    if (down & KEY_Y) {
        game_mode = !game_mode;
        if (game_mode) { game_score = 0; game_streak = 0; start_next_round(); }
        else { clear_canvas(); snprintf(status_msg, sizeof(status_msg), "Free Draw Mode"); }
    }

    if (down & KEY_TOUCH) {
        if (btn_hit(&BOT_BTNS[0], tp.px, tp.py)) {
            game_mode = !game_mode;
            if (game_mode) { game_score = 0; game_streak = 0; start_next_round(); }
            else { clear_canvas(); snprintf(status_msg, sizeof(status_msg), "Free Draw Mode"); }
            return;
        }
        if (btn_hit(&BOT_BTNS[1], tp.px, tp.py)) {
            brush_r = (brush_r == 2) ? 3 : (brush_r == 3 ? 5 : 2);
            return;
        }
        if (btn_hit(&BOT_BTNS[2], tp.px, tp.py)) {
            memcpy(canvas, undo_buf, sizeof(canvas));
            dirty_infer = true;
            snprintf(status_msg, sizeof(status_msg), "Undid last stroke");
            return;
        }
        if (btn_hit(&BOT_BTNS[3], tp.px, tp.py)) {
            clear_canvas();
            snprintf(status_msg, sizeof(status_msg), "Canvas cleared!");
            return;
        }
        if (btn_hit(&BOT_BTNS[4], tp.px, tp.py)) {
            if (game_mode) { game_streak = 0; start_next_round(); }
            else dirty_infer = true;
            return;
        }
        if (btn_hit(&BOT_BTNS[5], tp.px, tp.py)) {
            save_doodle_bmp();
            return;
        }

        // Start stroke inside canvas
        if (tp.px >= CANV_X && tp.px < CANV_X + CANV_SIZE &&
            tp.py >= CANV_Y && tp.py < CANV_Y + CANV_SIZE) {
            memcpy(undo_buf, canvas, sizeof(canvas));
            int cx = tp.px - CANV_X;
            int cy = tp.py - CANV_Y;
            draw_ink_dot(cx, cy, brush_r);
            prev_x = cx; prev_y = cy;
            dirty_infer = true;
        }
    } else if (held & KEY_TOUCH) {
        if (tp.px >= CANV_X && tp.px < CANV_X + CANV_SIZE &&
            tp.py >= CANV_Y && tp.py < CANV_Y + CANV_SIZE) {
            int cx = tp.px - CANV_X;
            int cy = tp.py - CANV_Y;
            if (prev_x >= 0) draw_ink_line(prev_x, prev_y, cx, cy, brush_r);
            else draw_ink_dot(cx, cy, brush_r);
            prev_x = cx; prev_y = cy;
            dirty_infer = true;
        }
    } else {
        prev_x = -1; prev_y = -1;
    }

    // Note: up & KEY_TOUCH handled smoothly by the async background inference loop below!
    (void)up;
}

int main(void) {
    gfx_init(&fb);
    soundEnable();
    fat_ok = fatInitDefault();

    gfx_clear(fb.top, COL_BG);
    gfx_clear(fb.bot, COL_BG);
    gfx_text_s(fb.top, 26, 72, "DS DOODLE AI", COL_ACCENT, 2);
    gfx_text(fb.top, 38, 100, "Loading 16-class Q8 CNN...", COL_TEXT);
    gfx_present(&fb);

    if (!doodle_cnn_init(&cnn, doodle_cnn_q8_bin, doodle_cnn_q8_bin_size)) {
        gfx_text(fb.top, 38, 120, "ERROR: CNN init failed!", COL_RED);
        gfx_present(&fb);
        while (1) swiWaitForVBlank();
    }

    for (int i = 0; i < DOODLE_CLASSES; i++) sorted_idx[i] = i;

    while (1) {
        frame_cnt++;
        rng_seed ^= frame_cnt;

        if (sfx_timer > 0) {
            sfx_timer--;
            if (sfx_timer == 0) {
                for (int c = 8; c < 16; c++) soundKill(c);
            }
        }

        handle_input();

        // Cooperative non-blocking background CNN: runs 1 tiny slice per frame so stylus never freezes!
        if (!infer_running && dirty_infer) {
            dirty_infer = false;
            start_async_inference();
        }
        if (infer_running) {
            if (doodle_cnn_step(&cnn)) {
                finish_async_inference();
            }
        }

        // Game mode timer
        if (game_mode) {
            if (win_pause > 0) {
                win_pause--;
                if (win_pause == 0) start_next_round();
            } else if (game_timer > 0) {
                game_timer--;
                if (game_timer == 0) {
                    game_streak = 0;
                    snprintf(status_msg, sizeof(status_msg), "Time up! Was: %s", DOODLE_NAMES[target_cls]);
                    play_sfx(220, 65);
                    sfx_timer = 18;
                    win_pause = 75;
                }
            }
        }

        draw_top_screen();
        draw_bot_screen();
        gfx_present(&fb);
    }
    return 0;
}
