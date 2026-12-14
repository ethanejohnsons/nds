// ROM 2: DS 15M LLM — Streaming Q4_0 15-Million-Parameter Llama-2 Transformer on Nintendo DS
#include <nds.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds_gfx.h"
#include "llm15m_engine.h"

#define MAX_PROMPT_LEN  84
#define MAX_OUTPUT_LEN  2048
#define MAX_PROMPT_TOKS 64
#define MAX_LINES       128
#define COLS_PER_LINE   41
#define VIS_LINES       16

static DualFB fb;
static Llm15mEngine llm;
static bool fat_ok = false;
static bool model_ok = false;

static char prompt_buf[MAX_PROMPT_LEN + 1] = "Once upon a time, a brave little robot";
static char output_buf[MAX_OUTPUT_LEN + 1];
static int output_len = 0;
static int prompt_char_end = 0;

// Generation state
static bool generating = false;
static int prompt_toks[MAX_PROMPT_TOKS];
static int n_prompt_toks = 0;
static int cur_tok = 1;
static int cur_pos = 0;
static int gen_steps = 0;
static int recent_toks[32];
static int n_recent = 0;

static float temps[4] = {0.0f, 0.5f, 0.75f, 0.95f};
static int temp_idx = 2;
static float last_sec_per_tok = 0.0f;

// UI state
static bool kb_shift = false;
static int scroll_line = 0;
static bool auto_scroll = true;
static u32 frame_cnt = 0;
static char status_msg[44] = "Ready! Tap preset or type & GEN!";

static const char *PRESETS[6] = {
    "Once upon a time, a brave little robot",
    "One sunny day, Lily found a magic",
    "Tim and his dog Max went into the",
    "A tiny dragon lived in a tall tree",
    "Mom baked a big cake, but suddenly",
    "The little astronaut looked at the moon"
};

static const UiBtn PRESET_BTNS[6] = {
    {  4, 24, 80, 16, "Brave robot"},
    { 88, 24, 80, 16, "Magic find"},
    {172, 24, 80, 16, "Tim & Max"},
    {  4, 42, 80, 16, "Tiny dragon"},
    { 88, 42, 80, 16, "Big cake"},
    {172, 42, 80, 16, "Astronaut"}
};

static const UiBtn CTRL_BTNS[5] = {
    {  4, 62, 54, 18, "GEN!"},
    { 61, 62, 46, 18, "STOP"},
    {110, 62, 58, 18, "T:0.75"},
    {171, 62, 42, 18, "SAVE"},
    {216, 62, 36, 18, "CLR"}
};

static const char *KB_ROWS_LO[4] = {
    "1234567890",
    "qwertyuiop",
    "asdfghjkl'",
    "zxcvbnm,.?"
};
static const char *KB_ROWS_HI[4] = {
    "1234567890",
    "QWERTYUIOP",
    "ASDFGHJKL\"",
    "ZXCVBNM!:;"
};

static const UiBtn KB_SHIFT_BTN = {  4, 170, 48, 18, "SHIFT" };
static const UiBtn KB_SPACE_BTN = { 56, 170, 128, 18, "SPACE" };
static const UiBtn KB_BKSP_BTN  = {188, 170, 64, 18, "BKSP" };

static void append_output(const char *s) {
    while (*s && output_len < MAX_OUTPUT_LEN - 1) {
        char c = *s++;
        if (c == '\r') continue;
        if (c == '\n' || (c >= 32 && c <= 126)) {
            output_buf[output_len++] = c;
        }
    }
    output_buf[output_len] = '\0';
}

// Word-wrap output_buf into line ranges
typedef struct { int start; int len; } LineSpan;
static LineSpan lines[MAX_LINES];
static int num_lines = 0;

static void layout_lines(void) {
    num_lines = 0;
    int i = 0;
    while (i < output_len && num_lines < MAX_LINES) {
        if (output_buf[i] == '\n') {
            lines[num_lines].start = i;
            lines[num_lines].len = 0;
            num_lines++;
            i++;
            continue;
        }
        int start = i, last_space = -1, col = 0;
        while (i < output_len && output_buf[i] != '\n' && col < COLS_PER_LINE) {
            if (output_buf[i] == ' ') last_space = i;
            i++; col++;
        }
        int end = i;
        if (i < output_len && output_buf[i] != '\n' && last_space > start) {
            end = last_space;
            i = last_space + 1;
        } else if (i < output_len && output_buf[i] == '\n') {
            i++;
        }
        lines[num_lines].start = start;
        lines[num_lines].len = end - start;
        num_lines++;
    }
    if (auto_scroll) {
        scroll_line = num_lines > VIS_LINES ? (num_lines - VIS_LINES) : 0;
    }
    if (scroll_line > num_lines - VIS_LINES) scroll_line = num_lines - VIS_LINES;
    if (scroll_line < 0) scroll_line = 0;
}

static void draw_top_screen(void) {
    layout_lines();
    gfx_clear(fb.top, COL_BG);

    // Header
    gfx_rect(fb.top, 0, 0, SCREEN_W, 18, COL_PANEL);
    gfx_rect(fb.top, 0, 18, SCREEN_W, 1, COL_BORDER);
    gfx_text(fb.top, 6, 5, "DS 15M LLM (Q4 STREAM)", COL_ACCENT);
    if (last_sec_per_tok > 0.01f) {
        gfx_printf(fb.top, 146, 5, generating ? COL_GREEN : COL_YELLOW, "%4.1fs/t", last_sec_per_tok);
    }
    gfx_printf(fb.top, 198, 5, COL_MUTED, "%3d/%d", cur_pos, LLM15M_SEQ);

    if (!model_ok) {
        gfx_text(fb.top, 10, 40, "Model file not found on SD!", COL_RED);
        gfx_text(fb.top, 10, 58, "Place 'stories15m_q4.bin' in:", COL_WHITE);
        gfx_text(fb.top, 10, 74, "/roms/NDS/Custom Homebrew/", COL_ACCENT);
        gfx_text(fb.top, 10, 88, "or SD card root /", COL_ACCENT);
        gfx_printf(fb.top, 10, 112, fat_ok ? COL_GREEN : COL_ORANGE,
                   "SD/FAT status: %s", fat_ok ? "OK" : "FAILED");
    } else if (num_lines == 0) {
        gfx_text(fb.top, 10, 34, "15-Million Parameter Llama-2 AI", COL_WHITE);
        gfx_text(fb.top, 10, 48, "Streaming Q4_0 directly off R4 SD!", COL_GREEN);
        gfx_text(fb.top, 10, 68, "6 layers | 288 dim | 15K vocab", COL_MUTED);
        gfx_text(fb.top, 10, 80, "58x smarter than 260K model!", COL_YELLOW);
        gfx_text(fb.top, 10, 102, "Note: Large 15M model streams from", COL_MUTED);
        gfx_text(fb.top, 10, 114, "SD (~2-4s per word). Press B or", COL_MUTED);
        gfx_text(fb.top, 10, 126, "tap STOP anytime to pause.", COL_ACCENT);
    } else {
        for (int r = 0; r < VIS_LINES; r++) {
            int li = scroll_line + r;
            if (li >= num_lines) break;
            int y = 23 + r * 9;
            int st = lines[li].start;
            int ln = lines[li].len;
            for (int c = 0; c < ln; c++) {
                u16 col = (st + c < prompt_char_end) ? COL_ACCENT : COL_TEXT;
                gfx_char(fb.top, 5 + c * 6, y, output_buf[st + c], col, 1);
            }
            if (generating && li == num_lines - 1) {
                gfx_rect(fb.top, 5 + ln * 6, y, 5, 7, COL_GREEN);
            }
        }
        if (num_lines > VIS_LINES) {
            int track_h = 144;
            int thumb_h = (VIS_LINES * track_h) / num_lines;
            if (thumb_h < 10) thumb_h = 10;
            int thumb_y = 22 + (scroll_line * (track_h - thumb_h)) / (num_lines - VIS_LINES);
            gfx_rect(fb.top, 252, 22, 3, track_h, COL_PANEL);
            gfx_rect(fb.top, 252, thumb_y, 3, thumb_h, COL_ACCENT);
        }
    }

    // Clean calm status bar (no jarring repeated loading bars!)
    gfx_rect(fb.top, 0, 174, SCREEN_W, 18, COL_PANEL);
    gfx_rect(fb.top, 0, 174, SCREEN_W, 1, COL_BORDER);
    if (generating) {
        static const char *DOTS[4] = {"", ".", "..", "..."};
        const char *d = DOTS[(frame_cnt >> 2) & 3];
        if (cur_pos < n_prompt_toks - 1) {
            gfx_printf(fb.top, 6, 179, COL_ACCENT, "Reading prompt%s  (B/STOP to cancel)", d);
        } else {
            gfx_printf(fb.top, 6, 179, COL_GREEN, "Writing story%s   (B/STOP to halt)", d);
        }
    } else {
        gfx_text(fb.top, 6, 179, status_msg, COL_MUTED);
    }
}

static void draw_bot_screen(void) {
    gfx_clear(fb.bot, COL_BG);

    // Prompt input field
    gfx_rect(fb.bot, 4, 3, 248, 18, COL_PANEL);
    gfx_box(fb.bot, 4, 3, 248, 18, COL_ACCENT);
    int plen = (int)strlen(prompt_buf);
    const char *vis = plen > 38 ? (prompt_buf + plen - 38) : prompt_buf;
    gfx_text(fb.bot, 8, 8, vis, COL_WHITE);
    if ((frame_cnt >> 4) & 1) {
        int cx = 8 + (int)strlen(vis) * 6;
        if (cx < 246) gfx_rect(fb.bot, cx, 7, 4, 9, COL_ACCENT);
    }

    for (int i = 0; i < 6; i++) gfx_btn(fb.bot, &PRESET_BTNS[i], false, COL_PURPLE);

    char tbuf[10];
    snprintf(tbuf, sizeof(tbuf), "T:%.2f", temps[temp_idx]);
    for (int i = 0; i < 5; i++) {
        UiBtn b = CTRL_BTNS[i];
        if (i == 2) b.label = tbuf;
        u16 acc = i == 0 ? COL_GREEN : i == 1 ? COL_RED : i == 2 ? COL_YELLOW : i == 3 ? COL_ACCENT : COL_ORANGE;
        gfx_btn(fb.bot, &b, (i == 0 && generating), acc);
    }

    const char **rows = kb_shift ? KB_ROWS_HI : KB_ROWS_LO;
    for (int r = 0; r < 4; r++) {
        int ky = 84 + r * 21;
        for (int c = 0; c < 10; c++) {
            int kx = 4 + c * 25;
            gfx_rect(fb.bot, kx, ky, 23, 19, COL_PANEL2);
            gfx_box(fb.bot, kx, ky, 23, 19, COL_BORDER);
            gfx_char(fb.bot, kx + 9, ky + 6, rows[r][c], COL_TEXT, 1);
        }
    }

    gfx_btn(fb.bot, &KB_SHIFT_BTN, kb_shift, COL_YELLOW);
    gfx_btn(fb.bot, &KB_SPACE_BTN, false, COL_ACCENT);
    gfx_btn(fb.bot, &KB_BKSP_BTN,  false, COL_ORANGE);
}

static void on_llm_progress(int stage, int total, void *user) {
    (void)stage; (void)total; (void)user;
    // Fast non-stalling input poll (only redraw if user scrolls — saves ~150ms/token!)
    scanKeys();
    u32 down = keysDown();
    bool scrolled = false;
    if (down & KEY_B) {
        llm.abort_requested = true;
    } else if (down & KEY_TOUCH) {
        touchPosition tp;
        touchRead(&tp);
        if (btn_hit(&CTRL_BTNS[1], tp.px, tp.py)) {
            llm.abort_requested = true;
        }
    } else if (down & KEY_UP) {
        auto_scroll = false; scroll_line -= 2; scrolled = true;
    } else if (down & KEY_DOWN) {
        scroll_line += 2;
        if (scroll_line >= num_lines - VIS_LINES) auto_scroll = true;
        scrolled = true;
    }
    if (scrolled) {
        draw_top_screen();
        gfx_present(&fb);
    }
}

static void start_generation(void) {
    if (!model_ok) { snprintf(status_msg, sizeof(status_msg), "Model file missing!"); return; }
    output_len = 0;
    output_buf[0] = '\0';
    scroll_line = 0;
    auto_scroll = true;
    n_recent = 0;
    last_sec_per_tok = 0.0f;

    llm.rng_state ^= ((u64)frame_cnt * 0x9E3779B97F4A7C15ULL) ^ ((u64)TIMER_DATA(0) << 17) ^ 0xCAFEBABEULL;
    if (llm.rng_state == 0) llm.rng_state = 987654321ULL;

    n_prompt_toks = llm15m_encode(&llm, prompt_buf, true, prompt_toks, MAX_PROMPT_TOKS);
    if (n_prompt_toks <= 0) { prompt_toks[0] = 1; n_prompt_toks = 1; }

    append_output(prompt_buf);
    prompt_char_end = output_len;

    cur_tok = prompt_toks[0];
    cur_pos = 0;
    gen_steps = 0;
    generating = true;
    snprintf(status_msg, sizeof(status_msg), "Generating 15M story...");
}

static void save_story_sd(void) {
    if (!fat_ok) { snprintf(status_msg, sizeof(status_msg), "No SD/FAT detected"); return; }
    FILE *f = fopen("/ds_15m_stories.txt", "a");
    if (!f) { snprintf(status_msg, sizeof(status_msg), "Failed writing story"); return; }
    fprintf(f, "--- DS 15M LLM (T=%.2f) ---\n%s\n\n", temps[temp_idx], output_buf);
    fclose(f);
    snprintf(status_msg, sizeof(status_msg), "Saved to /ds_15m_stories.txt!");
}

static void step_generation(void) {
    if (!generating) return;
    if (cur_pos >= LLM15M_SEQ - 1 || gen_steps >= 220) {
        generating = false;
        snprintf(status_msg, sizeof(status_msg), "Story complete! (%d tokens)", cur_pos);
        return;
    }

    bool need_logits = (cur_pos >= n_prompt_toks - 1);
    u32 t0_frames = frame_cnt;
    cpuStartTiming(0);
    bool ok = llm15m_forward(&llm, cur_tok, cur_pos, need_logits, on_llm_progress, NULL);
    u32 ticks = cpuEndTiming();
    (void)t0_frames;

    if (!ok) {
        generating = false;
        snprintf(status_msg, sizeof(status_msg), llm.abort_requested ? "Stopped (%d tokens)" : "SD read error!", cur_pos);
        return;
    }

    int next;
    if (!need_logits) {
        next = prompt_toks[cur_pos + 1];
    } else {
        last_sec_per_tok = (float)ticks / 33513982.0f;
        next = llm15m_sample(&llm, temps[temp_idx], 0.9f, recent_toks, n_recent, 1.08f);
        if (next == 1 || next == 2) {
            generating = false;
            snprintf(status_msg, sizeof(status_msg), "Story finished (%d tokens)!", cur_pos);
            return;
        }
        append_output(llm15m_decode(&llm, cur_tok, next));
    }

    if (n_recent < 32) recent_toks[n_recent++] = next;
    else {
        for (int k = 0; k < 31; k++) recent_toks[k] = recent_toks[k + 1];
        recent_toks[31] = next;
    }

    cur_tok = next;
    cur_pos++;
    gen_steps++;
}

static void prompt_add_char(char ch) {
    int len = (int)strlen(prompt_buf);
    if (len < MAX_PROMPT_LEN) {
        prompt_buf[len] = ch;
        prompt_buf[len + 1] = '\0';
    }
}

static void handle_input(void) {
    scanKeys();
    u32 down = keysDown();
    touchPosition tp;
    touchRead(&tp);

    if (down & KEY_UP) { auto_scroll = false; scroll_line -= 2; }
    if (down & KEY_DOWN) {
        scroll_line += 2;
        if (scroll_line >= num_lines - VIS_LINES) auto_scroll = true;
    }
    if (down & KEY_A) start_generation();
    if (down & KEY_B) { generating = false; snprintf(status_msg, sizeof(status_msg), "Stopped (%d tokens)", cur_pos); }
    if (down & KEY_X) save_story_sd();

    if (down & KEY_TOUCH) {
        for (int i = 0; i < 6; i++) {
            if (btn_hit(&PRESET_BTNS[i], tp.px, tp.py)) {
                strncpy(prompt_buf, PRESETS[i], MAX_PROMPT_LEN);
                prompt_buf[MAX_PROMPT_LEN] = '\0';
                start_generation();
                return;
            }
        }
        if (btn_hit(&CTRL_BTNS[0], tp.px, tp.py)) { start_generation(); return; }
        if (btn_hit(&CTRL_BTNS[1], tp.px, tp.py)) { generating = false; snprintf(status_msg, sizeof(status_msg), "Stopped"); return; }
        if (btn_hit(&CTRL_BTNS[2], tp.px, tp.py)) {
            temp_idx = (temp_idx + 1) % 4;
            snprintf(status_msg, sizeof(status_msg), "Temperature: %.2f", temps[temp_idx]);
            return;
        }
        if (btn_hit(&CTRL_BTNS[3], tp.px, tp.py)) { save_story_sd(); return; }
        if (btn_hit(&CTRL_BTNS[4], tp.px, tp.py)) {
            generating = false; prompt_buf[0] = '\0'; output_len = 0; output_buf[0] = '\0'; cur_pos = 0;
            snprintf(status_msg, sizeof(status_msg), "Cleared");
            return;
        }
        const char **rows = kb_shift ? KB_ROWS_HI : KB_ROWS_LO;
        if (tp.py >= 84 && tp.py < 168 && tp.px >= 4 && tp.px < 254) {
            int r = (tp.py - 84) / 21;
            int c = (tp.px - 4) / 25;
            if (r >= 0 && r < 4 && c >= 0 && c < 10) { prompt_add_char(rows[r][c]); return; }
        }
        if (btn_hit(&KB_SHIFT_BTN, tp.px, tp.py)) { kb_shift = !kb_shift; return; }
        if (btn_hit(&KB_SPACE_BTN, tp.px, tp.py)) { prompt_add_char(' '); return; }
        if (btn_hit(&KB_BKSP_BTN, tp.px, tp.py)) {
            int len = (int)strlen(prompt_buf);
            if (len > 0) prompt_buf[len - 1] = '\0';
            return;
        }
    }
}

int main(void) {
    gfx_init(&fb);
    fat_ok = fatInitDefault();

    gfx_clear(fb.top, COL_BG);
    gfx_clear(fb.bot, COL_BG);
    gfx_text_s(fb.top, 30, 62, "DS 15M LLM", COL_ACCENT, 2);
    gfx_text(fb.top, 26, 94, "Loading 15M Q4 tokenizer & RMS...", COL_TEXT);
    gfx_present(&fb);

    static const char *CANDIDATES[] = {
        "/roms/NDS/Custom Homebrew/stories15m_q4.bin",
        "/stories15m_q4.bin",
        "/data/stories15m_q4.bin",
        "stories15m_q4.bin"
    };
    if (fat_ok) {
        for (int i = 0; i < 4; i++) {
            if (llm15m_open(&llm, CANDIDATES[i])) {
                model_ok = true;
                break;
            }
        }
    }

    while (1) {
        frame_cnt++;
        handle_input();
        if (generating) {
            step_generation();
        }
        draw_top_screen();
        draw_bot_screen();
        gfx_present(&fb);
    }
    return 0;
}
