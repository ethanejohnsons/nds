// ROM 4: DS 5M LLM (100% In-RAM!) — SimpleStories-5M Llama (Q4_BF16, Zero SD Streaming!)
#include <nds.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds_gfx.h"
#include "ss5m_engine.h"
#include "ss5m_q4_bin.h"

#define MAX_PROMPT_LEN  84
#define MAX_OUTPUT_LEN  2048
#define MAX_PROMPT_TOKS 64
#define MAX_LINES       128
#define COLS_PER_LINE   41
#define VIS_LINES       16

static u16 *vram_top = NULL;
static u16 *vram_bot = NULL;
static Ss5mEngine llm;
static bool fat_ok = false;
static bool ui_dirty = true;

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
static int recent_toks[32];
static int n_recent = 0;
static bool cap_next = false;
static bool in_quote = false;
static bool prev_was_apos = false;

static float temps[4] = {0.0f, 0.55f, 0.75f, 0.95f};
static int temp_idx = 2;
static float tok_per_sec = 0.0f;
static u32 gen_ticks_sum = 0;
static int gen_toks_timed = 0;

// UI state
static bool kb_shift = false;
static int scroll_line = 0;
static bool auto_scroll = true;
static u32 frame_cnt = 0;
static char status_msg[44] = "5.37M Llama 100% in RAM! Tap GEN!";

static const char *PRESETS[6] = {
    "Once upon a time, a brave little robot",
    "In a quiet forest, a young fox found",
    "Long ago, a tiny star fell from the sky",
    "Maya opened the mysterious wooden box",
    "Deep under the ocean, a curious whale",
    "The wizard forgot his magic spell and"
};

static const UiBtn PRESET_BTNS[6] = {
    {  4, 24, 80, 16, "Brave robot"},
    { 88, 24, 80, 16, "Young fox"},
    {172, 24, 80, 16, "Tiny star"},
    {  4, 42, 80, 16, "Magic box"},
    { 88, 42, 80, 16, "Deep ocean"},
    {172, 42, 80, 16, "The wizard"}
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

static void append_char(char c) {
    if (output_len < MAX_OUTPUT_LEN - 1) {
        output_buf[output_len++] = c;
        output_buf[output_len] = '\0';
    }
}

static void append_str(const char *s) {
    while (*s) {
        char c = *s++;
        if (c == '\n' || (c >= 32 && c <= 126)) append_char(c);
    }
}

// Clean book-style WordPiece token formatting (spacing + contractions + auto-capitalization!)
static void append_wordpiece(const char *tok) {
    if (!tok || !tok[0]) return;
    if (tok[0] == '#' && tok[1] == '#') {
        append_str(tok + 2);
        prev_was_apos = false;
        return;
    }

    char c0 = tok[0];
    bool single = (tok[1] == '\0');
    bool is_close_punct = single && (c0 == '.' || c0 == ',' || c0 == '!' || c0 == '?' ||
                                     c0 == ';' || c0 == ':' || c0 == ')' || c0 == '\'');

    if (single && c0 == '"') {
        if (!in_quote) {
            if (output_len > 0 && output_buf[output_len - 1] != ' ' && output_buf[output_len - 1] != '\n')
                append_char(' ');
            append_char('"');
            in_quote = true;
            cap_next = true;
        } else {
            append_char('"');
            in_quote = false;
        }
        prev_was_apos = false;
        return;
    }

    if (single && c0 == '\'') {
        append_char('\'');
        prev_was_apos = true;
        return;
    }

    bool need_space = true;
    if (output_len == 0) need_space = false;
    else if (is_close_punct || prev_was_apos) need_space = false;
    else if (output_buf[output_len - 1] == ' ' || output_buf[output_len - 1] == '\n' ||
             output_buf[output_len - 1] == '(' || (output_buf[output_len - 1] == '"' && in_quote)) {
        need_space = false;
    }

    if (need_space) append_char(' ');

    // Auto-capitalize start of sentence or standalone "i"
    bool cap_first = cap_next || (single && c0 == 'i' && !prev_was_apos);
    for (int i = 0; tok[i]; i++) {
        char ch = tok[i];
        if (i == 0 && cap_first && ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
        append_char(ch);
    }

    cap_next = (single && (c0 == '.' || c0 == '!' || c0 == '?'));
    prev_was_apos = false;
}

typedef struct { int start; int len; } LineSpan;
static LineSpan lines[MAX_LINES];
static int num_lines = 0;

static void layout_lines(void) {
    num_lines = 0;
    int i = 0;
    while (i < output_len && num_lines < MAX_LINES) {
        if (output_buf[i] == '\n') {
            lines[num_lines].start = i; lines[num_lines].len = 0; num_lines++; i++;
            continue;
        }
        int start = i, last_space = -1, col = 0;
        while (i < output_len && output_buf[i] != '\n' && col < COLS_PER_LINE) {
            if (output_buf[i] == ' ') last_space = i;
            i++; col++;
        }
        int end = i;
        if (i < output_len && output_buf[i] != '\n' && last_space > start) {
            end = last_space; i = last_space + 1;
        } else if (i < output_len && output_buf[i] == '\n') {
            i++;
        }
        lines[num_lines].start = start;
        lines[num_lines].len = end - start;
        num_lines++;
    }
    if (auto_scroll) scroll_line = num_lines > VIS_LINES ? (num_lines - VIS_LINES) : 0;
    if (scroll_line > num_lines - VIS_LINES) scroll_line = num_lines - VIS_LINES;
    if (scroll_line < 0) scroll_line = 0;
}

static void draw_top_screen(void) {
    layout_lines();
    gfx_clear(vram_top, COL_BG);

    gfx_rect(vram_top, 0, 0, SCREEN_W, 18, COL_PANEL);
    gfx_rect(vram_top, 0, 18, SCREEN_W, 1, COL_BORDER);
    gfx_text(vram_top, 6, 5, "DS 5M LLM (100% RAM)", COL_ACCENT);
    if (tok_per_sec > 0.01f) {
        gfx_printf(vram_top, 140, 5, generating ? COL_GREEN : COL_YELLOW, "%4.1ft/s", tok_per_sec);
    }
    gfx_printf(vram_top, 198, 5, COL_MUTED, "%3d/%d", cur_pos, SS5M_SEQ);

    if (num_lines == 0) {
        gfx_text(vram_top, 10, 34, "SimpleStories-5M Llama (5.37M)", COL_WHITE);
        gfx_text(vram_top, 10, 48, "100% IN DS RAM - ZERO SD STREAM!", COL_GREEN);
        gfx_text(vram_top, 10, 68, "6 layers | 256 dim | GQA | 4K vocab", COL_MUTED);
        gfx_text(vram_top, 10, 80, "Q4_BF16 packed into 2.95 MB RAM!", COL_YELLOW);
        gfx_text(vram_top, 10, 104, "Tap any story starter below or", COL_ACCENT);
        gfx_text(vram_top, 10, 116, "type your own prompt & tap GEN!", COL_ACCENT);
    } else {
        for (int r = 0; r < VIS_LINES; r++) {
            int li = scroll_line + r;
            if (li >= num_lines) break;
            int y = 23 + r * 9;
            int st = lines[li].start;
            int ln = lines[li].len;
            for (int c = 0; c < ln; c++) {
                u16 col = (st + c < prompt_char_end) ? COL_ACCENT : COL_TEXT;
                gfx_char(vram_top, 5 + c * 6, y, output_buf[st + c], col, 1);
            }
            if (generating && li == num_lines - 1) {
                gfx_rect(vram_top, 5 + ln * 6, y, 5, 7, COL_GREEN);
            }
        }
        if (num_lines > VIS_LINES) {
            int track_h = 144;
            int thumb_h = (VIS_LINES * track_h) / num_lines;
            if (thumb_h < 10) thumb_h = 10;
            int thumb_y = 22 + (scroll_line * (track_h - thumb_h)) / (num_lines - VIS_LINES);
            gfx_rect(vram_top, 252, 22, 3, track_h, COL_PANEL);
            gfx_rect(vram_top, 252, thumb_y, 3, thumb_h, COL_ACCENT);
        }
    }

    // Calm status bar (no jarring progress bars!)
    gfx_rect(vram_top, 0, 174, SCREEN_W, 18, COL_PANEL);
    gfx_rect(vram_top, 0, 174, SCREEN_W, 1, COL_BORDER);
    if (generating) {
        static const char *DOTS[4] = {"", ".", "..", "..."};
        const char *d = DOTS[(frame_cnt >> 2) & 3];
        if (cur_pos < n_prompt_toks - 1) {
            gfx_printf(vram_top, 6, 179, COL_ACCENT, "Reading prompt%s  (B/STOP)", d);
        } else {
            gfx_printf(vram_top, 6, 179, COL_GREEN, "Writing story%s   (B/STOP)", d);
        }
    } else {
        gfx_text(vram_top, 6, 179, status_msg, COL_MUTED);
    }
}

static void draw_bot_screen(void) {
    gfx_clear(vram_bot, COL_BG);

    gfx_rect(vram_bot, 4, 3, 248, 18, COL_PANEL);
    gfx_box(vram_bot, 4, 3, 248, 18, COL_ACCENT);
    int plen = (int)strlen(prompt_buf);
    const char *vis = plen > 38 ? (prompt_buf + plen - 38) : prompt_buf;
    gfx_text(vram_bot, 8, 8, vis, COL_WHITE);
    int cx = 8 + (int)strlen(vis) * 6;
    if (cx < 246) gfx_rect(vram_bot, cx, 7, 4, 9, COL_ACCENT);

    for (int i = 0; i < 6; i++) gfx_btn(vram_bot, &PRESET_BTNS[i], false, COL_PURPLE);

    char tbuf[10];
    snprintf(tbuf, sizeof(tbuf), "T:%.2f", temps[temp_idx]);
    for (int i = 0; i < 5; i++) {
        UiBtn b = CTRL_BTNS[i];
        if (i == 2) b.label = tbuf;
        u16 acc = i == 0 ? COL_GREEN : i == 1 ? COL_RED : i == 2 ? COL_YELLOW : i == 3 ? COL_ACCENT : COL_ORANGE;
        gfx_btn(vram_bot, &b, (i == 0 && generating), acc);
    }

    const char **rows = kb_shift ? KB_ROWS_HI : KB_ROWS_LO;
    for (int r = 0; r < 4; r++) {
        int ky = 84 + r * 21;
        for (int c = 0; c < 10; c++) {
            int kx = 4 + c * 25;
            gfx_rect(vram_bot, kx, ky, 23, 19, COL_PANEL2);
            gfx_box(vram_bot, kx, ky, 23, 19, COL_BORDER);
            gfx_char(vram_bot, kx + 9, ky + 6, rows[r][c], COL_TEXT, 1);
        }
    }

    gfx_btn(vram_bot, &KB_SHIFT_BTN, kb_shift, COL_YELLOW);
    gfx_btn(vram_bot, &KB_SPACE_BTN, false, COL_ACCENT);
    gfx_btn(vram_bot, &KB_BKSP_BTN,  false, COL_ORANGE);
}

static void start_generation(void) {
    output_len = 0;
    output_buf[0] = '\0';
    scroll_line = 0;
    auto_scroll = true;
    n_recent = 0;
    in_quote = false;
    prev_was_apos = false;
    gen_ticks_sum = 0;
    gen_toks_timed = 0;
    tok_per_sec = 0.0f;

    llm.rng_state ^= ((u64)frame_cnt * 0x9E3779B97F4A7C15ULL) ^ ((u64)TIMER_DATA(0) << 17) ^ 0x55AA33CCULL;
    if (llm.rng_state == 0) llm.rng_state = 123456789ULL;

    n_prompt_toks = ss5m_encode(&llm, prompt_buf, true, prompt_toks, MAX_PROMPT_TOKS);
    if (n_prompt_toks <= 0) { prompt_toks[0] = 1; n_prompt_toks = 1; }

    append_str(prompt_buf);
    prompt_char_end = output_len;
    cap_next = (output_len == 0 || output_buf[output_len - 1] == '.' ||
                output_buf[output_len - 1] == '!' || output_buf[output_len - 1] == '?');

    cur_tok = prompt_toks[0];
    cur_pos = 0;
    generating = true;
}

static void save_story_sd(void) {
    if (!fat_ok) { snprintf(status_msg, sizeof(status_msg), "No SD/FAT detected"); return; }
    FILE *f = fopen("/ds_5m_stories.txt", "a");
    if (!f) { snprintf(status_msg, sizeof(status_msg), "Failed writing story"); return; }
    fprintf(f, "--- DS 5M LLM (T=%.2f) ---\n%s\n\n", temps[temp_idx], output_buf);
    fclose(f);
    snprintf(status_msg, sizeof(status_msg), "Saved to /ds_5m_stories.txt!");
}

static void step_generation(void) {
    if (!generating) return;
    if (cur_pos >= SS5M_SEQ - 1) {
        generating = false;
        snprintf(status_msg, sizeof(status_msg), "Done! (%d tok, %.1f t/s)", cur_pos, tok_per_sec);
        return;
    }

    bool need_logits = (cur_pos >= n_prompt_toks - 1);
    cpuStartTiming(0);
    ss5m_forward(&llm, cur_tok, cur_pos, need_logits);
    u32 ticks = cpuEndTiming();

    int next;
    if (!need_logits) {
        next = prompt_toks[cur_pos + 1];
    } else {
        gen_ticks_sum += ticks;
        gen_toks_timed++;
        if (gen_ticks_sum > 0) {
            tok_per_sec = ((float)gen_toks_timed * 33513982.0f) / (float)gen_ticks_sum;
        }
        next = ss5m_sample(&llm, temps[temp_idx], 0.9f, recent_toks, n_recent, 1.08f);
        if (next == 1) { // [EOS]
            generating = false;
            snprintf(status_msg, sizeof(status_msg), "Story finished (%d tok, %.1f t/s)!", cur_pos, tok_per_sec);
            return;
        }
        append_wordpiece(ss5m_token_str(&llm, next));
    }

    if (n_recent < 32) recent_toks[n_recent++] = next;
    else {
        for (int k = 0; k < 31; k++) recent_toks[k] = recent_toks[k + 1];
        recent_toks[31] = next;
    }

    cur_tok = next;
    cur_pos++;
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

    if (down) ui_dirty = true;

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
    videoSetMode(MODE_5_2D);
    videoSetModeSub(MODE_5_2D);
    vramSetBankA(VRAM_A_MAIN_BG);
    vramSetBankC(VRAM_C_SUB_BG);
    int bg_top = bgInit(3, BgType_Bmp16, BgSize_B16_256x256, 0, 0);
    int bg_bot = bgInitSub(3, BgType_Bmp16, BgSize_B16_256x256, 0, 0);
    vram_top = bgGetGfxPtr(bg_top);
    vram_bot = bgGetGfxPtr(bg_bot);

    fat_ok = fatInitDefault();

    swiWaitForVBlank();
    gfx_clear(vram_top, COL_BG);
    gfx_clear(vram_bot, COL_BG);
    gfx_text_s(vram_top, 26, 66, "DS 5M LLM", COL_ACCENT, 2);
    gfx_text(vram_top, 28, 96, "Initializing 5.37M Llama in RAM...", COL_TEXT);

    if (!ss5m_init(&llm, ss5m_q4_bin, ss5m_q4_bin_size)) {
        gfx_text(vram_top, 28, 118, "ERROR: Model init failed!", COL_RED);
        while (1) swiWaitForVBlank();
    }

    ui_dirty = true;
    while (1) {
        frame_cnt++;
        handle_input();
        if (generating) {
            step_generation();
            ui_dirty = true;
        }
        if (ui_dirty) {
            swiWaitForVBlank();
            draw_top_screen();
            draw_bot_screen();
            ui_dirty = false;
        } else {
            swiWaitForVBlank();
        }
    }
    return 0;
}
