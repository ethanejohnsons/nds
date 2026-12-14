// Shared lightweight 16-bit framebuffer + 5x7 bitmap font library for NDS
#ifndef DS_GFX_H
#define DS_GFX_H

#include <nds.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdarg.h>
#include <string.h>

#define SCREEN_W 256
#define SCREEN_H 192

// RGB555 compile-time macros with alpha bit (bit 15 = 1 for visible pixel on NDS BMP16)
#define rgb555(r, g, b) ((u16)((1 << 15) | (((b) & 31) << 10) | (((g) & 31) << 5) | ((r) & 31)))
#define rgb8(r, g, b)   rgb555((r) >> 3, (g) >> 3, (b) >> 3)

static inline u16 blend555(u16 dst, u16 src, int alpha_num, int alpha_den) {
    int dr = dst & 31, dg = (dst >> 5) & 31, db = (dst >> 10) & 31;
    int sr = src & 31, sg = (src >> 5) & 31, sb = (src >> 10) & 31;
    int inv = alpha_den - alpha_num;
    int rr = (dr * inv + sr * alpha_num) / alpha_den;
    int rg = (dg * inv + sg * alpha_num) / alpha_den;
    int rb = (db * inv + sb * alpha_num) / alpha_den;
    return rgb555(rr, rg, rb);
}

// Common UI palette
#define COL_BG        rgb8(16, 20, 28)
#define COL_PANEL     rgb8(26, 33, 46)
#define COL_PANEL2    rgb8(36, 45, 64)
#define COL_BORDER    rgb8(64, 82, 112)
#define COL_TEXT      rgb8(235, 240, 248)
#define COL_MUTED     rgb8(140, 158, 184)
#define COL_ACCENT    rgb8(56, 189, 248)
#define COL_GREEN     rgb8(52, 211, 153)
#define COL_YELLOW    rgb8(250, 204, 21)
#define COL_ORANGE    rgb8(251, 146, 60)
#define COL_RED       rgb8(248, 113, 113)
#define COL_PURPLE    rgb8(192, 132, 252)
#define COL_WHITE     rgb8(255, 255, 255)
#define COL_BLACK     rgb8(0, 0, 0)

// Compact 5x7 ASCII font (chars 32..126), 5 bytes per char (column-major, LSB = top row)
static const u8 FONT_5X7[95][5] = {
    {0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x00,0x00,0x5F,0x00,0x00}, // '!'
    {0x00,0x07,0x00,0x07,0x00}, // '"'
    {0x14,0x7F,0x14,0x7F,0x14}, // '#'
    {0x24,0x2A,0x7F,0x2A,0x12}, // '$'
    {0x23,0x13,0x08,0x64,0x62}, // '%'
    {0x36,0x49,0x55,0x22,0x50}, // '&'
    {0x00,0x05,0x03,0x00,0x00}, // '''
    {0x00,0x1C,0x22,0x41,0x00}, // '('
    {0x00,0x41,0x22,0x1C,0x00}, // ')'
    {0x14,0x08,0x3E,0x08,0x14}, // '*'
    {0x08,0x08,0x3E,0x08,0x08}, // '+'
    {0x00,0x50,0x30,0x00,0x00}, // ','
    {0x08,0x08,0x08,0x08,0x08}, // '-'
    {0x00,0x60,0x60,0x00,0x00}, // '.'
    {0x20,0x10,0x08,0x04,0x02}, // '/'
    {0x3E,0x51,0x49,0x45,0x3E}, // '0'
    {0x00,0x42,0x7F,0x40,0x00}, // '1'
    {0x42,0x61,0x51,0x49,0x46}, // '2'
    {0x21,0x41,0x45,0x4B,0x31}, // '3'
    {0x18,0x14,0x12,0x7F,0x10}, // '4'
    {0x27,0x45,0x45,0x45,0x39}, // '5'
    {0x3C,0x4A,0x49,0x49,0x30}, // '6'
    {0x01,0x71,0x09,0x05,0x03}, // '7'
    {0x36,0x49,0x49,0x49,0x36}, // '8'
    {0x06,0x49,0x49,0x29,0x1E}, // '9'
    {0x00,0x36,0x36,0x00,0x00}, // ':'
    {0x00,0x56,0x36,0x00,0x00}, // ';'
    {0x08,0x14,0x22,0x41,0x00}, // '<'
    {0x14,0x14,0x14,0x14,0x14}, // '='
    {0x00,0x41,0x22,0x14,0x08}, // '>'
    {0x02,0x01,0x51,0x09,0x06}, // '?'
    {0x32,0x49,0x79,0x41,0x3E}, // '@'
    {0x7E,0x11,0x11,0x11,0x7E}, // 'A'
    {0x7F,0x49,0x49,0x49,0x36}, // 'B'
    {0x3E,0x41,0x41,0x41,0x22}, // 'C'
    {0x7F,0x41,0x41,0x22,0x1C}, // 'D'
    {0x7F,0x49,0x49,0x49,0x41}, // 'E'
    {0x7F,0x09,0x09,0x09,0x01}, // 'F'
    {0x3E,0x41,0x49,0x49,0x7A}, // 'G'
    {0x7F,0x08,0x08,0x08,0x7F}, // 'H'
    {0x00,0x41,0x7F,0x41,0x00}, // 'I'
    {0x20,0x40,0x41,0x3F,0x01}, // 'J'
    {0x7F,0x08,0x14,0x22,0x41}, // 'K'
    {0x7F,0x40,0x40,0x40,0x40}, // 'L'
    {0x7F,0x02,0x0C,0x02,0x7F}, // 'M'
    {0x7F,0x04,0x08,0x10,0x7F}, // 'N'
    {0x3E,0x41,0x41,0x41,0x3E}, // 'O'
    {0x7F,0x09,0x09,0x09,0x06}, // 'P'
    {0x3E,0x41,0x51,0x21,0x5E}, // 'Q'
    {0x7F,0x09,0x19,0x29,0x46}, // 'R'
    {0x46,0x49,0x49,0x49,0x31}, // 'S'
    {0x01,0x01,0x7F,0x01,0x01}, // 'T'
    {0x3F,0x40,0x40,0x40,0x3F}, // 'U'
    {0x1F,0x20,0x40,0x20,0x1F}, // 'V'
    {0x3F,0x40,0x38,0x40,0x3F}, // 'W'
    {0x63,0x14,0x08,0x14,0x63}, // 'X'
    {0x07,0x08,0x70,0x08,0x07}, // 'Y'
    {0x61,0x51,0x49,0x45,0x43}, // 'Z'
    {0x00,0x7F,0x41,0x41,0x00}, // '['
    {0x02,0x04,0x08,0x10,0x20}, // '\'
    {0x00,0x41,0x41,0x7F,0x00}, // ']'
    {0x04,0x02,0x01,0x02,0x04}, // '^'
    {0x40,0x40,0x40,0x40,0x40}, // '_'
    {0x00,0x01,0x02,0x04,0x00}, // '`'
    {0x20,0x54,0x54,0x54,0x78}, // 'a'
    {0x7F,0x48,0x44,0x44,0x38}, // 'b'
    {0x38,0x44,0x44,0x44,0x20}, // 'c'
    {0x38,0x44,0x44,0x48,0x7F}, // 'd'
    {0x38,0x54,0x54,0x54,0x18}, // 'e'
    {0x08,0x7E,0x09,0x01,0x02}, // 'f'
    {0x0C,0x52,0x52,0x52,0x3E}, // 'g'
    {0x7F,0x08,0x04,0x04,0x78}, // 'h'
    {0x00,0x44,0x7D,0x40,0x00}, // 'i'
    {0x20,0x40,0x44,0x3D,0x00}, // 'j'
    {0x7F,0x10,0x28,0x44,0x00}, // 'k'
    {0x00,0x41,0x7F,0x40,0x00}, // 'l'
    {0x7C,0x04,0x18,0x04,0x78}, // 'm'
    {0x7C,0x08,0x04,0x04,0x78}, // 'n'
    {0x38,0x44,0x44,0x44,0x38}, // 'o'
    {0x7C,0x14,0x14,0x14,0x08}, // 'p'
    {0x08,0x14,0x14,0x18,0x7C}, // 'q'
    {0x7C,0x08,0x04,0x04,0x08}, // 'r'
    {0x48,0x54,0x54,0x54,0x20}, // 's'
    {0x04,0x3F,0x44,0x40,0x20}, // 't'
    {0x3C,0x40,0x40,0x20,0x7C}, // 'u'
    {0x1C,0x20,0x40,0x20,0x1C}, // 'v'
    {0x3C,0x40,0x30,0x40,0x3C}, // 'w'
    {0x44,0x28,0x10,0x28,0x44}, // 'x'
    {0x0C,0x50,0x50,0x50,0x3C}, // 'y'
    {0x44,0x64,0x54,0x4C,0x44}, // 'z'
    {0x00,0x08,0x36,0x41,0x00}, // '{'
    {0x00,0x00,0x7F,0x00,0x00}, // '|'
    {0x00,0x41,0x36,0x08,0x00}, // '}'
    {0x08,0x04,0x08,0x10,0x08}  // '~'
};

typedef struct {
    u16 top[SCREEN_W * SCREEN_H];
    u16 bot[SCREEN_W * SCREEN_H];
    u16 *vram_top;
    u16 *vram_bot;
} DualFB;

static inline void gfx_init(DualFB *fb) {
    videoSetMode(MODE_5_2D);
    videoSetModeSub(MODE_5_2D);
    vramSetBankA(VRAM_A_MAIN_BG);
    vramSetBankC(VRAM_C_SUB_BG);

    int bg_top = bgInit(3, BgType_Bmp16, BgSize_B16_256x256, 0, 0);
    int bg_bot = bgInitSub(3, BgType_Bmp16, BgSize_B16_256x256, 0, 0);
    fb->vram_top = bgGetGfxPtr(bg_top);
    fb->vram_bot = bgGetGfxPtr(bg_bot);

    memset(fb->top, 0, sizeof(fb->top));
    memset(fb->bot, 0, sizeof(fb->bot));
}

static inline void gfx_present(DualFB *fb) {
    DC_FlushRange(fb->top, sizeof(fb->top));
    DC_FlushRange(fb->bot, sizeof(fb->bot));
    swiWaitForVBlank();
    dmaCopy(fb->top, fb->vram_top, sizeof(fb->top));
    dmaCopy(fb->bot, fb->vram_bot, sizeof(fb->bot));
}

static inline void gfx_clear(u16 *buf, u16 col) {
    u32 c32 = ((u32)col << 16) | col;
    u32 *p = (u32 *)buf;
    for (int i = 0; i < (SCREEN_W * SCREEN_H) / 2; i++) p[i] = c32;
}

static inline void gfx_px(u16 *buf, int x, int y, u16 col) {
    if ((unsigned)x < SCREEN_W && (unsigned)y < SCREEN_H)
        buf[y * SCREEN_W + x] = col;
}

static inline void gfx_px_blend(u16 *buf, int x, int y, u16 col, int num, int den) {
    if ((unsigned)x < SCREEN_W && (unsigned)y < SCREEN_H)
        buf[y * SCREEN_W + x] = blend555(buf[y * SCREEN_W + x], col, num, den);
}

static inline void gfx_rect(u16 *buf, int x, int y, int w, int h, u16 col) {
    int x0 = x < 0 ? 0 : x;
    int y0 = y < 0 ? 0 : y;
    int x1 = x + w; if (x1 > SCREEN_W) x1 = SCREEN_W;
    int y1 = y + h; if (y1 > SCREEN_H) y1 = SCREEN_H;
    for (int j = y0; j < y1; j++) {
        u16 *row = buf + j * SCREEN_W;
        for (int i = x0; i < x1; i++) row[i] = col;
    }
}

static inline void gfx_box(u16 *buf, int x, int y, int w, int h, u16 col) {
    gfx_rect(buf, x, y, w, 1, col);
    gfx_rect(buf, x, y + h - 1, w, 1, col);
    gfx_rect(buf, x, y, 1, h, col);
    gfx_rect(buf, x + w - 1, y, 1, h, col);
}

static inline void gfx_line(u16 *buf, int x0, int y0, int x1, int y1, u16 col) {
    int dx = x1 > x0 ? x1 - x0 : x0 - x1;
    int sx = x0 < x1 ? 1 : -1;
    int dy = -(y1 > y0 ? y1 - y0 : y0 - y1);
    int sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (1) {
        gfx_px(buf, x0, y0, col);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static inline void gfx_circle_fill(u16 *buf, int cx, int cy, int r, u16 col) {
    int r2 = r * r;
    for (int dy = -r; dy <= r; dy++) {
        for (int dx = -r; dx <= r; dx++) {
            if (dx * dx + dy * dy <= r2) gfx_px(buf, cx + dx, cy + dy, col);
        }
    }
}

static inline void gfx_char(u16 *buf, int x, int y, char c, u16 col, int scale) {
    if (c < 32 || c > 126) c = '?';
    const u8 *g = FONT_5X7[c - 32];
    for (int cx = 0; cx < 5; cx++) {
        u8 bits = g[cx];
        for (int cy = 0; cy < 7; cy++) {
            if (bits & (1 << cy)) {
                if (scale == 1) {
                    gfx_px(buf, x + cx, y + cy, col);
                } else {
                    gfx_rect(buf, x + cx * scale, y + cy * scale, scale, scale, col);
                }
            }
        }
    }
}

static inline void gfx_text_s(u16 *buf, int x, int y, const char *s, u16 col, int scale) {
    int cur = x;
    while (*s) {
        if (*s == '\n') {
            y += 8 * scale;
            cur = x;
        } else {
            gfx_char(buf, cur, y, *s, col, scale);
            cur += 6 * scale;
        }
        s++;
    }
}

static inline void gfx_text(u16 *buf, int x, int y, const char *s, u16 col) {
    gfx_text_s(buf, x, y, s, col, 1);
}

static inline void gfx_printf(u16 *buf, int x, int y, u16 col, const char *fmt, ...) {
    char tmp[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    gfx_text(buf, x, y, tmp, col);
}

typedef struct {
    int x, y, w, h;
    const char *label;
} UiBtn;

static inline bool btn_hit(const UiBtn *b, int tx, int ty) {
    return tx >= b->x && tx < b->x + b->w && ty >= b->y && ty < b->y + b->h;
}

static inline void gfx_btn(u16 *buf, const UiBtn *b, bool active, u16 accent) {
    u16 bg = active ? accent : COL_PANEL2;
    u16 fg = active ? COL_BLACK : COL_TEXT;
    u16 bd = active ? COL_WHITE : COL_BORDER;
    gfx_rect(buf, b->x, b->y, b->w, b->h, bg);
    gfx_box(buf, b->x, b->y, b->w, b->h, bd);
    int len = (int)strlen(b->label);
    int tx = b->x + (b->w - len * 6) / 2;
    int ty = b->y + (b->h - 7) / 2;
    gfx_text(buf, tx, ty, b->label, fg);
}

#endif // DS_GFX_H
