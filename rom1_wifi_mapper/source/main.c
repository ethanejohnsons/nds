// ROM 1: WiFi Heatmap DS v2 — Clear Diagnostics, Guided Floorplan Mapping & Room Fingerprinter
#include <nds.h>
#include <dswifi9.h>
#include <fat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ds_gfx.h"

#define MAX_APS        32
#define MAX_FP_APS     8
#define MAX_SAMPLES    240
#define MAX_WALK_PTS   32
#define HIST_LEN       120
#define MAP_X          0
#define MAP_Y          22
#define MAP_W          256
#define MAP_H          130
#define HEAT_W         64
#define HEAT_H         33

#define NUM_ROOMS      6
#define ROOM_SNAPS     4

typedef enum { TAB_WIFI = 0, TAB_MAP, TAB_FIND, TAB_SAVE } UiTab;
typedef enum { TOOL_PIN = 0, TOOL_WALK, TOOL_WALL, TOOL_ERASE } MapTool;

typedef struct {
    char ssid[33];
    u8 bssid[6];
    u8 channel;
    s16 raw_rssi;
    u8 pct;
    u16 flags;
    Wifi_ApSecurityType sec;
    u8 nds_players;
    u8 nds_max;
} ApInfo;

typedef struct {
    u8 bssid[6];
    u8 pct;
} FpEntry;

typedef struct {
    u8 x, y;
    u8 target_pct;
    u8 fp_count;
    FpEntry fp[MAX_FP_APS];
} MapSample;

typedef struct {
    u8 count;
    FpEntry fp[MAX_FP_APS];
} RoomSnap;

typedef struct {
    char name[10];
    u8 num_snaps;
    RoomSnap snaps[ROOM_SNAPS];
} RoomProfile;

typedef struct {
    u8 p0, p1, p2;
    const char *vendor;
} OuiEntry;

static const OuiEntry OUI_TABLE[] = {
    {0x00, 0x09, 0xBF, "Nintendo"}, {0x00, 0x17, 0xAB, "Nintendo"},
    {0x00, 0x1B, 0xEA, "Nintendo"}, {0x00, 0x1F, 0x32, "Nintendo"},
    {0x00, 0x21, 0x47, "Nintendo"}, {0x00, 0x22, 0xAA, "Nintendo"},
    {0x00, 0x23, 0xCC, "Nintendo"}, {0x00, 0x24, 0x1E, "Nintendo"},
    {0x00, 0x25, 0xA0, "Nintendo"}, {0x34, 0xAF, 0x2C, "Nintendo"},
    {0x40, 0xF4, 0x07, "Nintendo"}, {0x58, 0xBD, 0xA3, "Nintendo"},
    {0x7C, 0xBB, 0x8A, "Nintendo"}, {0x98, 0xB6, 0xE9, "Nintendo"},
    {0xA4, 0xC0, 0xE1, "Nintendo"}, {0xCC, 0xFB, 0x65, "Nintendo"},
    {0xD8, 0x6B, 0xF7, "Nintendo"}, {0xE0, 0x0C, 0x7F, "Nintendo"},
    {0x00, 0x14, 0x6C, "Netgear"},  {0x20, 0x4E, 0x7F, "Netgear"},
    {0xA0, 0x40, 0xA0, "Netgear"},  {0xC0, 0x3F, 0x0E, "Netgear"},
    {0x14, 0xCC, 0x20, "TP-Link"},  {0x50, 0xC7, 0xBF, "TP-Link"},
    {0x98, 0xDA, 0xC4, "TP-Link"},  {0xB0, 0xBE, 0x76, "TP-Link"},
    {0xC0, 0x25, 0xE9, "TP-Link"},  {0xE8, 0x94, 0xF6, "TP-Link"},
    {0x04, 0x18, 0xD6, "Ubiquiti"}, {0x18, 0xE8, 0x29, "Ubiquiti"},
    {0x24, 0xA4, 0x3C, "Ubiquiti"}, {0x44, 0xD9, 0xE7, "Ubiquiti"},
    {0x68, 0xD7, 0x9A, "Ubiquiti"}, {0x74, 0x83, 0xC2, "Ubiquiti"},
    {0x78, 0x8A, 0x20, "Ubiquiti"}, {0x80, 0x2A, 0xA8, "Ubiquiti"},
    {0xB4, 0xFB, 0xE4, "Ubiquiti"}, {0xDC, 0x9F, 0xDB, "Ubiquiti"},
    {0xF0, 0x9F, 0xC2, "Ubiquiti"}, {0x00, 0x1A, 0x92, "Asus"},
    {0x04, 0x92, 0x26, "Asus"},     {0x10, 0xBF, 0x48, "Asus"},
    {0x2C, 0x4D, 0x54, "Asus"},     {0x38, 0xD5, 0x47, "Asus"},
    {0x50, 0x46, 0x5D, "Asus"},     {0xAC, 0x9E, 0x17, "Asus"},
    {0x00, 0x18, 0x39, "Linksys"},  {0x20, 0xAA, 0x4B, "Linksys"},
    {0x00, 0x1B, 0x63, "Apple"},    {0x28, 0xCF, 0xDA, "Apple"},
    {0x3C, 0x07, 0x54, "Apple"},    {0xA4, 0x5E, 0x60, "Apple"},
    {0xF0, 0x18, 0x98, "Apple"},    {0x30, 0xFD, 0x38, "Google"},
    {0x54, 0x60, 0x09, "Google"},   {0xF4, 0xF5, 0xD8, "Google"},
    {0x44, 0x07, 0x0B, "Google"},   {0x10, 0x5A, 0x17, "Eero"},
    {0x24, 0x0A, 0xC4, "Espressif"},{0x30, 0xAE, 0xA4, "Espressif"},
    {0x84, 0xCC, 0xA8, "Espressif"},{0xA4, 0xCF, 0x12, "Espressif"},
    {0xB8, 0x27, 0xEB, "RaspPi"},   {0xDC, 0xA6, 0x32, "RaspPi"}
};

static const char *lookup_vendor(const u8 mac[6]) {
    int n = (int)(sizeof(OUI_TABLE) / sizeof(OUI_TABLE[0]));
    for (int i = 0; i < n; i++) {
        if (OUI_TABLE[i].p0 == mac[0] && OUI_TABLE[i].p1 == mac[1] && OUI_TABLE[i].p2 == mac[2])
            return OUI_TABLE[i].vendor;
    }
    if (mac[0] & 0x02) return "Local/Rand";
    return "Unknown";
}

// App State
static DualFB fb;
static bool wifi_ok = false;
static bool fat_ok = false;
static bool demo_mode = false;
static UiTab cur_tab = TAB_WIFI;
static MapTool cur_tool = TOOL_PIN;
static bool show_heat = true;
static bool show_loc = false;
static bool beep_enabled = false;
static bool room_rec_mode = false;

static ApInfo aps[MAX_APS];
static int num_aps = 0;
static int list_scroll = 0;
static bool has_target = false;
static u8 target_bssid[6];
static char target_ssid[33] = "(none)";
static u8 target_pct = 0;
static s16 target_raw = 0;
static u8 target_ch = 0;

static u32 hw_rx_pkts = 0;
static u32 hw_arm7_upd = 0;
static u8 rssi_hist[HIST_LEN];
static int hist_pos = 0;
static u32 frame_cnt = 0;

// Pin ripple visual feedback
static int ripple_x = -1, ripple_y = -1, ripple_timer = 0;
static int sfx_timer = 0;

// Floorplan walls & heatmap
static u8 walls[(MAP_W / 8) * MAP_H];
static MapSample samples[MAX_SAMPLES];
static int num_samples = 0;
static u16 heat_grid[HEAT_W * HEAT_H];
static bool heat_valid[HEAT_W * HEAT_H];
static bool heat_dirty = true;

// Walk-line buffer
static bool walking = false;
static int walk_x0 = 0, walk_y0 = 0;
static MapSample walk_buf[MAX_WALK_PTS];
static int walk_count = 0;
static u32 last_walk_frame = 0;

// Fingerprinted location
static bool loc_valid = false;
static int loc_x = 0, loc_y = 0, loc_conf = 0;

// Room fingerprinting
static RoomProfile rooms[NUM_ROOMS] = {
    {"Living",  0, {{0}}},
    {"Office",  0, {{0}}},
    {"Kitchen", 0, {{0}}},
    {"Bedroom", 0, {{0}}},
    {"Hall",    0, {{0}}},
    {"Bath",    0, {{0}}}
};
static int best_room = -1;
static int best_room_conf = 0;
static int room_scores[NUM_ROOMS];

static char toast_msg[48] = "Scanning live 2.4GHz WiFi...";
static u32 toast_timer = 240;

static void show_toast(const char *msg) {
    strncpy(toast_msg, msg, sizeof(toast_msg) - 1);
    toast_msg[sizeof(toast_msg) - 1] = 0;
    toast_timer = 210;
}

static void play_click(u16 freq, int frames) {
    soundPlayPSG(DutyCycle_50, freq, 55, 64);
    sfx_timer = frames;
}

static u8 rssi_to_pct(s16 rssi) {
    if (rssi < 0) {
        int p = ((rssi + 95) * 100) / 65;
        return (u8)(p < 0 ? 0 : (p > 100 ? 100 : p));
    }
    if (rssi <= 0) return 0;
    int p = ((rssi - 20) * 100) / 195;
    return (u8)(p < 1 ? 1 : (p > 100 ? 100 : p));
}

static int rssi_to_dbm_est(s16 rssi) {
    if (rssi < 0) return rssi;
    if (rssi == 0) return -100;
    int dbm = -98 + (rssi * 66) / 255;
    return dbm > -25 ? -25 : dbm;
}

static u16 pct_to_color(int pct) {
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    int r = 0, g = 0, b = 0;
    if (pct < 25) {
        int t = pct * 255 / 25; r = 20; g = t; b = 235;
    } else if (pct < 50) {
        int t = (pct - 25) * 255 / 25; r = 20; g = 235; b = 235 - t;
    } else if (pct < 75) {
        int t = (pct - 50) * 255 / 25; r = 20 + (t * 235) / 255; g = 235; b = 20;
    } else {
        int t = (pct - 75) * 255 / 25; r = 250; g = 235 - (t * 190) / 255; b = 20;
    }
    return rgb8(r, g, b);
}

static u16 ap_curve_color(int idx) {
    static const u16 pal[8] = {
        rgb8(56, 189, 248), rgb8(52, 211, 153), rgb8(250, 204, 21),
        rgb8(248, 113, 113), rgb8(192, 132, 252), rgb8(251, 146, 60),
        rgb8(244, 114, 182), rgb8(129, 140, 248)
    };
    return pal[idx & 7];
}

static inline bool wall_get(int x, int y) {
    if ((unsigned)x >= MAP_W || (unsigned)y >= MAP_H) return false;
    return (walls[(y * (MAP_W / 8)) + (x >> 3)] >> (x & 7)) & 1;
}

static inline void wall_set(int x, int y, bool val) {
    if ((unsigned)x >= MAP_W || (unsigned)y >= MAP_H) return;
    int idx = (y * (MAP_W / 8)) + (x >> 3);
    u8 bit = (u8)(1 << (x & 7));
    if (val) walls[idx] |= bit; else walls[idx] &= ~bit;
}

static void wall_brush(int cx, int cy, int r, bool val) {
    for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++)
            if (dx * dx + dy * dy <= r * r) wall_set(cx + dx, cy + dy, val);
}

static void wall_line(int x0, int y0, int x1, int y1, int r, bool val) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (1) {
        wall_brush(x0, y0, r, val);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static int cmp_ap_desc(const void *a, const void *b) {
    return (int)((const ApInfo *)b)->pct - (int)((const ApInfo *)a)->pct;
}

static void restart_wifi_scan(void) {
    if (!wifi_ok) {
        wifi_ok = Wifi_InitDefault(INIT_ONLY);
        if (wifi_ok) {
            for (int i = 0; i < 60 && !Wifi_LibraryModeReady(); i++) cothread_yield_irq(IRQ_VBLANK);
        }
    }
    if (wifi_ok) {
        Wifi_ScanModeFilter(WSCAN_LIST_ALL);
        show_toast("Restarted 2.4GHz channel scan!");
    } else {
        show_toast("WiFi init failed! Check 3DS wireless");
    }
}

static void update_wifi_scan(void) {
    if (demo_mode) {
        static const struct { const char *name; u8 ch; u8 mac[6]; u8 base; Wifi_ApSecurityType sec; u16 flg; } sim[6] = {
            {"HomeWiFi_2.4G",  6, {0x04,0x18,0xD6,0x11,0x22,0x01}, 84, AP_SECURITY_WPA2, WFLAG_APDATA_WPA},
            {"Neighbor_Net",   1, {0x50,0xC7,0xBF,0x44,0x55,0x02}, 58, AP_SECURITY_WPA2, WFLAG_APDATA_WPA},
            {"Mesh_Upstairs", 11, {0x30,0xFD,0x38,0x77,0x88,0x03}, 71, AP_SECURITY_WPA2, WFLAG_APDATA_WPA},
            {"IoT_Sensors",    6, {0x24,0x0A,0xC4,0xAA,0xBB,0x04}, 42, AP_SECURITY_WPA2, WFLAG_APDATA_WPA},
            {"Guest_Open",     3, {0x14,0xCC,0x20,0xCC,0xDD,0x05}, 31, AP_SECURITY_OPEN, 0},
            {"PictoChat_RmA",  7, {0x00,0x1B,0xEA,0x99,0x00,0x06}, 64, AP_SECURITY_OPEN, WFLAG_APDATA_NINTENDO_TAG}
        };
        num_aps = 6;
        hw_rx_pkts += 2;
        hw_arm7_upd++;
        for (int i = 0; i < 6; i++) {
            snprintf(aps[i].ssid, sizeof(aps[i].ssid), "%s", sim[i].name);
            memcpy(aps[i].bssid, sim[i].mac, 6);
            aps[i].channel = sim[i].ch;
            int p = sim[i].base + (int)(sinf(frame_cnt * 0.04f + i * 1.7f) * 6.0f);
            aps[i].pct = (u8)(p < 5 ? 5 : (p > 98 ? 98 : p));
            aps[i].raw_rssi = (s16)(-95 + (aps[i].pct * 65) / 100);
            aps[i].sec = sim[i].sec;
            aps[i].flags = sim[i].flg | WFLAG_APDATA_ACTIVE;
            aps[i].nds_players = 2; aps[i].nds_max = 16;
        }
    } else if (wifi_ok) {
        hw_rx_pkts = Wifi_GetStats(WSTAT_RXPACKETS);
        hw_arm7_upd = Wifi_GetStats(WSTAT_ARM7_UPDATES);
        int raw_n = Wifi_GetNumAP();
        if (raw_n > MAX_APS) raw_n = MAX_APS;
        int out = 0;
        for (int i = 0; i < raw_n; i++) {
            Wifi_AccessPoint ap;
            if (Wifi_GetAPData(i, &ap) == WIFI_RETURN_OK) {
                if (ap.channel < 1 || ap.channel > 14) continue;
                ApInfo *dst = &aps[out++];
                memset(dst, 0, sizeof(*dst));
                if (ap.ssid_len > 0) {
                    int len = ap.ssid_len > 32 ? 32 : ap.ssid_len;
                    memcpy(dst->ssid, ap.ssid, (size_t)len);
                    dst->ssid[len] = 0;
                } else if (ap.flags & WFLAG_APDATA_NINTENDO_TAG) {
                    snprintf(dst->ssid, sizeof(dst->ssid), "[NDS %04X]", (unsigned)(ap.nintendo.game_id & 0xFFFF));
                } else {
                    strcpy(dst->ssid, "<hidden>");
                }
                memcpy(dst->bssid, ap.bssid, 6);
                dst->channel = ap.channel;
                dst->raw_rssi = ap.rssi;
                dst->pct = rssi_to_pct(ap.rssi);
                dst->flags = ap.flags;
                dst->sec = ap.security_type;
                dst->nds_players = ap.nintendo.players_current;
                dst->nds_max = ap.nintendo.players_max;
            }
        }
        num_aps = out;
    }

    if (num_aps > 1) qsort(aps, (size_t)num_aps, sizeof(ApInfo), cmp_ap_desc);

    if (!has_target && num_aps > 0) {
        memcpy(target_bssid, aps[0].bssid, 6);
        snprintf(target_ssid, sizeof(target_ssid), "%s", aps[0].ssid);
        has_target = true;
    }

    bool found = false;
    if (has_target) {
        for (int i = 0; i < num_aps; i++) {
            if (memcmp(aps[i].bssid, target_bssid, 6) == 0) {
                target_pct = aps[i].pct;
                target_raw = aps[i].raw_rssi;
                target_ch  = aps[i].channel;
                snprintf(target_ssid, sizeof(target_ssid), "%s", aps[i].ssid);
                found = true;
                break;
            }
        }
    }
    if (!found) { target_pct = 0; target_raw = 0; }

    if ((frame_cnt % 6) == 0) {
        rssi_hist[hist_pos] = target_pct;
        hist_pos = (hist_pos + 1) % HIST_LEN;
    }
}

static void capture_fingerprint(FpEntry out[MAX_FP_APS], u8 *out_count) {
    int n = num_aps < MAX_FP_APS ? num_aps : MAX_FP_APS;
    *out_count = (u8)n;
    for (int i = 0; i < n; i++) {
        memcpy(out[i].bssid, aps[i].bssid, 6);
        out[i].pct = aps[i].pct;
    }
}

static int fp_distance(const FpEntry *fp, u8 fp_count) {
    if (fp_count == 0 || num_aps == 0) return -1;
    int overlap = 0, sum_sq = 0;
    for (int i = 0; i < fp_count; i++) {
        int live_p = -1;
        for (int j = 0; j < num_aps; j++) {
            if (memcmp(fp[i].bssid, aps[j].bssid, 6) == 0) { live_p = aps[j].pct; break; }
        }
        if (live_p >= 0) {
            int d = live_p - (int)fp[i].pct;
            sum_sq += d * d;
            overlap++;
        } else {
            int d = (int)fp[i].pct / 2 + 12;
            sum_sq += d * d;
        }
    }
    return overlap == 0 ? -1 : (sum_sq / fp_count);
}

static void update_localization(void) {
    if (num_samples > 0 && num_aps > 0) {
        int best_idx[3] = {-1, -1, -1};
        int best_dist[3] = {1000000, 1000000, 1000000};
        for (int i = 0; i < num_samples; i++) {
            int d = fp_distance(samples[i].fp, samples[i].fp_count);
            if (d < 0) continue;
            for (int k = 0; k < 3; k++) {
                if (d < best_dist[k]) {
                    for (int m = 2; m > k; m--) { best_dist[m] = best_dist[m - 1]; best_idx[m] = best_idx[m - 1]; }
                    best_dist[k] = d; best_idx[k] = i;
                    break;
                }
            }
        }
        if (best_idx[0] >= 0) {
            float wx = 0, wy = 0, ws = 0;
            for (int k = 0; k < 3; k++) {
                if (best_idx[k] < 0) continue;
                float w = 1.0f / (float)(best_dist[k] + 15);
                wx += w * samples[best_idx[k]].x;
                wy += w * samples[best_idx[k]].y;
                ws += w;
            }
            loc_x = (int)(wx / ws + 0.5f);
            loc_y = (int)(wy / ws + 0.5f);
            int c = 100 - (int)(sqrtf((float)best_dist[0]) * 2.0f);
            loc_conf = c < 5 ? 5 : (c > 99 ? 99 : c);
            loc_valid = true;
        } else loc_valid = false;
    } else loc_valid = false;

    best_room = -1; best_room_conf = 0;
    for (int r = 0; r < NUM_ROOMS; r++) {
        room_scores[r] = 0;
        if (rooms[r].num_snaps == 0) continue;
        int min_d = 1000000;
        for (int s = 0; s < rooms[r].num_snaps; s++) {
            int d = fp_distance(rooms[r].snaps[s].fp, rooms[r].snaps[s].count);
            if (d >= 0 && d < min_d) min_d = d;
        }
        if (min_d < 1000000) {
            int sc = 100 - (int)(sqrtf((float)min_d) * 2.0f);
            room_scores[r] = sc < 5 ? 5 : (sc > 99 ? 99 : sc);
            if (room_scores[r] > best_room_conf) { best_room_conf = room_scores[r]; best_room = r; }
        }
    }
}

static void add_sample(int mx, int my) {
    if (mx < 0 || mx >= MAP_W || my < 0 || my >= MAP_H) return;
    if (num_samples >= MAX_SAMPLES) { show_toast("Map full (240 pins)!"); return; }
    MapSample *s = &samples[num_samples++];
    s->x = (u8)mx; s->y = (u8)my;
    s->target_pct = target_pct;
    capture_fingerprint(s->fp, &s->fp_count);
    heat_dirty = true;
    ripple_x = mx; ripple_y = my; ripple_timer = 18;
    play_click((u16)(600 + target_pct * 8), 4);
}

static void recompute_heatmap(void) {
    if (!heat_dirty) return;
    heat_dirty = false;
    if (num_samples == 0) { memset(heat_valid, 0, sizeof(heat_valid)); return; }
    const int r2 = 56 * 56;
    for (int gy = 0; gy < HEAT_H; gy++) {
        int py = gy * 4 + 2;
        for (int gx = 0; gx < HEAT_W; gx++) {
            int px = gx * 4 + 2;
            float num = 0.0f, den = 0.0f;
            int min_d2 = 999999;
            for (int i = 0; i < num_samples; i++) {
                int dx = px - samples[i].x, dy = py - samples[i].y;
                int d2 = dx * dx + dy * dy;
                if (d2 < min_d2) min_d2 = d2;
                if (d2 < r2) {
                    float w = 1.0f / (float)(d2 + 12);
                    num += w * samples[i].target_pct;
                    den += w;
                }
            }
            int idx = gy * HEAT_W + gx;
            if (den > 0.0f && min_d2 < r2) {
                heat_grid[idx] = pct_to_color((int)(num / den + 0.5f));
                heat_valid[idx] = true;
            } else heat_valid[idx] = false;
        }
    }
}

// ---------- SD Card Save/Export ----------
#define MAP_MAGIC 0x57464D32u // "WFM2"

static void save_map_dat(void) {
    if (!fat_ok) { show_toast("No SD card / FAT detected"); return; }
    FILE *f = fopen("/wifi_map.dat", "wb");
    if (!f) { show_toast("Error writing /wifi_map.dat"); return; }
    u32 magic = MAP_MAGIC;
    fwrite(&magic, 4, 1, f);
    fwrite(target_bssid, 6, 1, f);
    fwrite(target_ssid, 33, 1, f);
    fwrite(walls, sizeof(walls), 1, f);
    fwrite(&num_samples, sizeof(num_samples), 1, f);
    fwrite(samples, sizeof(MapSample), (size_t)num_samples, f);
    fwrite(rooms, sizeof(rooms), 1, f);
    fclose(f);
    play_click(1100, 5);
    show_toast("Saved /wifi_map.dat!");
}

static void load_map_dat(void) {
    if (!fat_ok) { show_toast("No SD card / FAT detected"); return; }
    FILE *f = fopen("/wifi_map.dat", "rb");
    if (!f) { show_toast("/wifi_map.dat not found"); return; }
    u32 magic = 0;
    if (fread(&magic, 4, 1, f) != 1 || magic != MAP_MAGIC) { fclose(f); show_toast("Invalid map file"); return; }
    fread(target_bssid, 6, 1, f);
    fread(target_ssid, 33, 1, f);
    has_target = (target_ssid[0] != 0 && strcmp(target_ssid, "(none)") != 0);
    fread(walls, sizeof(walls), 1, f);
    int n = 0; fread(&n, sizeof(n), 1, f);
    if (n < 0) n = 0; if (n > MAX_SAMPLES) n = MAX_SAMPLES;
    num_samples = n;
    if (n > 0) fread(samples, sizeof(MapSample), (size_t)n, f);
    fread(rooms, sizeof(rooms), 1, f);
    fclose(f);
    heat_dirty = true;
    play_click(900, 5);
    show_toast("Loaded /wifi_map.dat!");
}

static void export_heatmap_bmp(void) {
    if (!fat_ok) { show_toast("No SD card / FAT detected"); return; }
    recompute_heatmap();
    FILE *f = fopen("/wifi_heatmap.bmp", "wb");
    if (!f) { show_toast("Error writing BMP"); return; }
    int w = MAP_W, h = MAP_H;
    u32 row_bytes = (u32)(w * 3), img_size = row_bytes * (u32)h, file_size = 54 + img_size;
    u8 hdr[54] = {0};
    hdr[0] = 'B'; hdr[1] = 'M';
    memcpy(hdr + 2, &file_size, 4);
    u32 off = 54; memcpy(hdr + 10, &off, 4);
    u32 dib = 40; memcpy(hdr + 14, &dib, 4);
    memcpy(hdr + 18, &w, 4); memcpy(hdr + 22, &h, 4);
    u16 planes = 1, bpp = 24;
    memcpy(hdr + 26, &planes, 2); memcpy(hdr + 28, &bpp, 2);
    memcpy(hdr + 34, &img_size, 4);
    fwrite(hdr, 1, 54, f);
    static u8 line[MAP_W * 3];
    for (int y = h - 1; y >= 0; y--) {
        int gy = y >> 2;
        for (int x = 0; x < w; x++) {
            u16 c = rgb8(18, 22, 30);
            int idx = gy * HEAT_W + (x >> 2);
            if (idx < HEAT_W * HEAT_H && heat_valid[idx]) c = blend555(c, heat_grid[idx], 3, 4);
            if (wall_get(x, y)) c = COL_WHITE;
            line[x * 3 + 0] = (u8)(((c >> 10) & 31) << 3);
            line[x * 3 + 1] = (u8)(((c >> 5) & 31) << 3);
            line[x * 3 + 2] = (u8)((c & 31) << 3);
        }
        fwrite(line, 1, row_bytes, f);
    }
    fclose(f);
    play_click(1200, 5);
    show_toast("Saved /wifi_heatmap.bmp!");
}

static void export_csv(void) {
    if (!fat_ok) { show_toast("No SD card / FAT detected"); return; }
    FILE *f = fopen("/wifi_scan.csv", "w");
    if (f) {
        fprintf(f, "SSID,BSSID,Channel,SignalPct,EstDBm,Security,Vendor\n");
        for (int i = 0; i < num_aps; i++) {
            fprintf(f, "\"%s\",%02X:%02X:%02X:%02X:%02X:%02X,%d,%d,%d,%s,%s\n",
                aps[i].ssid, aps[i].bssid[0], aps[i].bssid[1], aps[i].bssid[2],
                aps[i].bssid[3], aps[i].bssid[4], aps[i].bssid[5],
                aps[i].channel, aps[i].pct, rssi_to_dbm_est(aps[i].raw_rssi),
                (aps[i].flags & WFLAG_APDATA_NINTENDO_TAG) ? "NDS" : Wifi_ApSecurityTypeString(aps[i].sec),
                lookup_vendor(aps[i].bssid));
        }
        fclose(f);
    }
    FILE *fs = fopen("/wifi_samples.csv", "w");
    if (fs) {
        fprintf(fs, "Index,X,Y,TargetPct,NumFingerprintAPs\n");
        for (int i = 0; i < num_samples; i++)
            fprintf(fs, "%d,%d,%d,%d,%d\n", i, samples[i].x, samples[i].y, samples[i].target_pct, samples[i].fp_count);
        fclose(fs);
    }
    play_click(1200, 5);
    show_toast("Exported CSV files to SD root!");
}

// ---------- Rendering ----------
static void draw_live_status_bar(u16 *buf) {
    gfx_rect(buf, 0, 0, SCREEN_W, 18, COL_PANEL);
    gfx_rect(buf, 0, 18, SCREEN_W, 1, COL_BORDER);

    // Pulsing live hardware heartbeat indicator!
    bool pulse = ((frame_cnt >> 4) & 1) != 0;
    if (demo_mode) {
        gfx_rect(buf, 4, 3, 52, 12, COL_ORANGE);
        gfx_text(buf, 8, 5, "DEMO!", COL_BLACK);
    } else if (wifi_ok) {
        gfx_circle_fill(buf, 10, 9, 3, pulse ? COL_GREEN : rgb8(20, 110, 70));
        gfx_text(buf, 17, 5, "LIVE", COL_GREEN);
    } else {
        gfx_circle_fill(buf, 10, 9, 3, COL_RED);
        gfx_text(buf, 17, 5, "WIFI ERR", COL_RED);
    }

    // Live hardware RX packet counter & AP count so user KNOWS it's working!
    gfx_printf(buf, 70, 5, COL_MUTED, "RX:%lu", (unsigned long)(hw_rx_pkts % 100000));
    gfx_printf(buf, 140, 5, num_aps > 0 ? COL_ACCENT : COL_YELLOW, "%2d APs", num_aps);
    gfx_printf(buf, 192, 5, pct_to_color(target_pct), "SIG:%3d%%", target_pct);
}

static void draw_top_wifi(void) {
    gfx_clear(fb.top, COL_BG);
    draw_live_status_bar(fb.top);

    // Channel congestion graph
    int gx = 18, gy = 26, gw = 228, gh = 110;
    gfx_rect(fb.top, gx, gy, gw, gh, COL_PANEL);
    gfx_box(fb.top, gx, gy, gw, gh, COL_BORDER);
    gfx_text(fb.top, gx + 4, gy + 3, "2.4GHz CHANNELS (1-13)", COL_MUTED);

    for (int p = 25; p <= 75; p += 25) {
        int y = gy + gh - (p * gh) / 100;
        for (int x = gx + 1; x < gx + gw - 1; x += 4) gfx_px(fb.top, x, y, COL_PANEL2);
    }
    for (int ch = 1; ch <= 13; ch++) {
        int cx = gx + (ch * gw) / 14;
        gfx_line(fb.top, cx, gy + gh, cx, gy + gh + 3, COL_BORDER);
        if (ch == 1 || ch == 6 || ch == 11 || (ch & 1)) {
            gfx_printf(fb.top, cx - (ch >= 10 ? 5 : 2), gy + gh + 5,
                (ch == 1 || ch == 6 || ch == 11) ? COL_ACCENT : COL_MUTED, "%d", ch);
        }
    }

    if (num_aps == 0) {
        gfx_text(fb.top, 38, 66, wifi_ok ? "Listening for 2.4GHz beacons..." : "WiFi radio failed to start!", COL_YELLOW);
        gfx_printf(fb.top, 38, 82, COL_MUTED, "ARM7 heartbeat: %lu  RX: %lu",
                   (unsigned long)hw_arm7_upd, (unsigned long)hw_rx_pkts);
        gfx_text(fb.top, 38, 98, "Note: 5GHz routers are invisible", COL_MUTED);
        gfx_text(fb.top, 38, 110, "on DS (2.4GHz only).", COL_MUTED);
    } else {
        int draw_n = num_aps > 8 ? 8 : num_aps;
        for (int i = draw_n - 1; i >= 0; i--) {
            int ch = aps[i].channel;
            if (ch < 1 || ch > 13) continue;
            int cx = gx + (ch * gw) / 14;
            int hw = (gw * 2) / 14;
            int ph = (aps[i].pct * (gh - 16)) / 100;
            bool is_tgt = has_target && (memcmp(aps[i].bssid, target_bssid, 6) == 0);
            u16 col = is_tgt ? COL_WHITE : ap_curve_color(i);
            int px0 = -1, py0 = -1;
            for (int dx = -hw; dx <= hw; dx++) {
                int px = cx + dx;
                if (px <= gx || px >= gx + gw - 1) continue;
                float u = (float)dx / (float)hw;
                float env = (1.0f - u * u); env *= env;
                int py = gy + gh - 1 - (int)(ph * env);
                for (int fy = py; fy < gy + gh - 1; fy += 2) gfx_px_blend(fb.top, px, fy, col, 1, 5);
                if (px0 >= 0) gfx_line(fb.top, px0, py0, px, py, col);
                px0 = px; py0 = py;
            }
            char tag[9];
            snprintf(tag, sizeof(tag), "%.8s", aps[i].ssid);
            int lx = cx - (int)strlen(tag) * 3;
            if (lx < gx + 2) lx = gx + 2;
            if (lx + (int)strlen(tag) * 6 > gx + gw - 2) lx = gx + gw - 2 - (int)strlen(tag) * 6;
            int ly = gy + gh - 10 - ph;
            if (ly < gy + 12) ly = gy + 12;
            gfx_text(fb.top, lx, ly, tag, col);
        }
    }

    // Guided footer card
    gfx_rect(fb.top, 0, 152, SCREEN_W, 40, COL_PANEL);
    gfx_rect(fb.top, 0, 152, SCREEN_W, 1, COL_BORDER);
    if (has_target) {
        gfx_printf(fb.top, 6, 157, COL_WHITE, "LOCKED: %.18s (Ch %d)", target_ssid, target_ch);
        gfx_printf(fb.top, 6, 169, COL_GREEN, "Signal: %d%% (~%d dBm) - Ready!", target_pct, rssi_to_dbm_est(target_raw));
        gfx_text(fb.top, 6, 181, "Next: Tap [2.MAP] below to map rooms!", COL_ACCENT);
    } else {
        gfx_text(fb.top, 6, 160, "STEP 1: Tap a Wi-Fi network below", COL_YELLOW);
        gfx_text(fb.top, 6, 174, toast_msg, COL_MUTED);
    }
}

static void draw_top_map(void) {
    gfx_clear(fb.top, COL_BG);
    draw_live_status_bar(fb.top);

    // Big live signal card
    gfx_rect(fb.top, 6, 23, 244, 48, COL_PANEL);
    gfx_box(fb.top, 6, 23, 244, 48, COL_BORDER);
    gfx_printf(fb.top, 12, 28, COL_MUTED, "MAPPING: %.24s", target_ssid);

    char big[10];
    snprintf(big, sizeof(big), "%3d%%", target_pct);
    gfx_text_s(fb.top, 12, 41, big, pct_to_color(target_pct), 2);

    // Signal progress bar
    gfx_rect(fb.top, 72, 43, 124, 14, COL_BG);
    int bw = (target_pct * 122) / 100;
    if (bw > 0) gfx_rect(fb.top, 73, 44, bw, 12, pct_to_color(target_pct));
    gfx_box(fb.top, 72, 43, 124, 14, COL_BORDER);
    gfx_printf(fb.top, 200, 46, COL_MUTED, "%ddBm", rssi_to_dbm_est(target_raw));

    // Sparkline
    int sx = 6, sy = 76, sw = 244, sh = 46;
    gfx_rect(fb.top, sx, sy, sw, sh, COL_PANEL);
    gfx_box(fb.top, sx, sy, sw, sh, COL_BORDER);
    gfx_text(fb.top, sx + 4, sy + 3, "LIVE SIGNAL HISTORY", COL_MUTED);
    int px0 = -1, py0 = -1;
    for (int i = 0; i < HIST_LEN; i++) {
        int v = rssi_hist[(hist_pos + i) % HIST_LEN];
        int px = sx + 2 + (i * (sw - 4)) / HIST_LEN;
        int py = sy + sh - 3 - (v * (sh - 14)) / 100;
        if (px0 >= 0) gfx_line(fb.top, px0, py0, px, py, pct_to_color(v));
        px0 = px; py0 = py;
    }

    // Clear guided instructions & stats box
    gfx_rect(fb.top, 6, 127, 244, 60, COL_PANEL);
    gfx_box(fb.top, 6, 127, 244, 60, COL_BORDER);

    if (num_samples == 0) {
        gfx_text(fb.top, 12, 133, "HOW TO MAP COVERAGE:", COL_ACCENT);
        gfx_text(fb.top, 12, 146, "1. (Optional) Tap WALL to draw rooms", COL_TEXT);
        gfx_text(fb.top, 12, 158, "2. Tap PIN, stand in a spot & tap map!", COL_GREEN);
        gfx_text(fb.top, 12, 170, "   Heatmap fills in automatically.", COL_MUTED);
    } else {
        int mn = 100, mx = 0, sum = 0;
        for (int i = 0; i < num_samples; i++) {
            int v = samples[i].target_pct;
            if (v < mn) mn = v; if (v > mx) mx = v; sum += v;
        }
        gfx_printf(fb.top, 12, 133, COL_WHITE, "PINS: %3d   MIN:%2d%%  AVG:%2d%%  MAX:%2d%%",
                   num_samples, mn, sum / num_samples, mx);
        if (show_loc && loc_valid) {
            gfx_printf(fb.top, 12, 147, COL_ACCENT, "YOU ARE AT: (%3d, %3d)  %2d%% match", loc_x, loc_y, loc_conf);
        } else {
            gfx_text(fb.top, 12, 147, "Tap LOC button to track your position", COL_MUTED);
        }
        if (best_room >= 0) {
            gfx_printf(fb.top, 12, 160, COL_GREEN, "EST ROOM: %-8s (%2d%% match)", rooms[best_room].name, best_room_conf);
        } else {
            gfx_text(fb.top, 12, 160, toast_msg, COL_YELLOW);
        }
        // Color scale bar
        gfx_text(fb.top, 12, 174, "WEAK", COL_MUTED);
        for (int i = 0; i < 120; i++) gfx_rect(fb.top, 42 + i, 175, 1, 6, pct_to_color((i * 100) / 120));
        gfx_text(fb.top, 166, 174, "STRONG", COL_MUTED);
    }
}

static void draw_top_find(void) {
    gfx_clear(fb.top, COL_BG);
    draw_live_status_bar(fb.top);

    gfx_rect(fb.top, 6, 23, 244, 52, COL_PANEL);
    gfx_box(fb.top, 6, 23, 244, 52, COL_BORDER);
    gfx_printf(fb.top, 12, 28, COL_WHITE, "TRACKING: %.24s", target_ssid);
    char big[10];
    snprintf(big, sizeof(big), "%3d%%", target_pct);
    gfx_text_s(fb.top, 12, 42, big, pct_to_color(target_pct), 3);

    const char *qual = target_pct >= 75 ? "EXCELLENT" :
                       target_pct >= 55 ? "GOOD" :
                       target_pct >= 35 ? "FAIR" :
                       target_pct >= 15 ? "WEAK" : "LOST";
    gfx_text_s(fb.top, 114, 44, qual, pct_to_color(target_pct), 2);
    gfx_printf(fb.top, 116, 62, COL_MUTED, "~%d dBm   Ch %d", rssi_to_dbm_est(target_raw), target_ch);

    // Big graph
    int gx = 6, gy = 80, gw = 244, gh = 74;
    gfx_rect(fb.top, gx, gy, gw, gh, COL_PANEL);
    gfx_box(fb.top, gx, gy, gw, gh, COL_BORDER);
    int px0 = -1, py0 = -1;
    for (int i = 0; i < HIST_LEN; i++) {
        int v = rssi_hist[(hist_pos + i) % HIST_LEN];
        int px = gx + 2 + (i * (gw - 4)) / HIST_LEN;
        int py = gy + gh - 3 - (v * (gh - 8)) / 100;
        for (int fy = py; fy < gy + gh - 1; fy += 2) gfx_px_blend(fb.top, px, fy, pct_to_color(v), 1, 5);
        if (px0 >= 0) gfx_line(fb.top, px0, py0, px, py, pct_to_color(v));
        px0 = px; py0 = py;
    }

    // Room detector card
    gfx_rect(fb.top, 6, 160, 244, 27, COL_PANEL);
    gfx_box(fb.top, 6, 160, 244, 27, best_room >= 0 ? COL_GREEN : COL_BORDER);
    if (best_room >= 0) {
        gfx_printf(fb.top, 12, 169, COL_GREEN, "CURRENT ROOM: %-8s (%d%% match)", rooms[best_room].name, best_room_conf);
    } else {
        gfx_text(fb.top, 12, 169, "ROOM AI: Tap LEARN below & tag rooms", COL_MUTED);
    }
}

// Bottom nav bar (big clear 4-tab bar)
static const UiBtn NAV_BTNS[4] = {
    {  2, 170, 61, 20, "1.WIFI"},
    { 65, 170, 61, 20, "2.MAP"},
    {128, 170, 61, 20, "3.FIND"},
    {191, 170, 63, 20, "4.SAVE"}
};

static void draw_nav_bar(void) {
    gfx_rect(fb.bot, 0, 168, SCREEN_W, 24, COL_PANEL);
    gfx_rect(fb.bot, 0, 168, SCREEN_W, 1, COL_BORDER);
    for (int i = 0; i < 4; i++) gfx_btn(fb.bot, &NAV_BTNS[i], (int)cur_tab == i, COL_ACCENT);
}

static const UiBtn WIFI_RESCAN_BTN = { 174, 2, 78, 17, "RESCAN" };
static const UiBtn WIFI_UP_BTN     = { 228, 24, 24, 64, "^" };
static const UiBtn WIFI_DN_BTN     = { 228, 94, 24, 64, "v" };

static void draw_bot_wifi(void) {
    gfx_clear(fb.bot, COL_BG);
    gfx_rect(fb.bot, 0, 0, SCREEN_W, 21, COL_PANEL);
    gfx_text(fb.bot, 6, 7, "TAP A NETWORK TO SELECT", COL_ACCENT);
    gfx_btn(fb.bot, &WIFI_RESCAN_BTN, false, COL_GREEN);
    gfx_rect(fb.bot, 0, 21, SCREEN_W, 1, COL_BORDER);

    int rows = 6;
    if (list_scroll > num_aps - rows) list_scroll = num_aps - rows;
    if (list_scroll < 0) list_scroll = 0;

    if (num_aps == 0) {
        gfx_rect(fb.bot, 10, 38, 236, 106, COL_PANEL);
        gfx_box(fb.bot, 10, 38, 236, 106, COL_BORDER);
        gfx_text(fb.bot, 22, 48, "Waiting for 2.4GHz networks...", COL_YELLOW);
        gfx_text(fb.bot, 22, 66, "- Make sure 3DS Wireless is ON", COL_TEXT);
        gfx_text(fb.bot, 22, 80, "- Only 2.4GHz WiFi is visible", COL_TEXT);
        gfx_text(fb.bot, 22, 94, "- Tap RESCAN above to retry", COL_ACCENT);
        gfx_text(fb.bot, 22, 114, "Want to test UI? Go to 4.SAVE", COL_MUTED);
        gfx_text(fb.bot, 22, 126, "or press SELECT for Demo Mode.", COL_MUTED);
    } else {
        for (int r = 0; r < rows; r++) {
            int idx = list_scroll + r;
            if (idx >= num_aps) break;
            int y = 24 + r * 23;
            bool is_tgt = has_target && (memcmp(aps[idx].bssid, target_bssid, 6) == 0);
            gfx_rect(fb.bot, 4, y, 220, 21, is_tgt ? COL_PANEL2 : ((r & 1) ? COL_BG : rgb8(20, 26, 36)));
            gfx_box(fb.bot, 4, y, 220, 21, is_tgt ? COL_ACCENT : COL_BORDER);

            gfx_printf(fb.bot, 8, y + 3, is_tgt ? COL_GREEN : COL_WHITE, "%c%.19s",
                       is_tgt ? '*' : ' ', aps[idx].ssid);
            const char *sec = (aps[idx].flags & WFLAG_APDATA_NINTENDO_TAG) ? "NDS" :
                              aps[idx].sec == AP_SECURITY_OPEN ? "OPEN" :
                              aps[idx].sec == AP_SECURITY_WEP  ? "WEP" : "WPA";
            gfx_printf(fb.bot, 14, y + 12, COL_MUTED, "Ch%-2d %s %s", aps[idx].channel, sec, lookup_vendor(aps[idx].bssid));

            // Clear right-side signal bar + %
            int bw = (aps[idx].pct * 38) / 100;
            gfx_rect(fb.bot, 178, y + 3, 40, 6, COL_BG);
            if (bw > 0) gfx_rect(fb.bot, 179, y + 4, bw, 4, pct_to_color(aps[idx].pct));
            gfx_printf(fb.bot, 184, y + 12, pct_to_color(aps[idx].pct), "%3d%%", aps[idx].pct);
        }
        gfx_btn(fb.bot, &WIFI_UP_BTN, list_scroll > 0, COL_ACCENT);
        gfx_btn(fb.bot, &WIFI_DN_BTN, list_scroll + rows < num_aps, COL_ACCENT);
    }

    draw_nav_bar();
}

// Spacious 5-button Map toolbar
static const UiBtn MAP_BTNS[5] = {
    {  2, 2, 48, 18, "PIN"},
    { 52, 2, 50, 18, "WALK"},
    {104, 2, 52, 18, "WALL"},
    {158, 2, 46, 18, "LOC"},
    {206, 2, 48, 18, "UNDO"}
};

static void draw_bot_map(void) {
    recompute_heatmap();
    gfx_clear(fb.bot, COL_BG);

    gfx_rect(fb.bot, 0, 0, SCREEN_W, 22, COL_PANEL);
    gfx_btn(fb.bot, &MAP_BTNS[0], cur_tool == TOOL_PIN,  COL_GREEN);
    gfx_btn(fb.bot, &MAP_BTNS[1], cur_tool == TOOL_WALK, walking ? COL_RED : COL_YELLOW);
    UiBtn wb = MAP_BTNS[2];
    wb.label = (cur_tool == TOOL_ERASE) ? "ERASE" : "WALL";
    gfx_btn(fb.bot, &wb, cur_tool == TOOL_WALL || cur_tool == TOOL_ERASE, cur_tool == TOOL_ERASE ? COL_ORANGE : COL_WHITE);
    gfx_btn(fb.bot, &MAP_BTNS[3], show_loc, COL_ACCENT);
    gfx_btn(fb.bot, &MAP_BTNS[4], false, COL_RED);

    // Subtle grid
    for (int y = 0; y < MAP_H; y += 16)
        for (int x = 0; x < MAP_W; x += 8)
            gfx_px(fb.bot, MAP_X + x, MAP_Y + y, COL_PANEL);

    // Heatmap overlay
    if (show_heat && num_samples > 0) {
        for (int gy = 0; gy < HEAT_H; gy++) {
            for (int gx = 0; gx < HEAT_W; gx++) {
                int idx = gy * HEAT_W + gx;
                if (!heat_valid[idx]) continue;
                u16 c = heat_grid[idx];
                int bx = MAP_X + gx * 4, by = MAP_Y + gy * 4;
                for (int dy = 0; dy < 4 && (gy * 4 + dy) < MAP_H; dy++)
                    for (int dx = 0; dx < 4; dx++)
                        gfx_px_blend(fb.bot, bx + dx, by + dy, c, 2, 3);
            }
        }
    }

    // Sketched walls
    for (int y = 0; y < MAP_H; y++) {
        u8 *row = &walls[y * (MAP_W / 8)];
        for (int xb = 0; xb < MAP_W / 8; xb++) {
            u8 b = row[xb];
            if (!b) continue;
            for (int k = 0; k < 8; k++)
                if (b & (1 << k)) gfx_px(fb.bot, MAP_X + xb * 8 + k, MAP_Y + y, COL_WHITE);
        }
    }

    // Logged sample pins
    for (int i = 0; i < num_samples; i++) {
        int sx = MAP_X + samples[i].x, sy = MAP_Y + samples[i].y;
        gfx_circle_fill(fb.bot, sx, sy, 2, COL_BLACK);
        gfx_px(fb.bot, sx, sy, pct_to_color(samples[i].target_pct));
    }

    // Tap confirmation ripple animation!
    if (ripple_timer > 0) {
        int rad = (19 - ripple_timer);
        int cx = MAP_X + ripple_x, cy = MAP_Y + ripple_y;
        gfx_box(fb.bot, cx - rad, cy - rad, rad * 2 + 1, rad * 2 + 1, COL_WHITE);
        ripple_timer--;
    }

    // Walk start marker
    if (walking) {
        gfx_circle_fill(fb.bot, MAP_X + walk_x0, MAP_Y + walk_y0, 4, COL_YELLOW);
    }

    // Fingerprinted position crosshair
    if (show_loc && loc_valid) {
        int lx = MAP_X + loc_x, ly = MAP_Y + loc_y;
        int p = 6 + ((frame_cnt >> 3) & 3);
        gfx_line(fb.bot, lx - p, ly, lx + p, ly, COL_ACCENT);
        gfx_line(fb.bot, lx, ly - p, lx, ly + p, COL_ACCENT);
        gfx_circle_fill(fb.bot, lx, ly, 2, COL_WHITE);
    }

    // Bottom helper strip
    gfx_rect(fb.bot, 0, 152, SCREEN_W, 16, walking ? COL_ORANGE : COL_PANEL);
    if (walking) {
        gfx_printf(fb.bot, 6, 156, COL_BLACK, "WALKING (%d pts) - TAP WHERE YOU STOP!", walk_count);
    } else {
        const char *tip =
            cur_tool == TOOL_PIN   ? "TAP ANYWHERE to pin live WiFi signal!" :
            cur_tool == TOOL_WALK  ? "Tap START, walk straight, tap END!" :
            cur_tool == TOOL_WALL  ? "Draw walls (tap WALL again to erase)" :
                                     "Drag to erase walls (X:Clear walls)";
        gfx_text(fb.bot, 6, 156, tip, COL_YELLOW);
    }

    draw_nav_bar();
}

static const UiBtn FIND_BEEP_BTN = { 6, 76, 120, 22, "GEIGER: OFF" };
static const UiBtn FIND_REC_BTN  = { 130, 76, 120, 22, "LEARN ROOM: OFF" };
static const UiBtn ROOM_BTNS[NUM_ROOMS] = {
    {  6, 114, 78, 22, "Living"},
    { 89, 114, 78, 22, "Office"},
    {172, 114, 78, 22, "Kitchen"},
    {  6, 140, 78, 22, "Bedroom"},
    { 89, 140, 78, 22, "Hall"},
    {172, 140, 78, 22, "Bath"}
};

static void draw_bot_find(void) {
    gfx_clear(fb.bot, COL_BG);

    gfx_rect(fb.bot, 6, 4, 244, 66, COL_PANEL);
    gfx_box(fb.bot, 6, 4, 244, 66, COL_BORDER);
    gfx_printf(fb.bot, 12, 10, COL_ACCENT, "AP:     %.26s", target_ssid);
    gfx_printf(fb.bot, 12, 24, COL_TEXT,   "MAC:    %02X:%02X:%02X:%02X:%02X:%02X",
               target_bssid[0], target_bssid[1], target_bssid[2],
               target_bssid[3], target_bssid[4], target_bssid[5]);
    gfx_printf(fb.bot, 12, 38, COL_TEXT,   "VENDOR: %s  (Ch %d)", lookup_vendor(target_bssid), target_ch);
    gfx_printf(fb.bot, 12, 52, COL_MUTED,  "RX: %lu pkts | %d visible APs", (unsigned long)hw_rx_pkts, num_aps);

    UiBtn b1 = FIND_BEEP_BTN; b1.label = beep_enabled ? "GEIGER: ON" : "GEIGER: OFF";
    gfx_btn(fb.bot, &b1, beep_enabled, COL_GREEN);

    UiBtn b2 = FIND_REC_BTN; b2.label = room_rec_mode ? "LEARN: TAP ROOM!" : "LEARN ROOM: OFF";
    gfx_btn(fb.bot, &b2, room_rec_mode, COL_ORANGE);

    gfx_text(fb.bot, 8, 103, room_rec_mode ? "Stand in a room & tap its button:" : "Room Fingerprints (match %):",
             room_rec_mode ? COL_ORANGE : COL_MUTED);

    for (int r = 0; r < NUM_ROOMS; r++) {
        bool is_best = (!room_rec_mode && r == best_room && best_room_conf > 0);
        char lbl[16];
        if (room_rec_mode) snprintf(lbl, sizeof(lbl), "%s(%d)", rooms[r].name, rooms[r].num_snaps);
        else if (rooms[r].num_snaps > 0) snprintf(lbl, sizeof(lbl), "%.5s %d%%", rooms[r].name, room_scores[r]);
        else snprintf(lbl, sizeof(lbl), "%s --", rooms[r].name);
        UiBtn rb = ROOM_BTNS[r]; rb.label = lbl;
        gfx_btn(fb.bot, &rb, is_best, room_rec_mode ? COL_ORANGE : COL_GREEN);
    }

    draw_nav_bar();
}

static const UiBtn SAVE_BTNS[6] = {
    { 12,  28, 232, 20, "SAVE MAP + ROOMS (/wifi_map.dat)" },
    { 12,  52, 232, 20, "LOAD SAVED MAP (/wifi_map.dat)" },
    { 12,  76, 232, 20, "EXPORT HEATMAP IMAGE (.bmp)" },
    { 12, 100, 232, 20, "EXPORT WIFI + SAMPLES (.csv)" },
    { 12, 124, 112, 20, "DEMO MODE: OFF" },
    {132, 124, 112, 20, "CLEAR ALL DATA" }
};

static void draw_bot_save(void) {
    gfx_clear(fb.bot, COL_BG);
    gfx_rect(fb.bot, 0, 0, SCREEN_W, 22, COL_PANEL);
    gfx_printf(fb.bot, 8, 7, fat_ok ? COL_GREEN : COL_ORANGE,
               "SD CARD: %s  |  PINS: %d", fat_ok ? "READY" : "NOT FOUND", num_samples);

    for (int i = 0; i < 6; i++) {
        UiBtn b = SAVE_BTNS[i];
        bool act = false;
        u16 acc = COL_ACCENT;
        if (i == 4) { b.label = demo_mode ? "DEMO MODE: ON" : "DEMO MODE: OFF"; act = demo_mode; acc = COL_ORANGE; }
        else if (i == 5) { acc = COL_RED; }
        gfx_btn(fb.bot, &b, act, acc);
    }

    gfx_text(fb.bot, 12, 152, toast_msg, COL_YELLOW);
    draw_nav_bar();
}

// ---------- Input & Audio ----------
static int prev_tx = -1, prev_ty = -1;
static u32 next_beep_frame = 0;

static void update_audio(void) {
    if (sfx_timer > 0) {
        sfx_timer--;
        if (sfx_timer == 0) {
            for (int c = 8; c < 16; c++) soundKill(c);
        }
        return;
    }
    if (!beep_enabled || target_pct == 0) return;
    if (frame_cnt >= next_beep_frame) {
        u32 iv = 58 - (target_pct * 50) / 100;
        if (iv < 6) iv = 6;
        next_beep_frame = frame_cnt + iv;
        play_click((u16)(420 + target_pct * 14), 3);
    }
}

static void handle_input(void) {
    scanKeys();
    u32 down = keysDown();
    u32 held = keysHeld();
    touchPosition tp;
    touchRead(&tp);

    if (down & KEY_SELECT) {
        demo_mode = !demo_mode;
        show_toast(demo_mode ? "Demo Mode ON (simulated APs)" : "Live 2.4GHz WiFi Mode!");
    }
    if (cur_tab == TAB_WIFI) {
        if (down & KEY_UP) list_scroll--;
        if (down & KEY_DOWN) list_scroll++;
    }
    if ((down & KEY_X) && cur_tab == TAB_MAP) {
        memset(walls, 0, sizeof(walls));
        show_toast("Cleared walls");
    }

    if (walking && (frame_cnt - last_walk_frame >= 18) && walk_count < MAX_WALK_PTS) {
        last_walk_frame = frame_cnt;
        MapSample *s = &walk_buf[walk_count++];
        s->target_pct = target_pct;
        capture_fingerprint(s->fp, &s->fp_count);
    }

    if (down & KEY_TOUCH) {
        for (int i = 0; i < 4; i++) {
            if (btn_hit(&NAV_BTNS[i], tp.px, tp.py)) {
                cur_tab = (UiTab)i; walking = false;
                play_click(750, 2);
                return;
            }
        }

        if (cur_tab == TAB_WIFI) {
            if (btn_hit(&WIFI_RESCAN_BTN, tp.px, tp.py)) { restart_wifi_scan(); play_click(900, 3); return; }
            if (btn_hit(&WIFI_UP_BTN, tp.px, tp.py)) { list_scroll--; return; }
            if (btn_hit(&WIFI_DN_BTN, tp.px, tp.py)) { list_scroll++; return; }
            if (tp.px < 226 && tp.py >= 24 && tp.py < 162) {
                int row = (tp.py - 24) / 23;
                int idx = list_scroll + row;
                if (idx >= 0 && idx < num_aps) {
                    memcpy(target_bssid, aps[idx].bssid, 6);
                    snprintf(target_ssid, sizeof(target_ssid), "%s", aps[idx].ssid);
                    target_ch = aps[idx].channel;
                    has_target = true;
                    memset(rssi_hist, aps[idx].pct, sizeof(rssi_hist));
                    play_click(1000, 3);
                    show_toast("Locked AP! Tap [2.MAP] to map!");
                }
            }
        } else if (cur_tab == TAB_MAP) {
            if (btn_hit(&MAP_BTNS[0], tp.px, tp.py)) { cur_tool = TOOL_PIN; walking = false; return; }
            if (btn_hit(&MAP_BTNS[1], tp.px, tp.py)) { cur_tool = TOOL_WALK; walking = false; return; }
            if (btn_hit(&MAP_BTNS[2], tp.px, tp.py)) {
                cur_tool = (cur_tool == TOOL_WALL) ? TOOL_ERASE : TOOL_WALL;
                walking = false;
                return;
            }
            if (btn_hit(&MAP_BTNS[3], tp.px, tp.py)) { show_loc = !show_loc; return; }
            if (btn_hit(&MAP_BTNS[4], tp.px, tp.py)) {
                if (num_samples > 0) { num_samples--; heat_dirty = true; show_toast("Removed last pin"); }
                return;
            }

            if (tp.py >= MAP_Y && tp.py < MAP_Y + MAP_H) {
                int mx = tp.px - MAP_X, my = tp.py - MAP_Y;
                if (cur_tool == TOOL_PIN) {
                    add_sample(mx, my);
                    char msg[44];
                    snprintf(msg, sizeof(msg), "Pinned %d%% (#%d) at (%d,%d)", target_pct, num_samples, mx, my);
                    show_toast(msg);
                } else if (cur_tool == TOOL_WALK) {
                    if (!walking) {
                        walking = true; walk_x0 = mx; walk_y0 = my; walk_count = 0; last_walk_frame = frame_cnt;
                        walk_buf[0].target_pct = target_pct;
                        capture_fingerprint(walk_buf[0].fp, &walk_buf[0].fp_count);
                        walk_count = 1;
                        play_click(850, 3);
                    } else {
                        if (walk_count < MAX_WALK_PTS) {
                            walk_buf[walk_count].target_pct = target_pct;
                            capture_fingerprint(walk_buf[walk_count].fp, &walk_buf[walk_count].fp_count);
                            walk_count++;
                        }
                        int added = 0;
                        for (int i = 0; i < walk_count && num_samples < MAX_SAMPLES; i++) {
                            float t = walk_count > 1 ? (float)i / (float)(walk_count - 1) : 1.0f;
                            MapSample *d = &samples[num_samples++];
                            *d = walk_buf[i];
                            d->x = (u8)(walk_x0 + (int)((mx - walk_x0) * t + 0.5f));
                            d->y = (u8)(walk_y0 + (int)((my - walk_y0) * t + 0.5f));
                            added++;
                        }
                        walking = false; heat_dirty = true;
                        play_click(1200, 4);
                        char msg[44]; snprintf(msg, sizeof(msg), "Walk added %d pins!", added);
                        show_toast(msg);
                    }
                } else {
                    wall_brush(mx, my, cur_tool == TOOL_WALL ? 1 : 5, cur_tool == TOOL_WALL);
                    prev_tx = mx; prev_ty = my;
                }
            }
        } else if (cur_tab == TAB_FIND) {
            if (btn_hit(&FIND_BEEP_BTN, tp.px, tp.py)) {
                beep_enabled = !beep_enabled;
                if (!beep_enabled) { for (int c = 8; c < 16; c++) soundKill(c); }
                return;
            }
            if (btn_hit(&FIND_REC_BTN, tp.px, tp.py)) { room_rec_mode = !room_rec_mode; return; }
            for (int r = 0; r < NUM_ROOMS; r++) {
                if (btn_hit(&ROOM_BTNS[r], tp.px, tp.py) && room_rec_mode) {
                    int slot = rooms[r].num_snaps < ROOM_SNAPS ? rooms[r].num_snaps++ : (ROOM_SNAPS - 1);
                    capture_fingerprint(rooms[r].snaps[slot].fp, &rooms[r].snaps[slot].count);
                    play_click(1050, 4);
                    char msg[44]; snprintf(msg, sizeof(msg), "Learned %s (%d/4)!", rooms[r].name, rooms[r].num_snaps);
                    show_toast(msg);
                }
            }
        } else if (cur_tab == TAB_SAVE) {
            if (btn_hit(&SAVE_BTNS[0], tp.px, tp.py)) save_map_dat();
            else if (btn_hit(&SAVE_BTNS[1], tp.px, tp.py)) load_map_dat();
            else if (btn_hit(&SAVE_BTNS[2], tp.px, tp.py)) export_heatmap_bmp();
            else if (btn_hit(&SAVE_BTNS[3], tp.px, tp.py)) export_csv();
            else if (btn_hit(&SAVE_BTNS[4], tp.px, tp.py)) {
                demo_mode = !demo_mode;
                show_toast(demo_mode ? "Demo Mode ON" : "Live WiFi Mode ON");
            } else if (btn_hit(&SAVE_BTNS[5], tp.px, tp.py)) {
                memset(walls, 0, sizeof(walls)); num_samples = 0; heat_dirty = true;
                for (int r = 0; r < NUM_ROOMS; r++) rooms[r].num_snaps = 0;
                show_toast("Cleared all map & room data");
            }
        }
    } else if ((held & KEY_TOUCH) && cur_tab == TAB_MAP && (cur_tool == TOOL_WALL || cur_tool == TOOL_ERASE)) {
        if (tp.py >= MAP_Y && tp.py < MAP_Y + MAP_H) {
            int mx = tp.px - MAP_X, my = tp.py - MAP_Y;
            if (prev_tx >= 0) wall_line(prev_tx, prev_ty, mx, my, cur_tool == TOOL_WALL ? 1 : 5, cur_tool == TOOL_WALL);
            prev_tx = mx; prev_ty = my;
        }
    } else {
        prev_tx = -1; prev_ty = -1;
    }
}

int main(void) {
    gfx_init(&fb);
    soundEnable();
    fat_ok = fatInitDefault();

    gfx_clear(fb.top, COL_BG);
    gfx_clear(fb.bot, COL_BG);
    gfx_text_s(fb.top, 24, 64, "WIFI HEATMAP DS", COL_ACCENT, 2);
    gfx_text(fb.top, 38, 96, "Booting 2.4GHz ARM7 radio...", COL_TEXT);
    gfx_present(&fb);

    wifi_ok = Wifi_InitDefault(INIT_ONLY);
    if (wifi_ok) {
        // Wait for ARM7 WiFi core to finish mode init before scanning!
        for (int i = 0; i < 120 && !Wifi_LibraryModeReady(); i++) {
            cothread_yield_irq(IRQ_VBLANK);
        }
        Wifi_ScanModeFilter(WSCAN_LIST_ALL);
        show_toast("Live 2.4GHz scan active!");
    } else {
        show_toast("WiFi failed! Check 3DS wireless switch");
    }

    while (1) {
        frame_cnt++;
        if (toast_timer > 0) toast_timer--;

        handle_input();
        update_wifi_scan();
        if ((frame_cnt % 15) == 0) update_localization();
        update_audio();

        if (cur_tab == TAB_WIFI) { draw_top_wifi(); draw_bot_wifi(); }
        else if (cur_tab == TAB_MAP) { draw_top_map(); draw_bot_map(); }
        else if (cur_tab == TAB_FIND) { draw_top_find(); draw_bot_find(); }
        else { draw_top_map(); draw_bot_save(); }

        // Use cothread_yield_irq so BlocksDS DSWiFi threads run cleanly every frame!
        DC_FlushRange(fb.top, sizeof(fb.top));
        DC_FlushRange(fb.bot, sizeof(fb.bot));
        cothread_yield_irq(IRQ_VBLANK);
        dmaCopy(fb.top, fb.vram_top, sizeof(fb.top));
        dmaCopy(fb.bot, fb.vram_bot, sizeof(fb.bot));
    }
    return 0;
}
