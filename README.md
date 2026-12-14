# Nintendo DS Custom Homebrew & Embedded AI Toolkit

A collection of custom Nintendo DS homebrew `.nds` ROMs built in C with **BlocksDS** for standard DS / DS Lite / DSi / 3DS flashcarts (tested on R4 + YSMenu within the original 4 MB RAM / 67 MHz ARM9 constraints).

## Ready-to-Flash ROMs (`dist/`)
Copy the files in `dist/` onto your R4 microSD card (e.g. `/roms/NDS/Custom Homebrew/`):

| File | Size | Description |
| :--- | :--- | :--- |
| **`dist/wifi_mapper.nds`** | 289 KB | **2.4 GHz Wi-Fi Analyzer, Floorplan Heatmap & Room Fingerprinter** |
| **`dist/ds_doodle_ai.nds`** | 326 KB | **Non-Blocking 60 FPS 16-Class Stylus Doodle Classifier** *(5-Conv VGG CNN, 95.56% val acc)* |
| **`dist/ds_llm_5m.nds`** | 3.2 MB | **5.37M Llama (`SimpleStories-5M`) — 100% In-RAM, Zero SD Streaming!** |
| **`dist/ds_tiny_llm.nds`** + **`dist/stories15m_q4.bin`** | 227 KB + 6.4 MB | **15M Llama (`stories15M`) — Layer-Streaming Q4_0 off R4 SD** *(2 layers pinned in RAM)* |

---

## 1. `wifi_mapper.nds` — Wi-Fi Analyzer, Floorplan Heatmap & Room Fingerprinter
Works passively on modern 2.4 GHz WPA2/WPA3 networks (no Wi-Fi connection/password required) and also detects Nintendo DS local wireless hosts (PictoChat / Download Play).
- **Live Hardware Status Bar:** Always shows `● LIVE`, live ARM7 `RX` packet count, detected AP count, and selected signal strength so you can immediately confirm the radio is receiving beacons.
- **`1.WIFI`:** Live Ch 1–13 channel overlap graph on the top screen; scrollable AP list on the bottom screen with `RESCAN`. Tap any network to lock it as your target.
- **`2.MAP`:** Defaults directly to **`PIN`** mode—tap your position to drop a signal pin (with ripple + click feedback) and paint an Inverse-Distance-Weighted (IDW) coverage heatmap. Includes **`WALK`** (walk-line sampling: tap start → walk → tap end), **`WALL`/`ERASE`** (sketch room walls with the stylus), and **`LOC`** (live k-NN Wi-Fi fingerprinting position crosshair).
- **`3.FIND`:** Big live signal meter + rolling sparkline, MAC OUI vendor lookup, **Geiger Beep** audio toggle, and 6-room **Wi-Fi Fingerprinter** (`LEARN ROOM` → tap room → turn `LEARN` off for live room recognition).
- **`4.SAVE`:** Save/load `/wifi_map.dat`, export `/wifi_heatmap.bmp`, export `/wifi_scan.csv` & `/wifi_samples.csv`, or toggle `DEMO MODE` (`SELECT`).

---

## 2. `ds_doodle_ai.nds` — Real-Time 16-Class Stylus Doodle AI
- **Model:** 109K-parameter **5-Conv VGG-style CNN** (`108.6 KB` quantized `int8`) trained on **96,000 augmented Google Quick, Draw! human sketches** (random flip, ±14° rotation, scale, shift, and stroke-thickness augmentation) — **95.56% quantized `int8` validation accuracy** across 8,000 unseen drawings.
- **60 FPS Non-Blocking Drawing:** Uses a cooperative time-sliced inference state machine (`doodle_cnn_start` / `doodle_cnn_step`) running tiny 3–6 ms slices per frame so the stylus canvas never freezes while the AI thinks.
- **Auto-Centered Preprocessing:** Matches Quick, Draw!'s exact 26×26 bounding-box fill + 3×3 anti-aliasing (shown live in the **"AI 28x28"** preview box).
- **16 Classes:** Cat, House, Tree, Car, Star, Sun, Fish, Apple, Clock, Umbrella, Airplane, Lightning, Flower, Smiley, Mug, Sword.
- Includes both **`MODE: FREE`** and **`MODE: GAME`** (20-second Quick, Draw! challenge with score/streak/SFX), plus `SAVE BMP` (`/doodle_art.bmp`).

---

## 3. `ds_llm_5m.nds` — SimpleStories-5M Llama (100% In-RAM!)
- **Model:** [`SimpleStories/SimpleStories-5M`](https://huggingface.co/SimpleStories/SimpleStories-5M) (`5.37M` params, 6 layers, `dim=256`, `hidden=682`, 4Q/2KV GQA, 4,096 WordPiece vocab).
- **Packed into DS RAM:** Quantized to group-32 **`Q4_BF16`** (18 bytes per 32 weights = **2.948 MB total**) with an `int8` GQA KV cache and direct-VRAM rendering so the entire 5.37M model fits inside the Nintendo DS's 3.5 MB `ewram` region — **single standalone `.nds` ROM, zero SD streaming, zero external files**.
- Includes a full QWERTY stylus keyboard, 6 preset prompts, temperature selector, book-style WordPiece formatting & auto-capitalization, and SD story saving (`/ds_5m_stories.txt`).

---

## 4. `ds_tiny_llm.nds` + `stories15m_q4.bin` — 15M Llama (SD-Streaming)
- **Model:** Karpathy's [`stories15M`](https://huggingface.co/karpathy/tinyllamas) (`15M` params, 6 layers, `dim=288`, compacted from 32,000 to all 15,068 active trained tokens) quantized to group-32 `Q4_0` (**6.38 MB**).
- Pins the first 2 Transformer layers permanently in DS RAM and streams layers 2–5 + output head sequentially off your R4 SD card (keep `stories15m_q4.bin` alongside `ds_tiny_llm.nds` or at SD root `/`).

---

## Building from Source
All ROMs build cleanly with the official BlocksDS Docker image (`skylyrac/blocksds:slim-latest`):

```bash
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/work -w /work/rom1_wifi_mapper skylyrac/blocksds:slim-latest make
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/work -w /work/rom2_tiny_llm    skylyrac/blocksds:slim-latest make
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/work -w /work/rom3_doodle_ai   skylyrac/blocksds:slim-latest make
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/work -w /work/rom4_llm_5m      skylyrac/blocksds:slim-latest make
```

### Training & Quantization Scripts (`scripts/`)
- `scripts/fetch_quickdraw.py` + `scripts/train_doodle_v2.c` — Download 104K Quick, Draw! sketches and train/quantize the 5-Conv VGG CNN (`doodle_cnn_q8.bin`).
- `scripts/quantize_ss5m.py` — Quantize `SimpleStories-5M` safetensors + `tokenizer.json` to `ss5m_q4.bin` (`Q4_BF16`).
- `scripts/quantize_llm15m.py` — Compact & quantize `stories15M.bin` + `tokenizer.bin` to `stories15m_q4.bin` (`Q4_0`).
