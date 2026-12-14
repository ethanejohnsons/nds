#!/usr/bin/env python3
"""Compact & quantize Karpathy's stories15M.bin (15M Llama-2) to Q4_0 (group-32) for Nintendo DS streaming."""
import struct
import numpy as np
from pathlib import Path

ROOT = Path("/home/ethan/.gemini/antigravity/scratch/nds-toolkit")
IN_MODEL = ROOT / "scripts" / "stories15M.bin"
IN_TOK   = ROOT / "scripts" / "tokenizer32k.bin"
OUT_BIN  = ROOT / "dist" / "stories15m_q4.bin"

GROUP_SIZE = 32
MAGIC = 0x344C5344  # "DSL4"

def quantize_q4_0(mat_f32: np.ndarray) -> bytes:
    """Quantize [rows, cols] (cols % 32 == 0) into packed group-32 blocks:
    Each block (20 bytes): float32 scale (4B) + 16 packed bytes (32 signed int4 nibbles in [-7..7], stored +8 as 1..15).
    """
    rows, cols = mat_f32.shape
    assert cols % GROUP_SIZE == 0
    g = mat_f32.reshape(rows, cols // GROUP_SIZE, GROUP_SIZE)
    max_abs = np.max(np.abs(g), axis=2)
    scales = np.where(max_abs > 1e-12, max_abs / 7.0, 1.0).astype(np.float32)
    q = np.clip(np.round(g / scales[:, :, None]), -7, 7).astype(np.int8) + 8  # range 1..15
    q = q.astype(np.uint8)
    # Pack pairs: low nibble = even index, high nibble = odd index
    packed = (q[:, :, 0::2] | (q[:, :, 1::2] << 4))  # [rows, ng, 16] uint8

    # Interleave per block: [scale (4 bytes), packed (16 bytes)] -> 20 bytes per block
    ng = cols // GROUP_SIZE
    sc_bytes = scales.view(np.uint8).reshape(rows, ng, 4)
    interleaved = np.concatenate([sc_bytes, packed], axis=2)  # [rows, ng, 20]
    return interleaved.tobytes()

def main():
    raw = IN_MODEL.read_bytes()
    dim, hdim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack("<7i", raw[:28])
    shared = vocab_raw > 0
    orig_vocab = abs(vocab_raw)
    assert shared and dim == 288 and hdim == 768 and n_layers == 6 and orig_vocab == 32000

    floats = np.frombuffer(raw, dtype=np.float32, offset=28)
    pos = 0
    def take(shape):
        nonlocal pos
        n = int(np.prod(shape))
        arr = floats[pos:pos + n].reshape(shape)
        pos += n
        return arr

    token_emb = take((orig_vocab, dim))
    rms_att   = take((n_layers, dim))
    wq        = take((n_layers, dim, dim))
    wk        = take((n_layers, dim, dim))
    wv        = take((n_layers, dim, dim))
    wo        = take((n_layers, dim, dim))
    rms_ffn   = take((n_layers, dim))
    w1        = take((n_layers, hdim, dim))
    w2        = take((n_layers, dim, hdim))
    w3        = take((n_layers, hdim, dim))
    rms_final = take((dim,))

    # Load 32k tokenizer
    traw = IN_TOK.read_bytes()
    max_tok_len = struct.unpack("<i", traw[:4])[0]
    tp = 4
    tok_scores = []
    tok_bytes = []
    for _ in range(orig_vocab):
        sc, ln = struct.unpack("<fi", traw[tp:tp+8]); tp += 8
        s = traw[tp:tp+ln]; tp += ln
        tok_scores.append(sc)
        tok_bytes.append(s)

    # Identify all trained tokens (norm < 0.785) + special + single printable ASCII + <0x0A>
    norms = np.linalg.norm(token_emb, axis=1)
    keep = []
    for i in range(orig_vocab):
        s = tok_bytes[i]
        is_special = (i <= 2) or (s == b"<0x0A>")
        is_single_ascii = (len(s) == 1 and 32 <= s[0] <= 126)
        if is_special or is_single_ascii or norms[i] < 0.785:
            keep.append(i)
    keep = np.array(keep, dtype=np.int32)
    new_vocab = len(keep)
    print(f"Compacted vocab: {orig_vocab} -> {new_vocab} active trained tokens ({100*new_vocab/orig_vocab:.1f}%)")
    assert keep[0] == 0 and keep[1] == 1 and keep[2] == 2

    # Build compact tokenizer section:
    # uint32 pool_bytes, then float32 scores[new_vocab], uint32 offsets[new_vocab], uint8 lengths[new_vocab] (+pad4), char pool[pool_bytes]
    pool_parts = []
    offsets = []
    lengths = []
    scores_kept = []
    off = 0
    for idx in keep:
        b = tok_bytes[idx]
        scores_kept.append(tok_scores[idx])
        offsets.append(off)
        lengths.append(len(b))
        pool_parts.append(b + b"\x00")
        off += len(b) + 1
    pool_blob = b"".join(pool_parts)
    pool_pad = (4 - (len(pool_blob) & 3)) & 3
    pool_blob += b"\x00" * pool_pad

    len_bytes = np.array(lengths, dtype=np.uint8).tobytes()
    len_pad = (4 - (len(len_bytes) & 3)) & 3
    len_bytes += b"\x00" * len_pad

    tok_section = (
        struct.pack("<I", len(pool_blob))
        + np.array(scores_kept, dtype=np.float32).tobytes()
        + np.array(offsets, dtype=np.uint32).tobytes()
        + len_bytes
        + pool_blob
    )

    # Quantize layers & compacted embedding table
    print("Quantizing 6 transformer layers to Q4_0 (group-32)...")
    layer_blobs = []
    for l in range(n_layers):
        lb = (
            quantize_q4_0(wq[l])
            + quantize_q4_0(wk[l])
            + quantize_q4_0(wv[l])
            + quantize_q4_0(wo[l])
            + quantize_q4_0(w1[l])
            + quantize_q4_0(w2[l])
            + quantize_q4_0(w3[l])
        )
        layer_blobs.append(lb)
    layer_bytes = len(layer_blobs[0])
    print(f"Per-layer Q4_0 size: {layer_bytes:,} bytes ({layer_bytes/1024:.1f} KB)")

    print("Quantizing compacted embedding/output table to Q4_0...")
    emb_kept = token_emb[keep]
    emb_blob = quantize_q4_0(emb_kept)
    print(f"Embedding/wcls Q4_0 size: {len(emb_blob):,} bytes ({len(emb_blob)/1024/1024:.2f} MB)")

    # File Layout:
    # Header (64 bytes):
    #   magic, dim, hdim, n_layers, n_heads, n_kv_heads, vocab, seq_len,
    #   group_size, layer_bytes, off_tok, off_rms, off_layers, off_emb, reserved[2]
    hdr_size = 64
    off_tok = hdr_size
    off_rms = off_tok + len(tok_section)
    rms_blob = rms_att.astype(np.float32).tobytes() + rms_ffn.astype(np.float32).tobytes() + rms_final.astype(np.float32).tobytes()
    off_layers = off_rms + len(rms_blob)
    off_emb = off_layers + layer_bytes * n_layers

    header = struct.pack(
        "<16I",
        MAGIC, dim, hdim, n_layers, n_heads, n_kv_heads, new_vocab, seq_len,
        GROUP_SIZE, layer_bytes, off_tok, off_rms, off_layers, off_emb, 0, 0
    )

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        f.write(header)
        f.write(tok_section)
        f.write(rms_blob)
        for lb in layer_blobs:
            f.write(lb)
        f.write(emb_blob)

    total_sz = OUT_BIN.stat().st_size
    print(f"Wrote {OUT_BIN}: {total_sz:,} bytes ({total_sz/1024/1024:.2f} MB)")
    print(f"  tok_section: {len(tok_section)/1024:.1f} KB")
    print(f"  rms_blob:    {len(rms_blob)/1024:.1f} KB")
    print(f"  6 layers:    {6*layer_bytes/1024/1024:.2f} MB")
    print(f"  emb/wcls:    {len(emb_blob)/1024/1024:.2f} MB")

if __name__ == "__main__":
    main()
