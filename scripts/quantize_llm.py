#!/usr/bin/env python3
"""Quantize Karpathy's llama2.c stories260K.bin (fp32) to per-row int8 for Nintendo DS."""
import struct
import shutil
import numpy as np
from pathlib import Path

ROOT = Path("/home/ethan/.gemini/antigravity/scratch/nds-toolkit")
IN_MODEL = ROOT / "scripts" / "stories260K.bin"
IN_TOK   = ROOT / "scripts" / "tok512.bin"
OUT_Q8   = ROOT / "rom2_tiny_llm" / "data" / "dsllm_q8.bin"
OUT_TOK  = ROOT / "rom2_tiny_llm" / "data" / "tok512.bin"

def quantize_matrix(mat_f32: np.ndarray):
    """Per-row symmetric int8 quantization: mat [rows, cols] -> (q int8 [rows, cols], scales f32 [rows])."""
    max_abs = np.max(np.abs(mat_f32), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat_f32 / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales

def main():
    raw = IN_MODEL.read_bytes()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_raw, seq_len = struct.unpack("<7i", raw[:28])
    shared_weights = vocab_raw > 0
    vocab_size = abs(vocab_raw)
    head_size = dim // n_heads
    kv_dim = (dim * n_kv_heads) // n_heads

    print(f"Model config: dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}, "
          f"n_heads={n_heads}, n_kv_heads={n_kv_heads}, vocab={vocab_size}, "
          f"seq_len={seq_len}, shared_weights={shared_weights}")

    floats = np.frombuffer(raw, dtype=np.float32, offset=28)
    pos = 0
    def take(shape):
        nonlocal pos
        n = int(np.prod(shape))
        arr = floats[pos:pos + n].reshape(shape)
        pos += n
        return arr

    # llama2.c legacy v0 checkpoint order:
    token_emb = take((vocab_size, dim))
    rms_att   = take((n_layers, dim))
    wq        = take((n_layers, dim, dim))
    wk        = take((n_layers, kv_dim, dim))
    wv        = take((n_layers, kv_dim, dim))
    wo        = take((n_layers, dim, dim))
    rms_ffn   = take((n_layers, dim))
    w1        = take((n_layers, hidden_dim, dim))
    w2        = take((n_layers, dim, hidden_dim))
    w3        = take((n_layers, hidden_dim, dim))
    rms_final = take((dim,))
    # Skip freq_cis_real and freq_cis_imag if present
    rem = len(floats) - pos
    print(f"Remaining floats after rms_final: {rem} (expected freq_cis: {seq_len * head_size})")
    if not shared_weights:
        pos += seq_len * head_size
        wcls = take((vocab_size, dim))
    else:
        wcls = token_emb

    # Write custom compact DSLLM Q8 binary format:
    # Header: magic 'DSL8' (u32), 7 x int32 config, shared_weights (int32)
    # Then float32 RMS weights: rms_att, rms_ffn, rms_final
    # Then quantized matrices (each stored as: scales f32[rows] followed by q int8[rows*cols]):
    #   token_emb (vocab x dim)
    #   for each layer: wq, wk, wv, wo, w1, w2, w3
    #   (if not shared: wcls)
    chunks = []
    chunks.append(struct.pack("<I8i", 0x384C5344, dim, hidden_dim, n_layers, n_heads,
                              n_kv_heads, vocab_size, seq_len, 1 if shared_weights else 0))
    chunks.append(rms_att.astype(np.float32).tobytes())
    chunks.append(rms_ffn.astype(np.float32).tobytes())
    chunks.append(rms_final.astype(np.float32).tobytes())

    def pack_qmat(m):
        q, sc = quantize_matrix(m)
        chunks.append(sc.tobytes())
        chunks.append(q.tobytes())

    pack_qmat(token_emb)
    for l in range(n_layers):
        pack_qmat(wq[l])
        pack_qmat(wk[l])
        pack_qmat(wv[l])
        pack_qmat(wo[l])
        pack_qmat(w1[l])
        pack_qmat(w2[l])
        pack_qmat(w3[l])
    if not shared_weights:
        pack_qmat(wcls)

    blob = b"".join(chunks)
    OUT_Q8.write_bytes(blob)
    shutil.copy2(IN_TOK, OUT_TOK)
    print(f"Wrote {OUT_Q8} ({len(blob):,} bytes, {len(blob)/1024:.1f} KB)")
    print(f"Copied {OUT_TOK} ({OUT_TOK.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
