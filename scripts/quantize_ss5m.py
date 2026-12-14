#!/usr/bin/env python3
"""Quantize SimpleStories/SimpleStories-5M (5.37M Llama) to Q4_BF16 (group-32, 18B/32w = 2.95 MB) for 100% in-RAM NDS!"""
import struct
import json
import numpy as np
from pathlib import Path

ROOT = Path("/home/ethan/.gemini/antigravity/scratch/nds-toolkit")
IN_DIR = ROOT / "scripts" / "ss5m"
OUT_BIN = ROOT / "rom4_llm_5m" / "data" / "ss5m_q4.bin"

MAGIC = 0x354D5353  # "SSM5"
GROUP_SIZE = 32

def load_safetensors(path: Path) -> dict:
    raw = path.read_bytes()
    hlen = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + hlen])
    data_start = 8 + hlen
    tensors = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        assert v["dtype"] == "F32", f"Unexpected dtype {v['dtype']} for {k}"
        s0, s1 = v["data_offsets"]
        arr = np.frombuffer(raw, dtype=np.float32, offset=data_start + s0, count=(s1 - s0) // 4)
        tensors[k] = arr.reshape(v["shape"]).copy()
    return tensors

def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 (uint16 top 16 bits)."""
    u32 = arr_f32.astype(np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)

def quantize_q4_bf16(mat_f32: np.ndarray, pad_cols_to: int = 0) -> bytes:
    """Quantize [rows, cols] into packed group-32 blocks:
    Each block = 18 bytes: uint16 bf16 scale (2B) + 16 packed bytes (32 int4 nibbles in [-7..7] stored +8).
    """
    rows, cols = mat_f32.shape
    if pad_cols_to > cols:
        padded = np.zeros((rows, pad_cols_to), dtype=np.float32)
        padded[:, :cols] = mat_f32
        mat_f32 = padded
        cols = pad_cols_to
    assert cols % GROUP_SIZE == 0, f"cols={cols} not multiple of {GROUP_SIZE}"
    ng = cols // GROUP_SIZE
    g = mat_f32.reshape(rows, ng, GROUP_SIZE)
    max_abs = np.max(np.abs(g), axis=2)
    scales_f32 = np.where(max_abs > 1e-12, max_abs / 7.0, 1.0).astype(np.float32)
    scales_bf16 = f32_to_bf16_u16(scales_f32)
    # Reconstruct exact bf16 float value so quantization aligns with decode scale!
    scales_exact = (scales_bf16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    scales_exact = np.where(scales_exact > 1e-12, scales_exact, 1.0).astype(np.float32)

    q = np.clip(np.round(g / scales_exact[:, :, None]), -7, 7).astype(np.int8) + 8
    q = q.astype(np.uint8)
    packed = q[:, :, 0::2] | (q[:, :, 1::2] << 4)  # [rows, ng, 16] uint8

    sc_bytes = scales_bf16.view(np.uint8).reshape(rows, ng, 2)
    interleaved = np.concatenate([sc_bytes, packed], axis=2)  # [rows, ng, 18]
    blob = interleaved.tobytes()
    # Pad matrix blob to 4-byte boundary
    pad = (4 - (len(blob) & 3)) & 3
    return blob + (b"\x00" * pad)

def main():
    t = load_safetensors(IN_DIR / "model.safetensors")
    tok_json = json.loads((IN_DIR / "tokenizer.json").read_text())
    vocab_map = tok_json["model"]["vocab"]
    vocab_size = len(vocab_map)
    assert vocab_size == 4096

    inv_vocab = [""] * vocab_size
    for s, idx in vocab_map.items():
        inv_vocab[idx] = s

    # Build compact tokenizer blob:
    # uint32 pool_bytes, uint16 offsets[4096], uint8 lens[4096], char pool[pool_bytes] (padded to 4B)
    pool_parts = []
    offsets = []
    lens = []
    off = 0
    for s in inv_vocab:
        b = s.encode("utf-8")
        offsets.append(off)
        lens.append(len(b))
        pool_parts.append(b + b"\x00")
        off += len(b) + 1
    pool_blob = b"".join(pool_parts)
    pool_blob += b"\x00" * ((4 - (len(pool_blob) & 3)) & 3)
    assert off < 65535, f"pool too large for u16: {off}"

    tok_blob = (
        struct.pack("<I", len(pool_blob))
        + np.array(offsets, dtype=np.uint16).tobytes()
        + np.array(lens, dtype=np.uint8).tobytes()
        + pool_blob
    )

    dim = 256
    hdim = 682
    hdim_pad = 704  # multiple of 32 for down_proj input
    n_layers = 6
    n_heads = 4
    n_kv_heads = 2

    # Pack RMS weights in float32 (only 13.3 KB!)
    rms_parts = []
    for l in range(n_layers):
        rms_parts.append(t[f"model.layers.{l}.input_layernorm.weight"].astype(np.float32).tobytes())
    for l in range(n_layers):
        rms_parts.append(t[f"model.layers.{l}.post_attention_layernorm.weight"].astype(np.float32).tobytes())
    rms_parts.append(t["model.norm.weight"].astype(np.float32).tobytes())
    rms_blob = b"".join(rms_parts)

    # Quantize embed_tokens + all 6 layers
    emb_blob = quantize_q4_bf16(t["model.embed_tokens.weight"])
    layer_blobs = []
    for l in range(n_layers):
        lb = (
            quantize_q4_bf16(t[f"model.layers.{l}.self_attn.q_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.self_attn.k_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.self_attn.v_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.self_attn.o_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.mlp.gate_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.mlp.up_proj.weight"])
            + quantize_q4_bf16(t[f"model.layers.{l}.mlp.down_proj.weight"], pad_cols_to=hdim_pad)
        )
        layer_blobs.append(lb)

    hdr_size = 48
    off_tok = hdr_size
    off_rms = off_tok + len(tok_blob)
    off_emb = off_rms + len(rms_blob)
    off_layers = off_emb + len(emb_blob)
    layer_bytes = len(layer_blobs[0])

    header = struct.pack(
        "<12I",
        MAGIC, dim, hdim, hdim_pad, n_layers, n_heads, n_kv_heads, vocab_size,
        off_tok, off_rms, off_emb, off_layers
    )
    assert len(header) == hdr_size

    OUT_BIN.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_BIN, "wb") as f:
        f.write(header)
        f.write(tok_blob)
        f.write(rms_blob)
        f.write(emb_blob)
        for lb in layer_blobs:
            f.write(lb)

    sz = OUT_BIN.stat().st_size
    print(f"Wrote {OUT_BIN}: {sz:,} bytes ({sz/1024:.1f} KB = {sz/1024/1024:.3f} MB)")
    print(f"  tokenizer: {len(tok_blob)/1024:.1f} KB (pool={len(pool_blob)} B)")
    print(f"  rms:       {len(rms_blob)/1024:.1f} KB")
    print(f"  emb:       {len(emb_blob)/1024:.1f} KB")
    print(f"  6 layers:  {6*layer_bytes/1024:.1f} KB ({layer_bytes/1024:.1f} KB/layer)")

if __name__ == "__main__":
    main()
