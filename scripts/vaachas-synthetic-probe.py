#!/usr/bin/env python3
"""Build a tiny deterministic synthetic Muse-Glimmer GGUF with genuine v2 tensor encodings.

The weights are random format-valid values, not a trained model and not pipeline IP.
"""
import argparse
import hashlib
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
for _candidate in (
    os.path.join(_here, 'gguf-py'),
    os.path.join(_here, '..', 'gguf-py'),
    os.path.join(os.getcwd(), 'gguf-py'),
):
    if os.path.isdir(_candidate):
        sys.path.insert(0, os.path.abspath(_candidate))
        break
from gguf import GGUFWriter, GGMLQuantizationType, GGUFValueType, TokenType

W6656 = 6656
W4096 = 4096
W19968 = 19968


def pack_vt_tensor(rows, width, nplanes, qb, qhbytes, coeffbytes, rowbytes, seed):
    group = 5*qb + 4*qhbytes
    nsb = width//(4*group)
    assert width % (4*group) == 0
    assert 2*4*nplanes + nsb*(nplanes*4*qb + nplanes*4*qhbytes + coeffbytes) == rowbytes
    rng = np.random.default_rng(seed)
    data = np.zeros((rows, rowbytes), dtype=np.uint8)

    header = bytearray(2*4*nplanes)
    header[0:4*nplanes] = np.zeros(nplanes, dtype='<f4').tobytes()
    header[4*nplanes:8*nplanes] = np.full(nplanes, 2.0**-17, dtype='<f4').tobytes()
    data[:, :2*4*nplanes] = np.frombuffer(bytes(header), dtype=np.uint8)

    units = nplanes*4
    qs = rng.integers(0, 243, size=(rows, nsb, units*qb), dtype=np.uint8)
    qh = rng.integers(0, 243, size=(rows, nsb, units*qhbytes), dtype=np.uint8)
    coeff = rng.integers(16, 48, size=(rows, nsb, coeffbytes), dtype=np.uint8)
    sb = np.concatenate((qs, qh, coeff), axis=2)
    data[:, 2*4*nplanes:] = sb.reshape(rows, -1)
    return data


def pack_vq4_tensor(rows, scale, seed):
    rng = np.random.default_rng(seed)
    rowbytes = 3440
    data = np.zeros((rows, rowbytes), dtype=np.uint8)
    scales = np.full((rows, 52), scale, dtype='<f2')
    data[:, :104] = scales.view(np.uint8).reshape(rows, 104)
    data[:, 112:] = rng.integers(0, 256, size=(rows, rowbytes - 112), dtype=np.uint8)
    return data


def signs(width, seed):
    rng = np.random.default_rng(seed)
    return [int(x) for x in rng.choice(np.array([-1, 1], dtype=np.int32), size=width)]


def add_f32_norm(writer, name, width, value=1.0):
    writer.add_tensor(name, np.full((width,), value, dtype='<f4'))


def build(path, vocab_size=256, n_layer=1, seed=20261227):
    n_embd = W6656
    n_ff = W19968
    n_head = 32
    n_head_kv = 2
    head_dim = 128
    q_rows = n_head * head_dim
    kv_rows = n_head_kv * head_dim
    assert q_rows == W4096

    writer = GGUFWriter(path, 'muse-glimmer', use_temp_file=True)
    arch = 'muse-glimmer'
    writer.add_string('general.name', 'Vaachas synthetic operator probe')
    writer.add_string('general.type', 'model')
    writer.add_uint32('general.quantization_version', 2)
    writer.add_uint32('general.file_type', 32)
    writer.add_uint32(f'{arch}.context_length', 256)
    writer.add_uint32(f'{arch}.embedding_length', n_embd)
    writer.add_uint32(f'{arch}.feed_forward_length', n_ff)
    writer.add_uint32(f'{arch}.block_count', n_layer)
    writer.add_uint32(f'{arch}.attention.head_count', n_head)
    writer.add_uint32(f'{arch}.attention.head_count_kv', n_head_kv)
    writer.add_uint32(f'{arch}.attention.key_length', head_dim)
    writer.add_uint32(f'{arch}.attention.value_length', head_dim)
    writer.add_float32(f'{arch}.attention.layer_norm_rms_epsilon', 1e-5)
    writer.add_uint32(f'{arch}.attention.sliding_window', 2048)
    writer.add_key_value(f'{arch}.attention.sliding_window_pattern', [(il % 4) < 3 for il in range(n_layer)], GGUFValueType.ARRAY, GGUFValueType.BOOL)
    writer.add_float32(f'{arch}.rope.freq_base', 500000.0)
    writer.add_float32(f'{arch}.final_logit_softcapping', 20.0)
    writer.add_float32(f'{arch}.logit_scale', 0.2)

    weight_names = []
    weight_signs = []
    for il in range(n_layer):
        entries = [
            (f'blk.{il}.attn_q.weight', 'attention6656'),
            (f'blk.{il}.attn_k.weight', 'attention6656'),
            (f'blk.{il}.attn_v.weight', 'attention6656'),
            (f'blk.{il}.attn_output.weight', 'attention4096'),
            (f'blk.{il}.attn_gate.weight', 'attention6656'),
            (f'blk.{il}.ffn_gate.weight', 'mlp6656'),
            (f'blk.{il}.ffn_up.weight', 'mlp6656'),
            (f'blk.{il}.ffn_down.weight', 'mlp19968'),
        ]
        for name, sign_id in entries:
            weight_names.append(name)
            weight_signs.append(sign_id)

    writer.add_uint32('prism.hadamard.version', 1)
    writer.add_uint32('prism.hadamard.block_size', 512)
    writer.add_string('prism.hadamard.transform', 'normalized-sylvester-walsh-hadamard')
    writer.add_string('prism.hadamard.axis', 'input-last-dimension')
    writer.add_string('prism.hadamard.sign_mode', 'vaachas-per-weight')
    writer.add_array('prism.hadamard.weight_names', weight_names)
    writer.add_array('vaachas.hadamard.weight_signs', weight_signs)
    writer.add_key_value('vaachas.hadamard.sign_values.attention4096', signs(4096, seed + 11), GGUFValueType.ARRAY, GGUFValueType.INT32)
    writer.add_key_value('vaachas.hadamard.sign_values.attention6656', signs(6656, seed + 12), GGUFValueType.ARRAY, GGUFValueType.INT32)
    writer.add_key_value('vaachas.hadamard.sign_values.mlp6656', signs(6656, seed + 13), GGUFValueType.ARRAY, GGUFValueType.INT32)
    writer.add_key_value('vaachas.hadamard.sign_values.mlp19968', signs(19968, seed + 14), GGUFValueType.ARRAY, GGUFValueType.INT32)
    writer.add_string('vaachas.format', 'sb-cf6-v2')
    writer.add_string('vaachas.format.revision', 'synthetic-operator-probe')

    # TEST tokenizer tokens are user-defined/control so exact-token prompts exercise
    # the model without depending on a production tokenizer or any training data.
    tokens = []
    types = []
    scores = []
    for i in range(vocab_size):
        if i == 0:
            tokens.append('<s>')
            types.append(int(TokenType.CONTROL))
        elif i == 1:
            tokens.append('</s>')
            types.append(int(TokenType.CONTROL))
        else:
            tokens.append(f'<t{i:03d}>')
            types.append(int(TokenType.USER_DEFINED))
        scores.append(0.0)
    writer.add_string('tokenizer.ggml.model', 'test')
    writer.add_array('tokenizer.ggml.tokens', tokens)
    writer.add_array('tokenizer.ggml.scores', scores)
    writer.add_key_value('tokenizer.ggml.token_type', types, GGUFValueType.ARRAY, GGUFValueType.INT32)
    writer.add_uint32('tokenizer.ggml.bos_token_id', 0)
    writer.add_uint32('tokenizer.ggml.eos_token_id', 1)
    writer.add_bool('tokenizer.ggml.add_bos_token', False)
    writer.add_bool('tokenizer.ggml.add_eos_token', False)

    next_seed = seed + 100
    def take_seed():
        nonlocal next_seed
        next_seed += 1
        return next_seed

    writer.add_tensor('token_embd.weight', pack_vq4_tensor(vocab_size, 0.03, take_seed()), raw_dtype=GGMLQuantizationType.VQ4G128_V2)

    for il in range(n_layer):
        writer.add_tensor(f'blk.{il}.attn_q.weight', pack_vt_tensor(q_rows, W6656, 3, 12, 1, 12, 4392, take_seed()), raw_dtype=GGMLQuantizationType.VT3W6656_V2)
        writer.add_tensor(f'blk.{il}.attn_k.weight', pack_vt_tensor(kv_rows, W6656, 3, 12, 1, 12, 4392, take_seed()), raw_dtype=GGMLQuantizationType.VT3W6656_V2)
        writer.add_tensor(f'blk.{il}.attn_v.weight', pack_vt_tensor(kv_rows, W6656, 3, 12, 1, 12, 4392, take_seed()), raw_dtype=GGMLQuantizationType.VT3W6656_V2)
        writer.add_tensor(f'blk.{il}.attn_output.weight', pack_vt_tensor(n_embd, W4096, 3, 12, 1, 12, 2712, take_seed()), raw_dtype=GGMLQuantizationType.VT3W4096_V2)
        writer.add_tensor(f'blk.{il}.attn_gate.weight', pack_vt_tensor(q_rows, W6656, 3, 12, 1, 12, 4392, take_seed()), raw_dtype=GGMLQuantizationType.VT3W6656_V2)
        writer.add_tensor(f'blk.{il}.ffn_gate.weight', pack_vt_tensor(n_ff, W6656, 2, 24, 2, 8, 2824, take_seed()), raw_dtype=GGMLQuantizationType.VT2W6656_V2)
        writer.add_tensor(f'blk.{il}.ffn_up.weight', pack_vt_tensor(n_ff, W6656, 2, 24, 2, 8, 2824, take_seed()), raw_dtype=GGMLQuantizationType.VT2W6656_V2)
        writer.add_tensor(f'blk.{il}.ffn_down.weight', pack_vt_tensor(n_embd, W19968, 2, 24, 2, 8, 8440, take_seed()), raw_dtype=GGMLQuantizationType.VT2W19968_V2)
        add_f32_norm(writer, f'blk.{il}.attn_norm.weight', n_embd)
        add_f32_norm(writer, f'blk.{il}.post_attention_norm.weight', n_embd)
        add_f32_norm(writer, f'blk.{il}.ffn_norm.weight', n_embd)
        add_f32_norm(writer, f'blk.{il}.post_ffw_norm.weight', n_embd)
        add_f32_norm(writer, f'blk.{il}.attn_q_norm.weight', head_dim)
        add_f32_norm(writer, f'blk.{il}.attn_k_norm.weight', head_dim)

    add_f32_norm(writer, 'output_norm.weight', n_embd)
    writer.add_tensor('output.weight', pack_vq4_tensor(vocab_size, 0.02, take_seed()), raw_dtype=GGMLQuantizationType.VQ4G128_V2)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('output')
    ap.add_argument('--vocab-size', type=int, default=256)
    ap.add_argument('--layers', type=int, default=1)
    ap.add_argument('--seed', type=int, default=20261227)
    args = ap.parse_args()
    build(args.output, args.vocab_size, args.layers, args.seed)
    h = hashlib.sha256()
    with open(args.output, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    print(f'wrote {args.output} bytes={os.path.getsize(args.output)} sha256={h.hexdigest()}')


if __name__ == '__main__':
    main()
