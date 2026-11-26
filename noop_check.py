#!/usr/bin/env python
"""
No-op sanity check a CAD-prior zero-init KV injektáláshoz.

Azt igazolja, hogy a control-ág INDULÁSKOR (tanítatlanul, zero-init) semmit nem
változtat a modell kimenetén — bármilyen feltételt is adunk neki. Ez a ControlVLA
(3)-as képlete: V_z = 0  ->  a hozzáadott figyelem kimenete 0.

Közvetlenül a SmolVLMWithExpertModel.forward-ot teszteli (ez a módosított kód),
szintetikus beágyazásokkal, szóval NEM kell hozzá kamera, tokenizer, se dataset.
"""

import os
import torch

# A SmolVLM config/processor a Thoron cache-elve van -> offline mehet.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

# --- A modell a SmolVLA-base paramétereivel. load_vlm_weights=False = gyors, nincs
#     szükség a nagy súlyokra; a no-op a mechanizmustól függ, nem a súlyoktól.
#     (Ha a valódi súlyokkal akarod: load_vlm_weights=True — az is cache-ből megy.)
model = SmolVLMWithExpertModel(
    load_vlm_weights=False,
    attention_mode="cross_attn",
    num_vlm_layers=16,
    self_attn_every_n_layers=2,
    expert_width_multiplier=0.75,
    use_cad_control=True,          # a control-réteg létrejön
).to(device)
model.eval()

# Dimenziók magából a modellből
vlm_hidden = model.config.text_config.hidden_size   # a prefix (kép+nyelv+state) dim-je
expert_hidden = model.expert_hidden_size            # a suffix (akció) dim-je
dtype = next(model.parameters()).dtype

B = 2            # batch
prefix_len = 20  # kép+nyelv+state tokenek (tetszőleges)
suffix_len = 50  # akció-chunk
N_ctrl = 1       # cad_num_tokens
total = prefix_len + suffix_len

# Szintetikus beágyazások — pont azt a shape-et adjuk, amit embed_prefix/embed_suffix termel
prefix_embs = torch.randn(B, prefix_len, vlm_hidden, device=device, dtype=dtype)
suffix_embs = torch.randn(B, suffix_len, expert_hidden, device=device, dtype=dtype)

# Teljes (csupa True) attention-maszk + egyszerű pozíciók
attention_mask = torch.ones(B, total, total, dtype=torch.bool, device=device)
position_ids = torch.arange(total, device=device)[None, :].expand(B, total).contiguous()

# A control-feltétel dim-je = text_config.hidden_size (így projektál a control_k/v_proj)
control_zeros = torch.zeros(B, N_ctrl, vlm_hidden, device=device, dtype=dtype)
control_rand = torch.randn(B, N_ctrl, vlm_hidden, device=device, dtype=dtype)


def run(control_embeds):
    with torch.no_grad():
        out, _ = model.forward(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            control_embeds=control_embeds,
        )
    return out[1]  # a suffix (akció) kimenet


base = run(None)             # control-ág kihagyva (control_embeds=None)
zeros = run(control_zeros)   # control fut, de NULLA feltétel
rand = run(control_rand)     # control fut, NEM nulla feltétel -> zero-init miatt mégis 0 a hozzájárulás

d_zeros = (base - zeros).abs().max().item()
d_rand = (base - rand).abs().max().item()

print(f"vlm_hidden={vlm_hidden}  expert_hidden={expert_hidden}  dtype={dtype}  device={device}")
print(f"max|base - zeros| = {d_zeros:.3e}   (control nulla feltétellel)")
print(f"max|base - rand | = {d_rand:.3e}   (control NEM nulla feltétellel <- az igazi teszt)")

ok = d_zeros < 1e-6 and d_rand < 1e-6
print("\n✅ NO-OP OK — a zero-init control-ág induláskor nem változtat semmit." if ok
      else "\n❌ HIBA — a control-ág nem no-op induláskor! (nem nulla az eltérés)")