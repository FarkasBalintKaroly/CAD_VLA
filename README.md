# CAD-prior VLA

A priori CAD/mérnöki geometria mint feltétel-jel egy flow matching VLA
(SmolVLA) action expertjébe, ControlNet-stílusú zero-init KV-ággal —
few-shot új-termék-összeszereléshez. Benchmark: LEGO Duplo.

Doktori kutatás — Farkas Bálint Károly, Óbudai Egyetem.
Konzulensek: Galambos Péter, Széll Károly.

## Az ötlet röviden

A pretrained SmolVLA-t befagyasztjuk, és egy zero-init cross-attention
ággal beinjektáljuk a CAD-geometriát mint feltételt. Induláskor no-op
(a base sértetlen), few-shot demókon csak a control-ág + a CAD-encoder
tanul. Részletes terv: a PhD-projekt `cad-prior-vla-implementacios-terv` doca.

## Struktúra

Dockerfile # cadvla:dev image (Thor / CUDA 13.2 / cu130 torch)
cad_prior/ # saját kód: CAD-encoder, a beültetés hook-jai, configok
scripts/ # train / eval / adatgyűjtés
lerobot/ # editable LeRobot-FORK (külön repo) — itt a SmolVLA-módosítás
outputs/ # checkpointok, logok (gitignore)

## A beültetés helye

`lerobot/src/lerobot/policies/smolvla/smolvlm_with_expert.py`
→ `forward_cross_attn_layer` (az Expert-blokk). Oda jön:
- `__init__`: zero-init `control_k_proj` / `control_v_proj` a cross-rétegekre
- `forward`: `att_output += attention_interface(q, control_k, control_v)`

## Setup (Jetson Thor)

```bash
# image build
docker build -t cadvla:dev .

# fejlesztői konténer (állandó, host steril marad)
docker run -it --name cadvla-dev \
  -v /data/projects/cad-prior-vla:/workspace \
  -v /data/shared:/data/shared \
  cadvla:dev bash
# legközelebb: docker start -i cadvla-dev

# a konténerben, egyszer: a fork editable módban felülírja a PyPI lerobotot
pip install -e /workspace/lerobot
```

Thor-recept: `pip install torch --index-url .../cu130` + a konténernek
`NVIDIA_VISIBLE_DEVICES=all` és `NVIDIA_DRIVER_CAPABILITIES=all`.

## Státusz

- [x] Thor-környezet, base SmolVLA fut (450M, GPU)
- [x] Beültetési pont azonosítva
- [ ] CAD→token encoder
- [ ] Zero-init control KV integráció + no-op sanity-check
- [ ] Adatgyűjtés (SO-101 + Duplo) és tréning

## Hivatkozások

ControlNet · ControlVLA (CoRL 2025) · SmolVLA (LeRobot) · ForceVLA (2. fázis)