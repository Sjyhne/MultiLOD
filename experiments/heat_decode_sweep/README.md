# heat_adapted decode / NMS sweep

COG-crop 2D decode sweep for `checkpoints/run_gpu_mb/best.pt`.

```bash
PYTHONPATH=. python experiments/heat_decode_sweep/sweep_decode.py \
  --checkpoint baselines/lod2/heat_adapted/checkpoints/run_gpu_mb/best.pt \
  --cache-dir baselines/lod2/heat_adapted/cache/val_full_all_mb \
  --out-dir experiments/heat_decode_sweep/results \
  --overlay-dir /tmp/heat-decode-overlays \
  --n-random 40 --seed 0 --device cpu
```

Recommended decode (written into `predict.py` / `config.yaml`):

- `peak_thresh=0.35`, `edge_thresh=0.85`, `topk=128`, `nms_kernel=5`, `rel_frac=0.0`
