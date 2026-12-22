# SAM 2.1 Hiera + FPN (vendored)

Minimal ImageEncoder (Hiera trunk + FPN neck) vendored from
[facebookresearch/sam2](https://github.com/facebookresearch/sam2) for use as a
`heat_adapted` backbone (`--backbone sam21_hiera_fpn`).

## Checkpoints

Place SAM 2.1 weights under `../checkpoints/sam21/`:

```bash
mkdir -p baselines/lod2/heat_adapted/checkpoints/sam21
cd baselines/lod2/heat_adapted/checkpoints/sam21
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
# optional:
# wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

Weights are gitignored (`*.pt`). Default train recipe uses `--sam21-variant small`.
