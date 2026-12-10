# Tracker benchmark

Speed of three promptable video trackers, to choose the one that will follow a cloth of any
colour or pattern. Each gets the same clip and a single point on the cloth in the first frame.

## Run

From the repository root, in PowerShell:

```
powershell -ExecutionPolicy Bypass -File bench\setup_envs.ps1
```

This needs git, uv, an NVIDIA GPU and several GB of disk. It builds one environment per tracker
under `bench/envs/`, with the source pinned to the commit in the script. Then, for each of
`edgetam`, `efficienttam_s` and `sam21_tiny`, with that tracker's interpreter (the first EdgeTAM
run also downloads its backbone weights from Hugging Face):

```
bench\envs\edgetam\.venv\Scripts\python bench\tracker_fps.py --model edgetam --clip bench\envs\edgetam\src\examples\10_cloth_magic.mp4 --point 660 560
```

Each run appends a row to `results/tracker_fps.csv` and writes `results/<model>-overlay.mp4` with
the mask tinted red.

On a CPU with performance and efficiency cores, pin the shell before running. On the i7-14650HX
used here, logical processors 0-15 are the performance cores:

```
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = 0xFFFF
```

Without this, EdgeTAM's median varied between 46 and 66 ms from run to run. Pinned, three runs
gave 46.7 to 49.4 ms.

## Results

RTX 5050 Laptop GPU (8 GB), i7-14650HX, Windows 11, Balanced power plan on mains power, torch
2.15.0+cu132. Clip: `10_cloth_magic.mp4` from the EdgeTAM repository, 246 frames at 1280x720.
The middle of three pinned runs:

| Tracker | Median ms/frame | p90 ms/frame | Peak VRAM, GB | Load clip, s |
|---|---|---|---|---|
| EdgeTAM | 47.8 | 52.1 | 0.47 | 9.4 |
| EfficientTAM-S | 66.2 | 68.4 | 0.64 | 9.3 |
| SAM 2.1 Hiera-Tiny | 71.4 | 75.1 | 0.73 | 9.3 |

The per-frame time covers tracking and uploading the frame to the GPU. It leaves out decoding and
resizing, which happen for the whole clip before tracking starts, so a live loop will be slower.
All three run at their native 1024x1024 input, without `torch.compile` and without SAM 2's
optional CUDA hole-filling extension.

## Choice

EdgeTAM. Its median frame takes 28 % less time than the next candidate's, and it uses the
least memory. In frames
sampled from the three overlays the masks were practically the same: each followed the cloth,
returned an empty mask while it was out of shot, and picked it up again. This is one clip with a
plain background, so it says little about which tracker copes best with a cluttered room. None of
the three reaches 40 ms per frame, so the live mode will have to run EdgeTAM on a smaller input.
