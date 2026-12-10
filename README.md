# Invisibility Cloak

Drape a cloth over yourself and it turns see-through, in real time.

Try it in your browser: https://rri-atharv37.github.io/invisibility-cloak/

The browser demo and the desktop app both process the camera on your own machine.

## Run

```
uv sync
uv run cloak
```

Press Space, then `1` to step out of the frame while the background is captured, or `2` to stay
in it and move around until the app has seen the whole room behind you. The app then ranks cloth
colours by how well they stand out from your room. Press Space again and hold your cloth so it
fills the box; the colour model is fitted from two seconds of video. `L` reuses the last cloth
instead.

| Key | Action |
|---|---|
| `B` | switch between the calibrated model and a fixed HSV threshold |
| `K` | in HSV mode, change the preset (green, blue, red, yellow) |
| `[` `]` | narrow or widen the colour tolerance |
| `1` `2` `3` `4` | toggle mask cleanup, temporal smoothing, edge refinement, despill |
| `5` `6` `7` `8` | toggle person guard, light matching, background refresh, camera-shift correction |
| `C` | cinematic look: the cloak bends the background like heat haze |
| `D` | show the processing layers |
| `S` | save a still to `recordings/` |
| `V` | start or stop recording a clip to `recordings/` |
| `R` | pick and calibrate a new cloth |
| `P` | recapture the background |
| `H` | toggle the timing overlay |
| `Q` | quit |

`uv run cloak calibrate-camera` prints which camera settings your driver accepts.

## Run the browser demo locally

Needs Node 24.

```
npm --prefix web install
npm --prefix web run dev
```

The first run downloads the segmentation model into `web/public/`. Open the printed address; add
`?debug` to show timings (or press `H`) and to switch single stages with `1` `2` `3` `4` `6`.

The browser version runs the colour pipeline as WebGL2 shaders. It differs from the desktop app:
no connected-component filtering or hole filling in the mask, no camera-shift correction, no
progressive background capture and no any-cloth mode.

## License

Apache-2.0. See [LICENSE](LICENSE).

Models and libraries used keep their own licenses:

| Component | Used for | License |
|---|---|---|
| MediaPipe and its selfie segmentation model | person mask, both apps | Apache-2.0 |
| OpenCV | desktop image processing | Apache-2.0 |
| NumPy | desktop arrays | BSD-3-Clause |
| PyAV (bundles FFmpeg) | desktop video files | BSD-3-Clause (FFmpeg: LGPL/GPL) |
| huggingface_hub | model downloads | Apache-2.0 |
| EdgeTAM | any-cloth tracking | Apache-2.0 |
| PyTorch, torchvision | any-cloth tracking | BSD-3-Clause |
| timm, Hydra, iopath | loading EdgeTAM | Apache-2.0, MIT, MIT |
| ONNX Runtime | running LaMa | MIT |
| LaMa | filling background holes offline | Apache-2.0 |
| ProPainter (optional, installed by you) | offline video inpainting | NTU S-Lab 1.0, non-commercial |
