# Invisibility Cloak

Drape a cloth over yourself and it turns see-through, in real time.

Status: early development.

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

## License

Apache-2.0. See [LICENSE](LICENSE).
