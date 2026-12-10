# Invisibility Cloak

Drape a cloth over yourself and it turns see-through, in real time.

Status: early development.

## Run

```
uv sync
uv run cloak
```

Press Space, step out of the frame while the background is captured, then come back holding a
coloured cloth. `K` changes the cloth colour (green, blue, red, yellow), `P` recaptures the
background, `H` toggles the timing overlay, `Q` quits.

`uv run cloak calibrate-camera` prints which camera settings your driver accepts.

## License

Apache-2.0. See [LICENSE](LICENSE).
