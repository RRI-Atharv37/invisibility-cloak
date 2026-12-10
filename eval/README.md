# Evaluation

Scores each stage of the cloak against hand-checked masks, from the fixed HSV threshold to the
offline tracker: intersection over union, boundary F and flicker.

## Clips

Raw video is not in the repository; it is available on request. The labels are, in
`data/<id>/masks/`: one 640x360 PNG for every fifth frame.

To add a clip:

1. Run `uv run cloak`, capture the background and calibrate the cloth. Stay in the colour mode,
   not any-cloth, because the colour methods need the calibration. With the cloth already in
   view, press `O` to start a raw session, and `O` again after about ten seconds.
2. Move `recordings/session-...` to `eval/data/raw/<id>`.
3. Add an entry to `data/clips.json`:

```json
[
  {"id": "room1-green", "session": "raw/room1-green", "cloth": "green", "patterned": false, "label_stride": 5}
]
```

`cloth` is the closest of green, blue, red and yellow; the HSV baseline uses it.

## Label

```
uv run --extra gpu python -m eval.label_tool room1-green
```

The first run asks for a click on the cloth, then proposes a mask for each frame with the
tracker. Correct it and move on. Starting again resumes at the first unlabelled frame.

| Input | Action |
|---|---|
| left drag, right drag | paint, erase |
| `[` `]` | smaller, larger brush |
| `F` | fill holes |
| `U` | undo |
| `N` or Space | save, next frame |
| `B` | save, previous frame |
| `Q` | save and quit |

Because the proposals come from the tracker, an edge left uncorrected counts in the tracker's
favour. Check the edges, not only the overall shape.

## Score

```
uv run --extra gpu python -m eval.run_eval
```

writes `results/results.csv` and `results/summary.md`. `--methods` and `--clips` limit the run.

```
uv run --extra gpu --group eval python -m eval.figures
```

then draws `results/metrics.png` and a `results/strip-<id>.png` for each clip.
