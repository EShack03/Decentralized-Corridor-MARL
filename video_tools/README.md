# Episode videos

Two steps: record an episode, then render one or more recordings into an MP4. Both run on CPU; no display needed.

## 1. Record (repo's Python, from the repo root)

```
python video_tools/record.py OUT.npz LAYOUT N SLUG MODEL_DIR MODE [TEST_SEED] [EXTRA FLAGS]
```

- `LAYOUT`: seq, single, merge, mergeseq, merge_uturn, unbal (unbalanced merge), river (two-way river), triple (triple merge),
  joins (successive joins), branch (branching trunk), or any layout file name. The keys used before 15 Dec (`vertiport`, `ladder`) still work.
- `N`: number of aircraft
- `SLUG`: a short name for the policy, e.g. `original`
- `MODEL_DIR`: `model_weights` for the original policy, or a trained policy's folder, e.g. `model_weights_lag/lag_orig3/seed3`
- `MODE`: `alone` (no filter), `filter` (the final filter), `alone_relu` (no filter, released ReLU evaluation)
- `TEST_SEED`: default 11. The recording is the first episode of an evaluation run at that seed.
- `EXTRA FLAGS`: anything the evaluation accepts, appended last, e.g. `--sense_pos_sigma 50 --sense_vel_sigma 3 --sense_delay 1`
  (units m, m/s and s: 50 m position error, 3 m/s velocity error, 1 s delay, seen by the filter; add `--policy_sense` so the
  policy flies on the same imperfect picture). The faint markers for sensed positions are then drawn.

Takes about a minute for 10–30 aircraft. Keep `OUT.npz` outside the repo (e.g. `~/videos/seq_none.npz`). The evaluation's own result
`.txt` and per-episode `.csv` are moved from the repo root into `eval_files/` next to `OUT.npz`, so `organise_results.py` never files
them as results. Small `VIDA_` / `VIDF_` CSV files are also written into `MODEL_DIR` (ignored by git).

## 2. Render (any Python with numpy, a Cairo binding and ffmpeg)

```
python video_tools/render.py OUT.mp4 "Title" a.npz "Label a" [b.npz "Label b" [c.npz "Label c"]] [--tmax SECONDS] [--stills 0.25,0.5]
```

- One recording per panel (1–3). Panels share one camera; wide layouts stack top to bottom.
- `--tmax` cuts the video at that simulated time (otherwise a dull tail is trimmed automatically).
- `--stills` saves PNG frames at those fractions of the video instead of the MP4.
- Needs: `pip install numpy cairocffi imageio-ffmpeg` (Linux), or `pip install numpy pycairo imageio-ffmpeg` (Windows; pycairo includes Cairo).
  ffmpeg on the PATH is used if present.

## Example: no filter vs final filter, sequential, 30 aircraft, test seed 4

```
python video_tools/record.py ~/videos/seq_none.npz   seq 30 original model_weights alone  4
python video_tools/record.py ~/videos/seq_filter.npz seq 30 original model_weights filter 4
python video_tools/render.py ~/videos/seq.mp4 "Sequential, 30 aircraft" ~/videos/seq_none.npz "No filter" ~/videos/seq_filter.npz "Final filter"
```

On the server, set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` first and use `.venv/bin/python` for step 1.
