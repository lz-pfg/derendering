# De-rendering Kinetic Typography

Code for the paper *De-rendering Kinetic Typography: From a Text Animation Video to an Editable Animation Program*.
Given a video of animated text, the method recovers an editable animation program: string, font, size, spacing,
colours, outline, shadow, glow, per-glyph stagger, duration, easing and motion tracks. The program re-renders the
video and can be retargeted to new text.

## Layout

Run every script from this folder (the release root). Each script finds the others through one `sys.path` line.

| Folder | Contents |
|---|---|
| `renderer/` | Program format and the PIL reference renderer (`kt_render.py`); the same programs drawn by headless Chromium with CSS animations (`kt_css.py`); string generator (`textgen.py`); Lottie renderers (`render_lottie.py` uses rlottie, `render_lottieweb.py` uses lottie-web) |
| `method/` | The method. `kt_fit.py`: differentiable renderer, backward glyph tracking, exact closed-form program search (named and cubic-Bézier easings). `kt_sprite.py`: tracking with glyph sprites cut from the rest frame. `kt_font.py`: joint retrieval of the font and its variable-font instance. `kt_app.py`: layout, appearance fit and the effect-structure rule (engine detection, codec in the loop, rest frames, visibility, structure prior). `kt_delay.py`: per-glyph start times. `kt_prune.py`: track pruning. `kt_shapes.py`: the program search on shape animations. `kt_grad.py`: gradient-descent baseline. |
| `proposer/` | Qwen2.5-VL-3B fine-tuned to write the program (`train_ft.py`); zero-shot Qwen2.5-VL-7B baseline (`run_vlm.py`) |
| `datasets/` | Builders of the training data and every test set (synthetic, designer presets, in-the-wild, real Lottie, shapes, footage) |
| `evaluation/` | Scoring: program-space sets (`eval_premise.py`), designer presets (`eval_presets.py`), real Lottie sets (`eval_real.py`), shapes (`eval_shapes.py`), animation equivalence (`equiv.py`), effect confusion (`fx_confusion.py`), shard merging (`merge.py`) |
| `baselines/` | OmniLottie (`run_omni.py --max_tokens 40960`, `render_omni_last.py`), per-frame AnyText editing (`edit_baseline.py`), the static de-renderer of Shimoda et al. (`derender_run.py`, `derender_score.py`) and motion vectorization (`mvec_score.py`, with `scripts/mvec_clip.sh`) |
| `experiments/` | The analyses behind the paper's findings (list below) |
| `paper/` | Tables and figure assets generated from stored outputs (`paper_tables.py`, `supp_tables.py`, `fig_assets.py`, `fig_samples.py`) |
| `scripts/` | `run_pipeline.sh`: the full method on one clip folder |

Data and results live next to the code: `data/` (fonts and clip sets), `outputs/` (programs and scores), `results/`
(analysis summaries) and `runs/` (proposer checkpoint). Scratch videos go to `$KT_TMP` (default `/tmp`).

## Setup

```bash
pip install -r requirements.txt
PLAYWRIGHT_BROWSERS_PATH=third_party/pw_browsers playwright install chromium
```

You also need:

- **A GPU.** Needed for the method (PyTorch) and the proposer. The method takes 7–10 minutes per clip on one GPU.
- **Third-party code in `third_party/`:**
  - `lottie_web/lottie.min.js`: lottie-web 5.12.2.
  - `OmniLottie/`: https://github.com/OpenVGLab/OmniLottie, for the OmniLottie baseline only.
  - `derendering_text/`: https://github.com/CyberAgentAILab/derendering-text (weights and fonts as in its README), for the
    static de-renderer baseline only.
  - `MotionVectorization/`: https://github.com/sxzhang25/MotionVectorization-ProgramTransformation (RAFT weights as in its
    README), for the motion-vectorization baseline only.
  - `anytext/src/`: the diffusers AnyText port, `examples/research_projects/anytext` at diffusers v0.33.1, for the
    AnyText baseline only. It runs in its own environment.
- **Fonts in `data/`:**
  - `data/fonts/`: the 17 training fonts.
  - `data/fonts_unseen/`: the 41 Google Fonts of the in-the-wild sets.
  - `data/gfonts/repo/`: a clone of https://github.com/google/fonts.

Build the font index that retrieval searches (3,838 files), once at the default instance and once at the browser
instance of variable fonts:

```bash
python method/kt_font.py --build data/fonts data/gfonts/repo --index data/gfonts/index.npz
KT_VARIATION=browser python method/kt_font.py --build data/fonts data/gfonts/repo --index data/gfonts/index_browser.npz
```

## Data

All clips are 48 frames at 24 fps on a 384×160 canvas. Each `clip_XXX.mp4` comes with its ground-truth
`clip_XXX.json`. Seeds are fixed in the scripts.

| Set | Command |
|---|---|
| training (20k), validation (300) | `python datasets/make_trainset.py --n 20000 --seed 11 --out data/kt_train`; `--n 300 --seed 12 --out data/kt_val` |
| known fonts | `python datasets/make_testset.py --out data/kt_test` |
| engine shift (Chromium) | `python renderer/kt_css.py --src data/kt_test --out data/kt_test_css` |
| extrapolation | `python datasets/make_testset_wide.py --out data/kt_test_wide` |
| designer presets (animate.css 4.1.1 in `data/animate_css/`) | `python datasets/make_presets.py --out data/kt_test_preset` |
| in the wild (unseen fonts, Chromium, H.264) | `python datasets/make_wild.py --mode prog --out data/kt_wild_prog`; `--mode preset --out data/kt_wild_preset` |
| wild development | `python datasets/make_wild.py --mode prog --start 120 --n 160 --out data/kt_wild_dev`; `--start 160 --n 280 --out data/kt_wild_dev2` |
| real Lottie (MMLottie-2M) | `datasets/mmlottie_scan.py` → `mmlottie_stage2.py` → review by eye → `make_real.py` |
| real Lottie (LottieFiles) | `datasets/lottiefiles_collect.py` → `lottiefiles_stage2.py` → `lottiefiles_sheets.py` (review by eye) → `make_real_lf.py` |
| shapes, footage, background plates | `datasets/shapes_scan.py` → `make_shapes.py`; `make_footage.py` (DAVIS 2017 480p in `data/davis`); `make_plates.py mm\|lf` |

## Running the method

Train the proposer on the training set, or put the released checkpoint in `runs/ft3b/model.pt`:

```bash
python proposer/train_ft.py train --data data/kt_train --out runs/ft3b
```

Then run all stages on a clip folder:

```bash
scripts/run_pipeline.sh data/kt_wild_prog wild_prog          # add a number to run only the first n clips
```

Each stage writes its own file and starts from the one before it. The final program is `outputs/fitF_<name>.json`.

| Stage | Script | Output file |
|---|---|---|
| proposer | `proposer/train_ft.py` | `ft3b_<name>_program.json` |
| motion | `method/kt_fit.py` | `fitv1_<name>.json` |
| sprite re-tracking | `method/kt_sprite.py` | `sprite_<name>.json` |
| font retrieval | `method/kt_font.py` | `fontJ_<name>.json` |
| layout, appearance and effect structure | `method/kt_app.py` (the flags in `scripts/run_pipeline.sh` are the paper's) | `fitF_<name>.json` |

To score the final programs:

```bash
KT_VARIATION=browser python evaluation/eval_premise.py data/kt_wild_prog outputs/eval_wild_prog.json outputs/fitF_wild_prog.json none none none
KT_VARIATION=browser python evaluation/eval_presets.py data/kt_test_preset outputs/eval_preset.json outputs/fitF_preset.json
python evaluation/eval_real.py outputs/eval_real_lf.json F=outputs/fitF_real_lf.json   # KT_REAL_DIR=data/kt_real_lf
```

## Paper tables and analyses

`python paper/paper_tables.py` and `python paper/supp_tables.py` rebuild the tables from the stored outputs
(`paper/tables/*.tex`). These scripts back the analyses in the paper:

| Finding | Script |
|---|---|
| fake effects absorb residual errors | `experiments/absorption.py`, `absorption_law.py`, `evidence_stats.py` |
| effects are identifiable from the true program | `experiments/identifiability.py` |
| no acceptance threshold on pixel error separates true effects from fakes | `experiments/tempered_bound.py` (on the output of `experiments/absorption.py`) |
| held-out frames and data fission | `experiments/fission_check.py` |
| static stylised text | `experiments/generality_static.py` |
| per-glyph timing under a layout error (absorption law) | `experiments/absorb_timing.py`, `absorb_law.py`, `absorb_tracks.py`, `track_delays.py` |
| per-letter timing on real clips, shapes, footage and moving backgrounds | `experiments/oracle_timing.py`, `r7_timing.py`, `delay_fit.py`, `keyframe_fit.py`, `real_thr.py` |
| exact search vs gradient descent | `method/kt_grad.py`, `experiments/grad_tracks.py` |
| codec quality from the bitrate | `experiments/crf_rate.py` |
| engine detection | `experiments/engine_detect.py` |
| font-instance size bias | `experiments/size_bias.py` |
| the error comes from the text, not the background | `experiments/residual_split.py` |
| motion-vectorization motion model | `experiments/mv_retarget.py` |
| retargeting real designer files | `experiments/real_retarget.py` |
| effects under size, spacing, position and colour residuals; layout searched jointly; the method's own rule | `experiments/absorption_ext.py` (table: `paper/ident_table.py`) |
| static stylised text with the engine and JPEG in the loop | `experiments/absorption_static.py` |
| fresh font-disjoint wild sets | `datasets/make_font_pool2.py`, then `datasets/make_wild.py` with `KT_WILD_FONTS=fonts_unseen2 KT_WILD_SEED=8081` |
| test-font families removed from the library | `method/kt_font.py ... --exclude data/fonts_unseen --exclude_family 1` (table: `paper/fresh_table.py`) |
| static de-renderer of Shimoda et al. | `baselines/derender_run.py` (run inside its repository), `baselines/derender_score.py` |
| motion vectorization, end to end | `scripts/mvec_clip.sh`, `baselines/mvec_score.py` |

## Notes

- PIL renders are bit-exact. Headless Chromium can place text 0.25 px higher on some page loads, depending on the
  order of renders. Scoring a whole set twice gives bit-identical results. Single-clip decisions can still flip
  when a near-tie depends on such a render.
- Score Chromium-rendered sets with `KT_VARIATION=browser`, so variable fonts are measured at the instance Chromium
  draws.
- `kt_app.py --engine auto` chooses, per clip, between the PIL proxy and Chromium. Any scoring that renders with
  Chromium needs the Playwright browser installed (see Setup).
