# ArchCoordNet

Code for full-arch context-aware 3D tooth landmark detection and the
landmark-derived mesiodistal crown-width experiment.

## Important evaluation scope

The released 200/40 partition is an internal scan-level split of the 240 public
landmark-annotated Teeth3DS+ scans. It is not the benchmark's hidden challenge
test set and is not patient-independent. The same 40-scan partition was used for
checkpoint selection in the reported training protocol, so its scores are
model-selection results rather than an independent generalization estimate.

Published baseline values in the paper are literature results reproduced from
ToothLDNet. They were not obtained by retraining the competing methods in this
repository. Their threshold grids and Chamfer-distance implementations may
differ from the in-house ArchCoordNet evaluation.

## Repository layout

```text
config/                 model and preprocessing constants
data_load/              loaders for preprocessed `.npy` arch samples
model_new2/             ArchCoordNet model and losses
revision_analysis/      crown-width analysis scripts
splits/                 exact 200/40 file-name manifests
train.py                training and checkpoint-selection entry point
evaluate.py             deterministic landmark evaluation entry point
evaluation.py           mAP, mAR, grouped metrics, and CD implementation
```

## Environment

The experiments were run with Python 3.10 and CUDA-enabled PyTorch.

```bash
conda env create -f environment.yml
conda activate archcoordnet
```

Alternatively, install a CUDA-compatible PyTorch build first and run:

```bash
pip install -r requirements.txt
```

## Preprocessed data format

The repository does not redistribute Teeth3DS+ data or derived samples. Obtain
the dataset under its original terms. The current inputs start at the
preprocessed per-arch files; the original scan-to-NPY preprocessing pipeline
is not included.

Each preprocessed `.npy` file must contain a pickled Python dictionary. Load
only trusted files. Both the landmark list shown below and a dictionary indexed
by landmark ID are accepted:

```python
{
    tooth_slot: [
        [(landmark_class, [x, y, z]), ...],
        [[x, y, z], ...],  # tooth surface points
    ],
    ...,
}
```

`tooth_slot` is an integer or integer-like string from 1 to 16. The supported
classes are `Mesial`, `Distal`, `InnerPoint`, `OuterPoint`, `FacialPoint`, and
`Cusp`. The inherited preprocessing protocol retains five fixed slots and at
most five cusp slots per tooth; teeth with more than ten total annotations are
excluded by the loader.

Recommended layout:

```text
TLDETR_data_train/
  train/       # 200 .npy files
  test/        # 40 .npy files
```

The exact file names are recorded in `splits/train.txt` and
`splits/evaluation.txt`.

## Sanity checks

```bash
python train.py --help
python evaluate.py --help
python tools/smoke_test.py
```

The smoke test runs a CPU forward pass and verifies the prediction shapes. It
does not validate numerical equivalence to a released checkpoint. When `timm`
is installed, the model uses the original `timm` ViT block implementation;
otherwise a state-dict-compatible local fallback is used. Use CUDA and the
original dependency versions for comparison with the historical results.

## Training

The release entry point follows the 151-epoch schedule and evaluates the
40-scan internal partition every 20 epochs starting at epoch 60. It fixes the
file order and evaluation seed and steps the scheduler after training each
epoch, so it is not a bit-for-bit replay of the archived training program:

```bash
python train.py \
  --train-dir /path/to/TLDETR_data_train/train \
  --eval-dir /path/to/TLDETR_data_train/test \
  --train-manifest splits/train.txt \
  --eval-manifest splits/evaluation.txt \
  --run-dir outputs/main_seed1 \
  --epochs 151 \
  --seed 1 \
  --eval-seed 20260004
```

The run directory contains `run_config.json`, `console.log`, `best.pth`,
`final_model.pth`, and `final_metrics.json`. The best checkpoint is selected by
the mean of six-class mAP and six-class mAR on the internal evaluation split.

For cusp candidate-slot sensitivity, rerun with `--candidate-slots 5`, `10`,
or `50`, keeping the split, retained annotations and seed fixed. Use a separate
run directory for each setting and compare the `final_model.pth` checkpoints at
the same evaluation seed. The release does not provide switches for every
historical ablation variant.

Loss ablations use `--fixed-coordinate-loss`,
`--fixed-classification-loss`, `--matched-coordinate-loss`,
`--matched-classification-loss`, and `--heatmap-loss`. Coordinate-loss choices
are `wing` and `smooth-l1`; classification-loss choices are `focal` and `bce`.
Change only one option per run and retain the default values for the others.

Encoder ablations use `--local-encoder` and `--global-encoder`. Head ablations
use `--head-design shared`, `per-tooth`, `per-landmark`, or `fixed-matched`.
Augmentation ablations use `--tooth-drop`, `--tooth-rotation`, and
`--global-rotation`. All switches default to the complete main configuration.
The complete 13-run corrected ablation queue can be launched with
`tools/run_ablation_suite.py`; it reuses a supplied main-model evaluation as
the complete-model row and writes incremental JSON and CSV summaries.

## Fixed-seed evaluation

To reproduce the archived main-model evaluation, use the historical manifest
and the checkpoint identified by SHA256 in `checkpoints/README.md`:

```bash
python evaluate.py \
  --checkpoint /path/to/checkpoint.pth \
  --data-dir /path/to/TLDETR_data_train/test \
  --manifest splits/evaluation_historical_server_order.txt \
  --seed 20260004 \
  --metric-protocol legacy-0.0-2.9 \
  --output outputs/evaluation.json
```

The expected output is recorded in
`reference_results/historical_evaluation.json`: six-class mAP 76.7611%,
six-class mAR 60.2397%, and BS-CD 1.2132 mm. The grouped four-category values
are 76.5740% mAP and 60.0761% mAR. These archived values used the historical
0.0--2.9 mm threshold grid. The default and manuscript-facing protocol is now
the official 0.1--3.0 mm grid. For new experiments, omit `--metric-protocol`,
use the canonical sorted `splits/evaluation.txt`, and report that manifest
explicitly.

The script reports:

- six-class macro mAP and mAR;
- four-group mAP and mAR for comparison with the ToothLDNet table;
- fixed-branch and matched-cusp branch distances;
- `BS-CD = fixed_CD + matched_CD`, matching the paper and released code;
- a combined-set CD retained only as an additional diagnostic.

Evaluation samples 512 surface points per tooth. The `--seed` argument fixes
that sampling for the same file order. CPU smoke tests do not establish that
the exact numbers in the paper have been reproduced. For a new independent
evaluation, use a validation set for checkpoint selection and pass the held-out
test set only to `evaluate.py` after the model is fixed.

The archived evaluation enumerated files with the filesystem-dependent order
returned by `os.listdir`. The supplied manifest establishes a portable order
for future runs. A reconstructed historical-order manifest must be retained
with the corresponding result. The loader also preserves the archived random
number consumption order by sampling a tooth before applying the annotation
capacity filter; changing this order changes later sampled point sets even
when the evaluation seed is unchanged.

## Heatmap supervision

Training uses a point-aligned Gaussian target around each annotated landmark.
The target weight remains attached to the sampled point from which its distance
was computed, and the loss supervises the per-point score branch that is used
for feature weighting. Earlier archived checkpoints were trained with a pooled
512-output auxiliary head and independently sorted target weights. That head is
ignored when an archived checkpoint is loaded for inference. Because the fix
changes the training gradients, results claimed for the corrected model require
new training; archived checkpoints remain useful only for historical comparison
and metric-protocol re-evaluation.

## Crown-width analysis

First export fixed-landmark predictions in the original mesh coordinates. The
original data directory must contain a folder per evaluation scan (for example
`014ZTUSK_upper/`), with tooth meshes named `<tooth_id>.obj` and corresponding
landmark annotations named `<tooth_id>.json`. The exporter expects matching
mesh vertex order between the original and preprocessed tooth surfaces. It
samples surface points with a fixed seed derived from the scan ID and snaps
fixed-landmark predictions to the tooth surface before converting coordinates.

```bash
python revision_analysis/export_crown_width_predictions.py \
  --checkpoint /path/to/checkpoint.pth \
  --data-dir /path/to/TLDETR_data_train/test \
  --original-data-dir /path/to/original_scans \
  --manifest splits/evaluation.txt \
  --output-dir outputs/crown_width/predictions
```

Then run the analysis against the original annotation JSON directories:

```bash
python revision_analysis/crown_width_eval.py \
  --data-dir /path/to/original_scans \
  --test-dir /path/to/TLDETR_data_train/test \
  --prediction-dir outputs/crown_width/predictions \
  --csv-out outputs/crown_width/per_arch_errors.csv
```

To summarize errors by FDI tooth position, run
`revision_analysis/crown_width_by_position.py` with the same directories.

## Model/implementation note

The model uses the fixed 16-slot tooth sequence to align inputs, masks, and
outputs. Global context is encoded from tooth-centroid tokens and directly used
as the condition for local feature modulation. The released implementation does
not add a separate tooth-order embedding.

## Checkpoints and license

If the authors make weights public, add each confirmed checkpoint's download
URL, SHA256 checksum and experimental role to `checkpoints/README.md`. A
repository license has intentionally not been chosen here. Before publishing,
confirm institutional approval and retain any applicable third-party code
notices.
