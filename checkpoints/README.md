# Checkpoints

Model weights are not included. If distributing weights is approved, add the
download URL, SHA256, epoch and experimental role (main results or downstream
measurement) for each checkpoint. Different experiments may use different
checkpoints.

The evaluation script accepts historical checkpoints whose model state is stored
under the `model1` key. The unused all-zero parameters from the historical
tooth-order-embedding stub are ignored when loading those checkpoints. A
checkpoint with a nonzero tooth-order embedding is rejected because the
released model does not use it.

Historical `heatmap_head.*` parameters are also ignored. They belong to the
pooled auxiliary heatmap implementation and do not affect inference. Corrected
training supervises the point-score branch directly and therefore requires a
new checkpoint.

Do not publish a checkpoint just because its file name is `best.pth`. A valid
main-model checkpoint must pass the strict load performed by `evaluate.py`;
older partial checkpoints that omit the local and global Transformer encoders
are structurally incompatible.

## Archived experiment provenance

The epoch-150 main-result checkpoint reproduced by `evaluate.py` has SHA256:

```text
212f505dffa06c4302b26a7038538c20269e52d72e4fe4ba994d84fb85fc3d50
```

With `splits/evaluation_historical_server_order.txt` and evaluation seed
20260004, it produces the metrics stored in
`reference_results/historical_evaluation.json`.

The crown-width result reported in the revised manuscript was generated with
the epoch-150 `final_model1.pth` checkpoint whose SHA256 is:

```text
7913c5f92f38d4ae320f62aaa2cbdd4e9909a12243b05694273ece94afe38c4a
```

This identifier records provenance; it is not a download link. Do not relabel
this downstream-analysis checkpoint as the main-result checkpoint.
