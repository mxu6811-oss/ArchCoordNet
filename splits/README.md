# Data split

`train.txt` and `evaluation.txt` record the exact 200/40 scan-level partition
used by the released experiments. Entries are file names relative to the
corresponding `--train-dir` or `--eval-dir`.

`evaluation_historical_server_order.txt` records the filesystem enumeration
order used to reproduce the archived main-model result. Because evaluation
randomly samples 512 surface points per tooth, changing only the scan order
changes which random samples are assigned to each scan. Use this historical
manifest only when checking the archived result. `evaluation.txt` is the
canonical sorted order for new experiments.

This is an internal evaluation split of the 240 public landmark-annotated scans.
It is not the hidden Teeth3DS+ challenge test set and is not patient-independent.
The evaluation partition was also used for checkpoint selection in the reported
training protocol.
