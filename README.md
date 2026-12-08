# mgre2mask adaptive 3D vox

This standalone package converts multi-echo MRI cases, trains an adaptive 3D U-Net for mask prediction, fine-tunes it on new cases, and runs inference on one case at a time. Run the commands below from this package directory.

The network converts 6 input GRE echo magnitude images into a single mask.

Initially created for segmentation ("all tissue but lungs") of 6 echo abdominal IDEAL-IQ data with limited variability in echo timing for the purpose of quantitative susceptibility mapping. If used for different applications with greater TE variability, testing is required and further modifications of network architecture can be necessary.

This model IS NOT intended to generate multiple organ segmentation.

> **Echo count:** The current model expects six echoes per case and six corresponding TE values. For another echo count, update `input_channels` and the adaptive filter MLP's input size, then retrain or adapt the affected weights before fine-tuning. Keep TE units consistent with the data used to train the weights.

## Install

Use a Python environment with the packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your CUDA setup. Use `python <script>.py --help` for converter, fine-tuning, and inference options.

## Case files and directories

```text
training/
  case1/Data.h5
  case2/Data.h5
finetune/
  new_case1/Data.h5
  new_case2/Data.h5
data/
  inference_case/Data.h5
```

Each supervised case needs `iField` (or `iField_mag`) with shape `[H, W, D, E]`, a binary `mask` with shape `[H, W, D]`, and `TE` with shape `[E]`. Here `E` is the number of echoes. The training loader computes magnitude from `iField` patches when `iField_mag` is absent. The converter writes only `iField`, `TE`, and `mask` when the source has a mask. Inference needs `iField` and `TE`; a mask is not used at inference and is optional.

The case fiels, **`Data.h5`**, can be generated using the converter below.

## Convert MATLAB data

For one file, choose the output path explicitly:

```bash
python generate_h5.py /path/to/input/Data.mat /path/to/output/Data.h5
```

For many cases, place one `.mat` file in each immediate case subdirectory of `mat_cases/`, then run:

```bash
python generate_h5.py --batch mat_cases/ training/
python generate_h5.py --batch --fine-tune new_mat_cases/ finetune/
```

Batch mode prefers `Data.mat` in each case folder. It also accepts the sole `.mat` file if it has another name. It writes `<output>/<case>/Data.h5`. Each source needs `iField` and `TE`, plus `mask` or `Mask` for supervised use. `--fine-tune` requires a mask; `--mask-key NAME` selects another MATLAB mask variable. The converter normalizes `iField` by its maximum magnitude and checks array shapes, echo counts, and binary masks.

## Train

```bash
CUDA_VISIBLE_DEVICES=2 python train_on_multiple_cases_GPU_final.py
MAG2MASK_TRAINING_DIR=/data/mag2mask/training CUDA_VISIBLE_DEVICES=2 python train_on_multiple_cases_GPU_final.py
```

The first command reads `training/`; the second uses an external case directory. Edit the configuration near the start of `main()` in `train_on_multiple_cases_GPU_final.py` for patch size, stride, batch size, epochs, case split, augmentation, and per-level activations and dropout. The current case split is 80% training, 10% validation, and 10% test, with counts rounded down. With fewer than 10 cases, change `split_vector` so validation gets at least one case; for seven cases, `(.75, .15, .10)` gives 5 training, 1 validation, and 1 test case. The training loop needs a nonempty validation set.

Training saves the best model to `weights/weight_multi_case.pt` and its checkpoint to `weights/checkpoint_multi_case.pt`. Logs go to `logs/`.

## Fine-tune

Place at least two new masked cases under `finetune/`, then run:

```bash
CUDA_VISIBLE_DEVICES=2 python fine_tune.py --data-dir finetune --pretrained weights/checkpoint_multi_case.pt --epochs 50 --learning-rate 1e-5 --batch-size 2
```

Fine-tuning starts from the chosen base weights with a fresh optimizer and a case-level validation split. Its default patch size and stride match the base trainer. It saves `weights/weight_finetune.pt` and `weights/checkpoint_finetune.pt`; logs go to `logs_finetune/`. Use `--patch-size D H W`, `--stride D H W`, and `--validation-fraction` to adjust the run.

## Inference

```bash
python inference.py data/inference_case/Data.h5 --weights weights/weight_multi_case.pt -o results/case_base.mat
python inference.py data/inference_case/Data.h5 --weights weights/weight_finetune.pt -o results/case_finetuned.mat
python inference.py data/inference_case/Data.h5 -o results/case_cpu.mat --cpu
```

`--weights` selects which trained model to use; omitting it selects the base weights. Both raw weights and checkpoints are accepted. Inference writes a MATLAB file containing `reconstructed` and `Mask`. It processes one case per command. The model configuration is stored in checkpoints and in a `.config.json` companion beside newly saved raw weights; keep that companion with its raw weight file when moving it.

## Weights

Weights and checkpoints are not shared with this repository. Please contact me if you have a reasonable request. 
