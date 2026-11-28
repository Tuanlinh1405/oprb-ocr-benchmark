# OPRB OCR benchmark

Reproducibility artifacts for *Evaluating Lightweight Vision-Language and OCR Models on Occluded Document Images*, by Bui Trong Tuan Linh (HCMUS). The benchmark covers 9,000 test pages from [OPRB](https://huggingface.co/datasets/kpurkayastha/OPRB) at revision `c7ab9fdf2bf33f297bba62e4842d3e5094d11ec2`.

| System | Inference code | Recorded output and configuration |
| --- | --- | --- |
| Qwen2.5-VL-3B-Instruct | [Batched inference reconstructed from the saved configuration](scripts/run_qwen.py) | [Predictions (CSV.gz)](outputs/qwen/per_image_results.csv.gz), [run configuration](outputs/qwen/run_config.json) |
| SmolVLM-500M-Instruct | [Notebook for the full RTX PRO 6000 run](notebooks/smolvlm.ipynb) | [Full output (ZIP)](outputs/smolvlm/kaggle-output.zip), [run configuration](outputs/smolvlm/run_config.json), [6,861-page resume checkpoint](outputs/smolvlm/resume-6861.jsonl.gz) |
| RapidOCR | [Notebook](notebooks/rapidocr.ipynb) | [Output (ZIP)](outputs/rapidocr/kaggle-output.zip), [run configuration](outputs/rapidocr/run_config.json) |
| OnnxTR | [Notebook](notebooks/onnxtr.ipynb) | [Output (ZIP)](outputs/onnxtr/kaggle-output.zip), [run configuration](outputs/onnxtr/run_config.json) |
| Tesseract | [Notebook](notebooks/tesseract.ipynb) | [Output (ZIP)](outputs/tesseract/kaggle-output.zip), [run configuration](outputs/tesseract/run_config.json) |

The prediction files are from the recorded runs. The Qwen inference script reconstructs the saved setup. The original batch notebook was unavailable, so a rerun can differ in details such as page order and timing. The native Qwen CSV and summaries retain the original metrics. The report uses [the harmonized scores](outputs/scores.json), which recompute Qwen's errors against the same layout-filtered reference as the other systems.

## Recompute the report metrics

Run from the repository root with Python 3.12. Scoring the saved predictions works on CPU.

```sh
python -m pip install huggingface_hub rapidfuzz==3.14.6
python scripts/download_data.py
python scripts/score.py
python scripts/analyze_errors.py
```

The scoring script writes micro WER, CER, token precision, recall, F1 and mean seconds per page to [scores.json](outputs/scores.json), with results for the full test set, each region and each artifact type. Score rows contain page count, WER, CER, precision, recall, F1 and seconds per page, in that order. Error rates and token scores use percentages. [revision_stats.json](outputs/revision_stats.json) records edit counts, token recovery and the paired bootstrap interval. Scoring excludes layout markers and uses NFKC, case folding and collapsed whitespace.

## Rerun inference

- **CPU OCR.** Run the notebooks from the repository root on a Linux Jupyter host with internet access. Outside Kaggle, each notebook keeps checkpoints locally and can download the public dataset. The Tesseract notebook uses the Tesseract command-line engine.
- **SmolVLM.** Run `python scripts/download_data.py gt img`. Download the [model snapshot](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/tree/467bdba534fd119c02b62158b2c89c2d9927c539) to a local directory. Set `OPRB_ROOT` in the notebook to the absolute path of `data/OPRB`, `MODEL_DIR_OVERRIDE` to the snapshot path, and `RESUME_CHECKPOINT` to the absolute path of `outputs/smolvlm/resume-6861.jsonl.gz`. Keep `REQUIRE_RESUME=True` to reproduce the continuation. Use an NVIDIA GPU with bfloat16 support, PyTorch `2.11.0+cu130`, Transformers `5.20.2`, Pillow and RapidFuzz.
- **Qwen.** Run `python scripts/download_data.py img`. With CUDA-enabled PyTorch `2.11.0+cu130`, Transformers `5.20.2`, Accelerate and Pillow installed, run `python scripts/run_qwen.py --limit 16` for a smoke run. Omit `--limit` and choose a fresh `--output` path for the full test set.
- **Clean-page control.** Run `python scripts/download_data.py gt img img_gt`. Save the [Tesseract fast English weights, tag 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/blob/4.1.0/eng.traineddata) as `weights/eng.traineddata`. Install `tesserocr==2.13.0` and Pillow with a Tesseract 5.5.4 runtime and run `python scripts/clean_control.py`. [The saved results](outputs/clean_stats.json) give WER and CER for the 36 clean/occluded pairs.

The [OPRB dataset card](https://huggingface.co/datasets/kpurkayastha/OPRB) describes the six artifacts and credits DocBank. See [Li et al., COLING 2020](https://aclanthology.org/2020.coling-main.82/), [Bai et al., 2025](https://arxiv.org/abs/2502.13923) and [Marafioti et al., 2025](https://arxiv.org/abs/2504.05299).
