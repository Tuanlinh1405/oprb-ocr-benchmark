"""Reconstruct batched Qwen inference from the configuration saved with the run."""

import argparse
import csv
import json
import tarfile
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def extract_pages(region):
    target = Path("data/extracted") / region
    target.mkdir(parents=True, exist_ok=True)
    files = []
    with tarfile.open(f"data/OPRB/test/{region}/img.tar.gz", "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".jpg"):
                continue
            path = target / name
            if not path.exists():
                path.write_bytes(archive.extractfile(member).read())
            files.append(path)
    return sorted(files)


@torch.inference_mode()
def transcribe(paths, config, processor, model):
    torch.cuda.synchronize()
    start = time.perf_counter()
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    message = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": config["prompt"]},
    ]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[prompt] * len(images), images=images, padding=True, return_tensors="pt").to("cuda")
    cap = config["max_new_tokens"]
    tokens = model.generate(
        **inputs, max_new_tokens=cap, do_sample=False,
        repetition_penalty=config["repetition_penalty"],
        no_repeat_ngram_size=config["no_repeat_ngram_size"],
    )[:, inputs.input_ids.shape[1]:]
    texts = processor.batch_decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eos = model.generation_config.eos_token_id
    ends = set(eos if isinstance(eos, list) else [eos])
    lengths = [next((i + 1 for i, token in enumerate(row) if token in ends), len(row)) for row in tokens.tolist()]
    torch.cuda.synchronize()
    amortized = (time.perf_counter() - start) / len(paths)
    return zip(texts, lengths, [amortized] * len(paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Limit pages per region for a smoke run.")
    parser.add_argument("--output", type=Path, default=Path("qwen-reconstructed.csv"))
    args = parser.parse_args()
    config = json.loads(Path("outputs/qwen/run_config.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(config["model"], max_pixels=config["max_image_pixels"])
    processor.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["model"], dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0},
    ).eval()
    width = config["batch_size"]
    fields = ["category", "sample_id", "status", "prediction", "generated_tokens", "latency_sec"]
    with args.output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for region in config["categories"]:
            files = extract_pages(region)[:args.limit]
            for start in range(0, len(files), width):
                paths = files[start:start + width]
                for path, (text, length, seconds) in zip(paths, transcribe(paths, config, processor, model)):
                    writer.writerow([region, path.stem, "ok", text.strip(), length, seconds])
                file.flush()


if __name__ == "__main__":
    main()
