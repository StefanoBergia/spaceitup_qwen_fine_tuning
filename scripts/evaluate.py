"""Evaluate a model (base or base+LoRA adapter) on the held-out eval split.

GPU (via sbatch, see slurm/eval.sbatch):
    uv run scripts/evaluate.py --tag base                                  # zero-shot baseline
    uv run scripts/evaluate.py --adapter outputs/runs/lora_train_500/adapter --tag lora_500

Quick CPU sanity check (slow — use --max-samples):
    uv run scripts/evaluate.py --tag base --max-samples 2

Writes to outputs/eval/<tag>/:
    predictions.json — per-sample: prompt id, generated text, parsed waypoints, metrics
    metrics.json     — aggregate: parse rate, in-range rate, waypoint errors (mean/median)

Decoding is greedy by default (deterministic; the canonical result). Pass --seed to draw ONE
sampled answer per image (temperature/top-p/top-k below) — the run then lands in
<tag>/seeds/seed<k>/ so the greedy result stays untouched, and several seeds can be compared
with rover_vlm.consistency to measure how much the output moves for the same image:
    uv run scripts/evaluate.py --task habitat --tag habitat_train_full --adapter ... --seed 1

Instruction-conditioned sets (data/prepared_habitat_instr_v1/eval_*.json) get an "instruction"
block in metrics.json: pair success (both instructions of a frame followed) and follow rate.

All models are evaluated on the same fixed eval split (data/prepared/eval.json), so
tags are directly comparable; scripts/compare_evals.py builds the scaling table/plot.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from rover_vlm.eval import (
    aggregate_choice_metrics,
    aggregate_metrics,
    aggregate_habitat_metrics,
    aggregate_instruction_metrics,
    aggregate_twoway_metrics,
    wrong_side_metrics,
    choice_metrics,
    habitat_metrics,
    normalize_prediction,
    parse_choice_answer,
    parse_path_answer,
    parse_waypoints,
    trajectory_metrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = REPO_ROOT / "data" / "sharerobot" / "trajectory"
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-2B"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HF base model repo id")
    p.add_argument("--adapter", type=Path, default=None, help="LoRA adapter dir; omit for base model")
    p.add_argument("--tag", required=True, help="name for outputs/eval/<tag>/")
    p.add_argument("--task", choices=["sharerobot", "habitat", "choice"], default="sharerobot")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "eval")
    p.add_argument("--eval-file", type=Path, default=REPO_ROOT / "data/prepared/eval.json")
    p.add_argument("--batch-size", type=int, default=8)
    # base model tends to answer in verbose grounding-JSON (~20 tokens/point), so
    # leave headroom; fine-tuned outputs are ~10 tokens/point. A thinking model also
    # spends ~100 words on the trace, so bump this when --enable-thinking is set.
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--enable-thinking", action="store_true",
                   help="render the generation prompt with an OPEN <think> block so a "
                        "trace-trained adapter reasons before answering. Required to eval "
                        "an adapter trained by scripts/prepare_habitat_traces.py; leave off "
                        "for plain (answer-only) adapters and the base model.")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=None,
                   help="draw a SAMPLED answer with this RNG seed (implies do_sample) and write "
                        "to <tag>/seeds/seed<k>/. Omit for greedy decoding at <tag>/.")
    # Qwen's recommended non-thinking sampling settings; applied identically to traced and
    # plain adapters so a spread comparison between them is fair.
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=20)
    return p.parse_args()


def run_out_dir(out_dir: Path, tag: str, seed: int | None) -> Path:
    """Greedy runs own <out-dir>/<tag>/; seeded draws nest under it so they never clobber."""
    base = out_dir / tag
    return base if seed is None else base / "seeds" / f"seed{seed}"


def generation_kwargs(seed, temperature, top_p, top_k) -> dict:
    """generate() decoding args: greedy unless a seed is given, then sampling."""
    if seed is None:
        return {"do_sample": False}
    if temperature <= 0:
        raise ValueError("--seed draws a sample, which needs --temperature > 0")
    return {"do_sample": True, "temperature": temperature, "top_p": top_p, "top_k": top_k}


def build_messages(prompt: str, image: Image.Image) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def main() -> None:
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    # bf16 on Ampere+ (A100); Turing cards (RTX 2080 Ti) have no bf16 kernels -> fp16.
    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    device = "cuda" if use_cuda else "cpu"
    gen_kwargs = generation_kwargs(args.seed, args.temperature, args.top_p, args.top_k)
    print(f"tag={args.tag} model={args.model_id} adapter={args.adapter} device={device} "
          f"seed={args.seed} decoding={gen_kwargs}")

    processor = AutoProcessor.from_pretrained(args.model_id)
    processor.tokenizer.padding_side = "left"  # decoder-only batched generation
    model = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=dtype).to(device)
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    records_in = json.loads(args.eval_file.read_text())
    if args.max_samples:
        records_in = records_in[: args.max_samples]
    print(f"eval samples: {len(records_in)} (from {args.eval_file.name})")

    results = []
    t0 = time.time()
    for start in range(0, len(records_in), args.batch_size):
        chunk = records_in[start : start + args.batch_size]
        images, texts, gts = [], [], []
        for rec in chunk:
            image = Image.open(IMAGE_ROOT / rec["image"][0]).convert("RGB")
            prompt = rec["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "")
            images.append(image)
            texts.append(
                processor.apply_chat_template(
                    build_messages(prompt, image), tokenize=False, add_generation_prompt=True,
                    enable_thinking=args.enable_thinking,
                )
            )
            # choice scoring needs the accepted set, which the answer string can't carry
            if args.task == "choice":
                gts.append(rec["choice_meta"])
            elif args.task == "habitat":
                # through the same parser as the prediction, so a round-3 answer (path
                # only, goal = path[-1]) and a round-1/2 one (explicit goal key) both
                # arrive as {"path", "goal"} and every metric stays field-for-field
                gts.append(parse_path_answer(rec["conversations"][1]["value"]))
            else:
                gts.append(json.loads(rec["conversations"][1]["value"]))

        batch = processor(text=texts, images=images, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            if args.seed is not None:
                # seed per batch (not once per run) so a draw for a given image does not
                # depend on how many batches ran before it
                torch.manual_seed(args.seed * 1_000_003 + start)
            out = model.generate(**batch, max_new_tokens=args.max_new_tokens, **gen_kwargs)
        new_tokens = out[:, batch["input_ids"].shape[1] :]
        decoded = processor.batch_decode(new_tokens, skip_special_tokens=True)

        for rec, gt, text in zip(chunk, gts, decoded):
            if args.task == "choice":
                parsed = parse_choice_answer(text)
                # unlike the other tasks, score even an unparseable answer: a missing
                # choice is a wrong choice, and accuracy must not be inflated by drops
                metrics = choice_metrics(parsed, gt)
                rescaled = False
            elif args.task == "habitat":
                parsed = parse_path_answer(text)
                metrics = habitat_metrics(parsed, gt) if parsed else None
                rescaled = False
            else:
                parsed = parse_waypoints(text)
                if parsed:
                    # score per-mille-style outputs (base model habit) charitably;
                    # in_range_rate still records raw convention adherence
                    scored, rescaled = normalize_prediction(parsed)
                    metrics = trajectory_metrics(scored, gt)
                else:
                    metrics, rescaled = None, False
            row = {
                "id": rec["id"],
                "generated": text,
                "parsed": parsed,
                "rescaled": rescaled,
                "gt": gt,
                "metrics": metrics,
            }
            # carried through so results can be sliced by source/scene downstream
            if "habitat_meta" in rec:
                row["habitat_meta"] = rec["habitat_meta"]
            results.append(row)
        done = start + len(chunk)
        print(f"  {done}/{len(records_in)} ({(time.time() - t0) / done:.2f}s/sample)", flush=True)

    aggregators = {
        "choice": aggregate_choice_metrics,
        "habitat": aggregate_habitat_metrics,
        "sharerobot": aggregate_metrics,
    }
    summary = aggregators[args.task](results)
    if args.task == "habitat":
        # instruction-conditioned eval sets (prepare_habitat_instr.py) carry the other
        # side's route; score whether the model followed the instruction it was given
        instr = aggregate_instruction_metrics(results)
        if instr is not None:
            summary["instruction"] = instr
        twoway = aggregate_twoway_metrics(results)
        if twoway is not None:
            summary["twoway"] = twoway
        probe = wrong_side_metrics(results)
        if probe is not None:
            summary["wrong_side"] = probe
    summary["tag"] = args.tag
    summary["model_id"] = args.model_id
    summary["adapter"] = str(args.adapter) if args.adapter else None
    summary["decoding"] = {"seed": args.seed, **gen_kwargs}

    out_dir = run_out_dir(args.out_dir, args.tag, args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(json.dumps(results, indent=1))
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
