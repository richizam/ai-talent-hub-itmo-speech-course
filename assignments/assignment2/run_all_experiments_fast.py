"""
Fast experiment runner for Assignment 2.

Two intended modes:
1. Windows + CUDA:
   python run_all_experiments_fast.py --precompute-only --device cuda
2. WSL/Linux with kenlm installed:
   python run_all_experiments_fast.py --use-cache
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import jiwer
import torch
import torchaudio

try:
    import kenlm
except ImportError:
    kenlm = None


LIBRI = Path("data/librispeech_test_other/manifest.csv")
EARN = Path("data/earnings22_test/manifest.csv")
LM_3GRAM = Path("lm/3-gram.pruned.1e-7.arpa.gz")
LM_4GRAM = Path("lm/4-gram.arpa.gz")
LM_FINANCIAL = Path("lm/financial-3gram.arpa.gz")


def _log_add(a: float, b: float) -> float:
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment.")
    return device


def load_manifest(path: Path, limit: int | None = None):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return rows[:limit] if limit else rows


def cache_path_for(cache_dir: Path, manifest_path: Path, limit: int | None) -> Path:
    stem = manifest_path.parent.name
    if limit:
        stem = f"{stem}_limit{limit}"
    return cache_dir / f"{stem}_logits.pt"


def precompute_logits(samples, model_name: str, device: torch.device, batch_size: int):
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    print(f"  Loading model {model_name} on {device}...", flush=True)
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
    model.eval()

    logits_list = []
    refs = []
    paths = []
    started = time.time()
    print(f"  Computing logits for {len(samples)} samples with batch_size={batch_size}...", flush=True)

    for start in range(0, len(samples), batch_size):
        batch_rows = samples[start:start + batch_size]
        waveforms = []
        sample_lengths = []
        for row in batch_rows:
            audio, sample_rate = torchaudio.load(row["path"])
            if sample_rate != 16000:
                raise ValueError(f"Expected 16 kHz audio, got {sample_rate} for {row['path']}")
            if audio.ndim == 2 and audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            waveform = audio.squeeze(0).numpy()
            waveforms.append(waveform)
            sample_lengths.append(len(waveform))
            refs.append(row["text"].strip().lower())
            paths.append(row["path"])

        inputs = processor(
            waveforms,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        input_values = inputs.input_values.to(device)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
            frame_lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).tolist()
            model_kwargs = {"attention_mask": attention_mask}
        else:
            raw_lengths = torch.tensor(sample_lengths, device=device)
            frame_lengths = model._get_feat_extract_output_lengths(raw_lengths).tolist()
            model_kwargs = {}

        with torch.inference_mode():
            logits_batch = model(input_values, **model_kwargs).logits.float().cpu()

        for logits, frame_length in zip(logits_batch, frame_lengths):
            logits_list.append(logits[: int(frame_length)].contiguous())

        processed = start + len(batch_rows)
        elapsed = time.time() - started
        print(f"    [{processed}/{len(samples)}] {elapsed:.1f}s", flush=True)

    vocab = {i: c for c, i in processor.tokenizer.get_vocab().items()}
    word_delim = processor.tokenizer.word_delimiter_token
    payload = {
        "manifest": str(samples[0]["path"]) if samples else "",
        "logits": logits_list,
        "refs": refs,
        "paths": paths,
        "vocab": vocab,
        "blank_id": processor.tokenizer.pad_token_id,
        "word_delim": word_delim,
        "word_delim_id": processor.tokenizer.convert_tokens_to_ids(word_delim),
    }
    print(f"  Logits ready in {time.time() - started:.1f}s", flush=True)
    return payload


def load_or_create_cache(
    manifest_path: Path,
    cache_dir: Path,
    limit: int | None,
    use_cache: bool,
    model_name: str,
    device: torch.device,
    batch_size: int,
):
    cache_path = cache_path_for(cache_dir, manifest_path, limit)
    if use_cache and cache_path.exists():
        print(f"Loading cache {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu"), cache_path

    samples = load_manifest(manifest_path, limit)
    payload = precompute_logits(samples, model_name=model_name, device=device, batch_size=batch_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"Saved cache to {cache_path}", flush=True)
    return payload, cache_path


def ids_to_text(token_ids, vocab, word_delim):
    text = "".join(vocab[i] for i in token_ids)
    return text.replace(word_delim, " ").strip().lower()


def greedy_decode_logits(logits, blank_id, vocab, word_delim, temperature=1.0):
    log_probs = torch.log_softmax(logits / temperature, dim=-1)
    best_ids = torch.argmax(log_probs, dim=-1).tolist()
    collapsed = []
    prev = None
    for token_id in best_ids:
        if token_id != prev:
            if token_id != blank_id:
                collapsed.append(token_id)
            prev = token_id
    return ids_to_text(collapsed, vocab, word_delim)


def beam_search_logits(logits, blank_id, vocab, word_delim, beam_width=10, temperature=1.0):
    import heapq

    neg_inf = float("-inf")
    log_probs = torch.log_softmax(logits / temperature, dim=-1)
    time_steps, vocab_size = log_probs.shape
    beams = {(): (0.0, neg_inf)}

    for step in range(time_steps):
        new_beams = {}
        frame = log_probs[step]
        for prefix, (prob_blank, prob_non_blank) in beams.items():
            total = _log_add(prob_blank, prob_non_blank)
            blank_score = frame[blank_id].item()
            next_prob_blank = total + blank_score
            if prefix in new_beams:
                old_blank, old_non_blank = new_beams[prefix]
                new_beams[prefix] = (_log_add(old_blank, next_prob_blank), old_non_blank)
            else:
                new_beams[prefix] = (next_prob_blank, neg_inf)

            for token_id in range(vocab_size):
                if token_id == blank_id:
                    continue

                token_score = frame[token_id].item()
                if prefix and token_id == prefix[-1]:
                    extended_prefix = prefix + (token_id,)
                    next_prob_non_blank = prob_blank + token_score
                    if extended_prefix in new_beams:
                        old_blank, old_non_blank = new_beams[extended_prefix]
                        new_beams[extended_prefix] = (
                            old_blank,
                            _log_add(old_non_blank, next_prob_non_blank),
                        )
                    else:
                        new_beams[extended_prefix] = (neg_inf, next_prob_non_blank)

                    collapse_prob = prob_non_blank + token_score
                    old_blank, old_non_blank = new_beams[prefix]
                    new_beams[prefix] = (old_blank, _log_add(old_non_blank, collapse_prob))
                else:
                    extended_prefix = prefix + (token_id,)
                    next_prob_non_blank = total + token_score
                    if extended_prefix in new_beams:
                        old_blank, old_non_blank = new_beams[extended_prefix]
                        new_beams[extended_prefix] = (
                            old_blank,
                            _log_add(old_non_blank, next_prob_non_blank),
                        )
                    else:
                        new_beams[extended_prefix] = (neg_inf, next_prob_non_blank)

        scored = []
        for prefix, (prob_blank, prob_non_blank) in new_beams.items():
            scored.append((_log_add(prob_blank, prob_non_blank), prefix, prob_blank, prob_non_blank))

        top = heapq.nlargest(beam_width, scored, key=lambda item: item[0])
        beams = {prefix: (prob_blank, prob_non_blank) for _, prefix, prob_blank, prob_non_blank in top}

    results = []
    for prefix, (prob_blank, prob_non_blank) in beams.items():
        results.append((list(prefix), _log_add(prob_blank, prob_non_blank)))
    results.sort(key=lambda item: item[1], reverse=True)
    return results


def beam_lm_logits(
    logits,
    blank_id,
    vocab,
    word_delim,
    word_delim_id,
    lm_model,
    beam_width=10,
    alpha=0.5,
    beta=0.0,
    temperature=1.0,
):
    import heapq

    neg_inf = float("-inf")
    log_probs = torch.log_softmax(logits / temperature, dim=-1)
    time_steps, vocab_size = log_probs.shape
    beams = {(): (0.0, neg_inf, 0.0, 0, "")}

    for step in range(time_steps):
        new_beams = {}
        frame = log_probs[step]
        for prefix, (prob_blank, prob_non_blank, lm_score, num_words, text) in beams.items():
            total = _log_add(prob_blank, prob_non_blank)
            blank_score = frame[blank_id].item()
            next_prob_blank = total + blank_score
            if prefix in new_beams:
                old = new_beams[prefix]
                new_beams[prefix] = (_log_add(old[0], next_prob_blank), old[1], old[2], old[3], old[4])
            else:
                new_beams[prefix] = (next_prob_blank, neg_inf, lm_score, num_words, text)

            for token_id in range(vocab_size):
                if token_id == blank_id:
                    continue

                token_score = frame[token_id].item()
                if prefix and token_id == prefix[-1]:
                    extended_prefix = prefix + (token_id,)
                    next_prob_non_blank = prob_blank + token_score
                    next_lm_score = lm_score
                    next_num_words = num_words
                    next_text = text
                    if token_id == word_delim_id:
                        candidate = ids_to_text(list(extended_prefix), vocab, word_delim)
                        next_lm_score = lm_model.score(candidate, bos=True, eos=False)
                        next_num_words = len(candidate.split())
                        next_text = candidate

                    if extended_prefix in new_beams:
                        old = new_beams[extended_prefix]
                        new_beams[extended_prefix] = (
                            old[0],
                            _log_add(old[1], next_prob_non_blank),
                            old[2],
                            old[3],
                            old[4],
                        )
                    else:
                        new_beams[extended_prefix] = (
                            neg_inf,
                            next_prob_non_blank,
                            next_lm_score,
                            next_num_words,
                            next_text,
                        )

                    collapse_prob = prob_non_blank + token_score
                    old = new_beams[prefix]
                    new_beams[prefix] = (old[0], _log_add(old[1], collapse_prob), old[2], old[3], old[4])
                else:
                    extended_prefix = prefix + (token_id,)
                    next_prob_non_blank = total + token_score
                    next_lm_score = lm_score
                    next_num_words = num_words
                    next_text = text
                    if token_id == word_delim_id:
                        candidate = ids_to_text(list(extended_prefix), vocab, word_delim)
                        next_lm_score = lm_model.score(candidate, bos=True, eos=False)
                        next_num_words = len(candidate.split())
                        next_text = candidate

                    if extended_prefix in new_beams:
                        old = new_beams[extended_prefix]
                        new_beams[extended_prefix] = (
                            old[0],
                            _log_add(old[1], next_prob_non_blank),
                            old[2],
                            old[3],
                            old[4],
                        )
                    else:
                        new_beams[extended_prefix] = (
                            neg_inf,
                            next_prob_non_blank,
                            next_lm_score,
                            next_num_words,
                            next_text,
                        )

        scored = []
        for prefix, (prob_blank, prob_non_blank, lm_score, num_words, text) in new_beams.items():
            acoustic_score = _log_add(prob_blank, prob_non_blank)
            combined = acoustic_score + alpha * lm_score + beta * num_words
            scored.append((combined, prefix, prob_blank, prob_non_blank, lm_score, num_words, text))

        top = heapq.nlargest(beam_width, scored, key=lambda item: item[0])
        beams = {
            prefix: (prob_blank, prob_non_blank, lm_score, num_words, text)
            for _, prefix, prob_blank, prob_non_blank, lm_score, num_words, text in top
        }

    best_text = None
    best_score = neg_inf
    for prefix, (prob_blank, prob_non_blank, _, _, _) in beams.items():
        acoustic_score = _log_add(prob_blank, prob_non_blank)
        final_text = ids_to_text(list(prefix), vocab, word_delim)
        lm_score = lm_model.score(final_text, bos=True, eos=True)
        num_words = len(final_text.split())
        combined = acoustic_score + alpha * lm_score + beta * num_words
        if combined > best_score:
            best_score = combined
            best_text = final_text

    return best_text


def lm_rescore_beams(beam_hyps, vocab, word_delim, lm_model, alpha=0.5, beta=0.0):
    best_text = None
    best_score = float("-inf")
    for token_ids, acoustic_log_prob in beam_hyps:
        text = ids_to_text(token_ids, vocab, word_delim)
        lm_score = lm_model.score(text, bos=True, eos=True)
        num_words = len(text.split())
        combined = acoustic_log_prob + alpha * lm_score + beta * num_words
        if combined > best_score:
            best_score = combined
            best_text = text
    return best_text


def compute_metrics(refs, hyps):
    return {
        "wer": jiwer.wer(refs, hyps),
        "cer": jiwer.cer(refs, hyps),
    }


def print_metrics(label, metrics, started_at):
    elapsed = time.time() - started_at
    print(
        f"  {label}: WER={metrics['wer']:.4f} ({metrics['wer']:.2%})  "
        f"CER={metrics['cer']:.4f} ({metrics['cer']:.2%})  [{elapsed:.1f}s]",
        flush=True,
    )


def eval_greedy(logits_list, refs, blank_id, vocab, word_delim, temperature=1.0, label=""):
    started = time.time()
    hyps = [greedy_decode_logits(logits, blank_id, vocab, word_delim, temperature) for logits in logits_list]
    metrics = compute_metrics(refs, hyps)
    print_metrics(label or f"Greedy T={temperature}", metrics, started)
    return metrics, hyps


def eval_beam(logits_list, refs, blank_id, vocab, word_delim, beam_width=10, temperature=1.0, label=""):
    started = time.time()
    beam_hyps_list = []
    for index, logits in enumerate(logits_list, start=1):
        beam_hyps_list.append(beam_search_logits(logits, blank_id, vocab, word_delim, beam_width, temperature))
        if index % 50 == 0 or index == len(logits_list):
            print(f"    beam [{index}/{len(logits_list)}] {time.time() - started:.1f}s", flush=True)

    hyps = [ids_to_text(beam_hyps[0][0], vocab, word_delim) for beam_hyps in beam_hyps_list]
    metrics = compute_metrics(refs, hyps)
    print_metrics(label or f"Beam w={beam_width}", metrics, started)
    return metrics, hyps, beam_hyps_list


def eval_sf(
    logits_list,
    refs,
    blank_id,
    vocab,
    word_delim,
    word_delim_id,
    lm_model,
    beam_width=10,
    alpha=0.5,
    beta=0.0,
    temperature=1.0,
    label="",
):
    started = time.time()
    hyps = []
    for index, logits in enumerate(logits_list, start=1):
        hyps.append(
            beam_lm_logits(
                logits,
                blank_id,
                vocab,
                word_delim,
                word_delim_id,
                lm_model,
                beam_width,
                alpha,
                beta,
                temperature,
            )
        )
        if index % 50 == 0 or index == len(logits_list):
            print(f"    sf [{index}/{len(logits_list)}] {time.time() - started:.1f}s", flush=True)

    metrics = compute_metrics(refs, hyps)
    print_metrics(label or f"SF a={alpha} b={beta} T={temperature}", metrics, started)
    return metrics, hyps


def eval_rs(beam_hyps_list, refs, vocab, word_delim, lm_model, alpha=0.5, beta=0.0, label=""):
    started = time.time()
    hyps = [lm_rescore_beams(beam_hyps, vocab, word_delim, lm_model, alpha, beta) for beam_hyps in beam_hyps_list]
    metrics = compute_metrics(refs, hyps)
    print_metrics(label or f"RS a={alpha} b={beta}", metrics, started)
    return metrics, hyps


def require_kenlm():
    if kenlm is None:
        raise RuntimeError(
            "kenlm is not installed in this environment. "
            "Use --precompute-only in Windows, then run the full sweep in WSL/Linux."
        )


def main():
    parser = argparse.ArgumentParser(description="Fast Assignment 2 experiment runner")
    parser.add_argument("--model-name", default="facebook/wav2vec2-base-100h")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--precompute-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N samples from each manifest")
    args = parser.parse_args()

    device = resolve_device(args.device)
    cache_dir = Path(args.cache_dir)

    if args.batch_size != 1:
        print(
            "Warning: batch_size>1 changes logits for mixed-length utterances in this setup. "
            "Use batch_size=1 for reported results.",
            flush=True,
        )

    print("=" * 70)
    print("Preparing LibriSpeech logits cache...")
    libri_cache, libri_cache_path = load_or_create_cache(
        LIBRI,
        cache_dir=cache_dir,
        limit=args.limit,
        use_cache=args.use_cache,
        model_name=args.model_name,
        device=device,
        batch_size=args.batch_size,
    )

    print("\nPreparing Earnings22 logits cache...")
    earn_cache, earn_cache_path = load_or_create_cache(
        EARN,
        cache_dir=cache_dir,
        limit=args.limit,
        use_cache=args.use_cache,
        model_name=args.model_name,
        device=device,
        batch_size=args.batch_size,
    )

    if args.precompute_only:
        print("\nPrecompute-only mode complete.")
        print(f"  Libri cache: {libri_cache_path}")
        print(f"  Earnings cache: {earn_cache_path}")
        return

    require_kenlm()

    libri_logits = libri_cache["logits"]
    libri_refs = libri_cache["refs"]
    earn_logits = earn_cache["logits"]
    earn_refs = earn_cache["refs"]

    vocab = {int(key): value for key, value in libri_cache["vocab"].items()}
    blank_id = int(libri_cache["blank_id"])
    word_delim = libri_cache["word_delim"]
    word_delim_id = int(libri_cache["word_delim_id"])

    results = {}
    alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    betas = [0.0, 0.5, 1.0, 1.5]

    print("\n=== Task 1: Greedy on LibriSpeech ===")
    metrics, _ = eval_greedy(libri_logits, libri_refs, blank_id, vocab, word_delim, label="Greedy LibriSpeech T=1.0")
    results["greedy_libri"] = metrics

    print("\n=== Task 2: Beam width sweep on LibriSpeech ===")
    results["beam_widths"] = {}
    beam10_libri = None
    for beam_width in [1, 3, 10, 50]:
        metrics, _, beam_hyps = eval_beam(
            libri_logits,
            libri_refs,
            blank_id,
            vocab,
            word_delim,
            beam_width=beam_width,
            label=f"Beam w={beam_width} LibriSpeech",
        )
        results["beam_widths"][str(beam_width)] = metrics
        if beam_width == 10:
            beam10_libri = beam_hyps
    results["beam_libri"] = results["beam_widths"]["10"]

    print("\n=== Task 3: Temperature sweep on LibriSpeech (greedy) ===")
    results["temp_libri_greedy"] = {}
    for temperature in [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]:
        metrics, _ = eval_greedy(
            libri_logits,
            libri_refs,
            blank_id,
            vocab,
            word_delim,
            temperature=temperature,
            label=f"Greedy T={temperature} LibriSpeech",
        )
        results["temp_libri_greedy"][str(temperature)] = metrics

    print("\n=== Task 4: Shallow fusion sweep on LibriSpeech ===")
    lm_3gram = kenlm.Model(str(LM_3GRAM))
    results["sf_sweep"] = {}
    best_sf = {"wer": float("inf"), "alpha": None, "beta": None}
    for alpha in alphas:
        for beta in betas:
            key = f"a{alpha}_b{beta}"
            metrics, _ = eval_sf(
                libri_logits,
                libri_refs,
                blank_id,
                vocab,
                word_delim,
                word_delim_id,
                lm_3gram,
                beam_width=10,
                alpha=alpha,
                beta=beta,
                label=f"SF a={alpha} b={beta}",
            )
            results["sf_sweep"][key] = metrics
            if metrics["wer"] < best_sf["wer"]:
                best_sf = {"wer": metrics["wer"], "alpha": alpha, "beta": beta}
    results["best_sf_alpha"] = best_sf["alpha"]
    results["best_sf_beta"] = best_sf["beta"]
    print(
        f"  Best SF config: alpha={best_sf['alpha']}, beta={best_sf['beta']}, "
        f"WER={best_sf['wer']:.4f}",
        flush=True,
    )

    print("\n=== Task 5: 4-gram LM on LibriSpeech ===")
    if LM_4GRAM.exists() and LM_4GRAM.stat().st_size > 0:
        lm_4gram = kenlm.Model(str(LM_4GRAM))
        metrics, _ = eval_sf(
            libri_logits,
            libri_refs,
            blank_id,
            vocab,
            word_delim,
            word_delim_id,
            lm_4gram,
            beam_width=10,
            alpha=best_sf["alpha"],
            beta=best_sf["beta"],
            label=f"SF 4-gram a={best_sf['alpha']} b={best_sf['beta']}",
        )
        results["4gram_sf_libri"] = metrics
    else:
        print(f"  Skipped: {LM_4GRAM} is missing or empty.", flush=True)
        results["4gram_sf_libri"] = None

    print("\n=== Task 6: LM rescoring sweep on LibriSpeech ===")
    results["rs_sweep"] = {}
    best_rs = {"wer": float("inf"), "alpha": None, "beta": None}
    for alpha in alphas:
        for beta in betas:
            key = f"a{alpha}_b{beta}"
            metrics, _ = eval_rs(
                beam10_libri,
                libri_refs,
                vocab,
                word_delim,
                lm_3gram,
                alpha=alpha,
                beta=beta,
                label=f"RS a={alpha} b={beta}",
            )
            results["rs_sweep"][key] = metrics
            if metrics["wer"] < best_rs["wer"]:
                best_rs = {"wer": metrics["wer"], "alpha": alpha, "beta": beta}
    results["best_rs_alpha"] = best_rs["alpha"]
    results["best_rs_beta"] = best_rs["beta"]
    print(
        f"  Best RS config: alpha={best_rs['alpha']}, beta={best_rs['beta']}, "
        f"WER={best_rs['wer']:.4f}",
        flush=True,
    )

    print("\n=== Task 6: Qualitative analysis ===")
    beam10_libri_hyps = [ids_to_text(beam_hyps[0][0], vocab, word_delim) for beam_hyps in beam10_libri]
    _, sf_best_hyps = eval_sf(
        libri_logits,
        libri_refs,
        blank_id,
        vocab,
        word_delim,
        word_delim_id,
        lm_3gram,
        beam_width=10,
        alpha=best_sf["alpha"],
        beta=best_sf["beta"],
        label=f"SF best a={best_sf['alpha']} b={best_sf['beta']}",
    )
    _, rs_best_hyps = eval_rs(
        beam10_libri,
        libri_refs,
        vocab,
        word_delim,
        lm_3gram,
        alpha=best_rs["alpha"],
        beta=best_rs["beta"],
        label=f"RS best a={best_rs['alpha']} b={best_rs['beta']}",
    )
    qualitative = []
    for index, (ref, beam_hyp, sf_hyp, rs_hyp) in enumerate(
        zip(libri_refs, beam10_libri_hyps, sf_best_hyps, rs_best_hyps)
    ):
        if sf_hyp != beam_hyp or rs_hyp != beam_hyp:
            qualitative.append(
                {"idx": index, "ref": ref, "beam": beam_hyp, "sf": sf_hyp, "rs": rs_hyp}
            )
        if len(qualitative) >= 10:
            break
    results["qualitative_libri"] = qualitative
    print(f"  Found {len(qualitative)} samples where an LM changed the beam output.", flush=True)

    print("\n=== Task 7: Cross-domain evaluation on Earnings22 ===")
    metrics, _ = eval_greedy(earn_logits, earn_refs, blank_id, vocab, word_delim, label="Greedy Earnings22")
    results["greedy_earn"] = metrics
    metrics, _, beam10_earn = eval_beam(
        earn_logits,
        earn_refs,
        blank_id,
        vocab,
        word_delim,
        beam_width=10,
        label="Beam w=10 Earnings22",
    )
    results["beam_earn"] = metrics
    metrics, _ = eval_sf(
        earn_logits,
        earn_refs,
        blank_id,
        vocab,
        word_delim,
        word_delim_id,
        lm_3gram,
        beam_width=10,
        alpha=best_sf["alpha"],
        beta=best_sf["beta"],
        label=f"SF Earnings22 a={best_sf['alpha']} b={best_sf['beta']}",
    )
    results["sf_earn"] = metrics
    metrics, _ = eval_rs(
        beam10_earn,
        earn_refs,
        vocab,
        word_delim,
        lm_3gram,
        alpha=best_rs["alpha"],
        beta=best_rs["beta"],
        label=f"RS Earnings22 a={best_rs['alpha']} b={best_rs['beta']}",
    )
    results["rs_earn"] = metrics

    metrics, _ = eval_sf(
        libri_logits,
        libri_refs,
        blank_id,
        vocab,
        word_delim,
        word_delim_id,
        lm_3gram,
        beam_width=10,
        alpha=best_sf["alpha"],
        beta=best_sf["beta"],
        label=f"SF LibriSpeech a={best_sf['alpha']} b={best_sf['beta']}",
    )
    results["sf_libri_best"] = metrics
    metrics, _ = eval_rs(
        beam10_libri,
        libri_refs,
        vocab,
        word_delim,
        lm_3gram,
        alpha=best_rs["alpha"],
        beta=best_rs["beta"],
        label=f"RS LibriSpeech a={best_rs['alpha']} b={best_rs['beta']}",
    )
    results["rs_libri_best"] = metrics

    print("\n=== Task 7b: Temperature sweep on Earnings22 ===")
    results["temp_earn_greedy"] = {}
    results["temp_earn_sf"] = {}
    for temperature in [0.5, 1.0, 1.5, 2.0]:
        metrics, _ = eval_greedy(
            earn_logits,
            earn_refs,
            blank_id,
            vocab,
            word_delim,
            temperature=temperature,
            label=f"Greedy T={temperature} Earnings22",
        )
        results["temp_earn_greedy"][str(temperature)] = metrics
        metrics, _ = eval_sf(
            earn_logits,
            earn_refs,
            blank_id,
            vocab,
            word_delim,
            word_delim_id,
            lm_3gram,
            beam_width=10,
            alpha=best_sf["alpha"],
            beta=best_sf["beta"],
            temperature=temperature,
            label=f"SF T={temperature} Earnings22",
        )
        results["temp_earn_sf"][str(temperature)] = metrics

    print("\n=== Task 9: Financial LM comparison ===")
    if LM_FINANCIAL.exists() and LM_FINANCIAL.stat().st_size > 0:
        lm_financial = kenlm.Model(str(LM_FINANCIAL))
        metrics, _ = eval_sf(
            libri_logits,
            libri_refs,
            blank_id,
            vocab,
            word_delim,
            word_delim_id,
            lm_financial,
            beam_width=10,
            alpha=best_sf["alpha"],
            beta=best_sf["beta"],
            label=f"Financial SF LibriSpeech a={best_sf['alpha']} b={best_sf['beta']}",
        )
        results["fin_sf_libri"] = metrics
        metrics, _ = eval_sf(
            earn_logits,
            earn_refs,
            blank_id,
            vocab,
            word_delim,
            word_delim_id,
            lm_financial,
            beam_width=10,
            alpha=best_sf["alpha"],
            beta=best_sf["beta"],
            label=f"Financial SF Earnings22 a={best_sf['alpha']} b={best_sf['beta']}",
        )
        results["fin_sf_earn"] = metrics
        metrics, _ = eval_rs(
            beam10_libri,
            libri_refs,
            vocab,
            word_delim,
            lm_financial,
            alpha=best_rs["alpha"],
            beta=best_rs["beta"],
            label=f"Financial RS LibriSpeech a={best_rs['alpha']} b={best_rs['beta']}",
        )
        results["fin_rs_libri"] = metrics
        metrics, _ = eval_rs(
            beam10_earn,
            earn_refs,
            vocab,
            word_delim,
            lm_financial,
            alpha=best_rs["alpha"],
            beta=best_rs["beta"],
            label=f"Financial RS Earnings22 a={best_rs['alpha']} b={best_rs['beta']}",
        )
        results["fin_rs_earn"] = metrics
    else:
        print(f"  Skipped: {LM_FINANCIAL} is missing or empty.", flush=True)

    results["cache_files"] = {
        "libri": str(libri_cache_path),
        "earn": str(earn_cache_path),
    }

    output_path = Path("results.json")
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    print("\n=== All experiments complete. Results saved to results.json ===")
    print("\n" + "=" * 70)
    print("SUMMARY TABLE")
    print("=" * 70)
    table = [
        ("Greedy", results.get("greedy_libri"), results.get("greedy_earn")),
        ("Beam w=10", results.get("beam_libri"), results.get("beam_earn")),
        ("Beam + 3-gram SF", results.get("sf_libri_best"), results.get("sf_earn")),
        ("Beam + 3-gram RS", results.get("rs_libri_best"), results.get("rs_earn")),
    ]
    print(
        f"{'Method':<25} | {'LibriSpeech WER':>15} | {'LibriSpeech CER':>15} | "
        f"{'Earnings22 WER':>14} | {'Earnings22 CER':>14}"
    )
    print("-" * 90)
    for name, libri_metrics, earn_metrics in table:
        libri_wer = f"{libri_metrics['wer']:.2%}" if libri_metrics else "-"
        libri_cer = f"{libri_metrics['cer']:.2%}" if libri_metrics else "-"
        earn_wer = f"{earn_metrics['wer']:.2%}" if earn_metrics else "-"
        earn_cer = f"{earn_metrics['cer']:.2%}" if earn_metrics else "-"
        print(
            f"{name:<25} | {libri_wer:>15} | {libri_cer:>15} | "
            f"{earn_wer:>14} | {earn_cer:>14}"
        )


if __name__ == "__main__":
    main()
