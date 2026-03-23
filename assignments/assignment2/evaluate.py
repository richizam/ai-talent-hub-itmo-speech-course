"""
Evaluation script for Assignment 2: ASR Decoding.
Loads a manifest CSV, runs decoding, and reports WER/CER.
"""
import argparse
import csv
import time

import jiwer
import torch
import torchaudio

from wav2vec2decoder import Wav2Vec2Decoder


def evaluate(decoder, manifest_path, method="greedy"):
    """Evaluate decoder on all samples in manifest and return WER, CER."""
    references = []
    hypotheses = []

    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        samples = list(reader)

    print(f"Evaluating {len(samples)} samples with method='{method}'...")
    start = time.time()

    for i, row in enumerate(samples):
        audio_path = row["path"]
        reference = row["text"].strip().lower()

        audio_input, sr = torchaudio.load(audio_path)
        assert sr == 16000, f"Expected 16 kHz, got {sr}"

        hyp = decoder.decode(audio_input, method=method)
        references.append(reference)
        hypotheses.append(hyp)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            print(f"  [{i+1}/{len(samples)}] {elapsed:.1f}s elapsed")

    elapsed = time.time() - start
    wer = jiwer.wer(references, hypotheses)
    cer = jiwer.cer(references, hypotheses)
    print(f"Done in {elapsed:.1f}s  |  WER={wer:.4f} ({wer:.2%})  CER={cer:.4f} ({cer:.2%})")
    return wer, cer, references, hypotheses


def main():
    parser = argparse.ArgumentParser(description="ASR Decoding Evaluation")
    parser.add_argument("--manifest", type=str, required=True, help="Path to manifest CSV")
    parser.add_argument("--method", type=str, default="greedy",
                        choices=["greedy", "beam", "beam_lm", "beam_lm_rescore"])
    parser.add_argument("--beam_width", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lm_model_path", type=str, default=None)
    args = parser.parse_args()

    decoder = Wav2Vec2Decoder(
        lm_model_path=args.lm_model_path,
        beam_width=args.beam_width,
        alpha=args.alpha,
        beta=args.beta,
        temperature=args.temperature,
    )

    evaluate(decoder, args.manifest, method=args.method)


if __name__ == "__main__":
    main()
