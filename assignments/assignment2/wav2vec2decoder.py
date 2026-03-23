import math
from typing import List, Tuple

import kenlm
import torch
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC


# ---------------------------------------------------------------------------
# Provided utility — do NOT modify
# ---------------------------------------------------------------------------

def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float('-inf'):
        return b
    if b == float('-inf'):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class Wav2Vec2Decoder:
    def __init__(
            self,
            model_name="facebook/wav2vec2-base-100h",
            lm_model_path="lm/3-gram.pruned.1e-7.arpa.gz",
            beam_width=3,
            alpha=1.0,
            beta=1.0,
            temperature=1.0,
        ):
        """
        Args:
            model_name (str): Pretrained Wav2Vec2 model from HuggingFace.
            lm_model_path (str): Path to a KenLM .arpa/.arpa.gz model.
                Pass None to disable LM (Tasks 1–3).
            beam_width (int): Number of hypotheses kept during beam search.
            alpha (float): LM weight used in shallow fusion and rescoring.
                score = log_p_acoustic + alpha * log_p_lm + beta * num_words
            beta (float): Word insertion bonus (see above).
            temperature (float): Scales acoustic logits before softmax.
                T < 1 sharpens the distribution (model more confident).
                T > 1 flattens it (model less confident, giving LM more
                influence). T = 1.0 leaves logits unchanged.
        """
        # Interact with processor/model ONLY here and in decode() to obtain
        # logits — no further model calls are allowed anywhere else.
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name)

        self.vocab = {i: c for c, i in self.processor.tokenizer.get_vocab().items()}
        self.blank_token_id = self.processor.tokenizer.pad_token_id
        self.word_delimiter = self.processor.tokenizer.word_delimiter_token
        self.beam_width = beam_width
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature
        self.lm_model = kenlm.Model(lm_model_path) if lm_model_path else None

    # -----------------------------------------------------------------------
    # Provided utility — do NOT modify
    # -----------------------------------------------------------------------

    def _ids_to_text(self, token_ids: List[int]) -> str:
        """Convert a list of token IDs to a decoded string."""
        text = ''.join(self.vocab[i] for i in token_ids)
        return text.replace(self.word_delimiter, ' ').strip().lower()

    # -----------------------------------------------------------------------
    # Tasks 1–4: implement the methods below
    # -----------------------------------------------------------------------

    def greedy_decode(self, logits: torch.Tensor) -> str:
        """
        Perform greedy decoding (find best CTC path).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V).

        Returns:
            str: Decoded transcript.
        """
        log_probs = torch.log_softmax(logits, dim=-1)
        best_ids = torch.argmax(log_probs, dim=-1).tolist()

        collapsed = []
        prev = None
        for idx in best_ids:
            if idx != prev:
                if idx != self.blank_token_id:
                    collapsed.append(idx)
                prev = idx

        return self._ids_to_text(collapsed)

    def beam_search_decode(self, logits: torch.Tensor, return_beams: bool = False):
        """
        Perform beam search decoding (no LM).

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.
            return_beams (bool): Return all beam hypotheses for second-pass
                LM rescoring.

        Returns:
            Union[str, List[Tuple[List[int], float]]]:
                str - best decoded transcript (if return_beams=False).
                List[Tuple[List[int], float]] - list of (token_ids, log_prob)
                    tuples sorted best-first (if return_beams=True).
        """
        import heapq

        log_probs = torch.log_softmax(logits, dim=-1)
        T, V = log_probs.shape

        NEG_INF = float('-inf')

        # (prefix) -> (prob_blank, prob_nonblank)
        beams = {(): (0.0, NEG_INF)}

        for t in range(T):
            new_beams = {}
            lp = log_probs[t]

            for prefix, (pb, pnb) in beams.items():
                total = _log_add(pb, pnb)

                # blank
                blank_lp = lp[self.blank_token_id].item()
                new_pb = total + blank_lp
                if prefix in new_beams:
                    old_pb, old_pnb = new_beams[prefix]
                    new_beams[prefix] = (_log_add(old_pb, new_pb), old_pnb)
                else:
                    new_beams[prefix] = (new_pb, NEG_INF)

                # non-blank tokens
                for c in range(V):
                    if c == self.blank_token_id:
                        continue
                    c_lp = lp[c].item()

                    if len(prefix) > 0 and c == prefix[-1]:
                        # repeat char: blank path extends, nonblank path collapses
                        new_prefix = prefix + (c,)
                        new_pnb_ext = pb + c_lp
                        if new_prefix in new_beams:
                            old_pb2, old_pnb2 = new_beams[new_prefix]
                            new_beams[new_prefix] = (old_pb2, _log_add(old_pnb2, new_pnb_ext))
                        else:
                            new_beams[new_prefix] = (NEG_INF, new_pnb_ext)

                        collapse_pnb = pnb + c_lp
                        if prefix in new_beams:
                            old_pb3, old_pnb3 = new_beams[prefix]
                            new_beams[prefix] = (old_pb3, _log_add(old_pnb3, collapse_pnb))
                        else:
                            new_beams[prefix] = (NEG_INF, collapse_pnb)
                    else:
                        new_prefix = prefix + (c,)
                        new_pnb_ext = total + c_lp
                        if new_prefix in new_beams:
                            old_pb2, old_pnb2 = new_beams[new_prefix]
                            new_beams[new_prefix] = (old_pb2, _log_add(old_pnb2, new_pnb_ext))
                        else:
                            new_beams[new_prefix] = (NEG_INF, new_pnb_ext)

            scored = []
            for prefix, (pb, pnb) in new_beams.items():
                score = _log_add(pb, pnb)
                scored.append((score, prefix, pb, pnb))

            top = heapq.nlargest(self.beam_width, scored, key=lambda x: x[0])
            beams = {prefix: (pb, pnb) for _, prefix, pb, pnb in top}

        results = []
        for prefix, (pb, pnb) in beams.items():
            total = _log_add(pb, pnb)
            results.append((list(prefix), total))
        results.sort(key=lambda x: x[1], reverse=True)

        if return_beams:
            return results
        return self._ids_to_text(results[0][0])

    def beam_search_with_lm(self, logits: torch.Tensor) -> str:
        """
        Perform beam search decoding with shallow LM fusion.

        Args:
            logits (torch.Tensor): Logits from Wav2Vec2 model (T, V), where
                T - number of time steps and
                V - vocabulary size.

        Returns:
            str: Decoded transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM shallow fusion")

        import heapq

        log_probs = torch.log_softmax(logits, dim=-1)
        T, V = log_probs.shape
        NEG_INF = float('-inf')
        word_delim_id = self.processor.tokenizer.convert_tokens_to_ids(self.word_delimiter)

        # prefix -> (pb, pnb, lm_score, num_words, text)
        beams = {(): (0.0, NEG_INF, 0.0, 0, "")}

        for t in range(T):
            new_beams = {}
            lp = log_probs[t]

            for prefix, (pb, pnb, lm_sc, nw, text) in beams.items():
                total_ac = _log_add(pb, pnb)

                blank_lp = lp[self.blank_token_id].item()
                new_pb = total_ac + blank_lp
                if prefix in new_beams:
                    old = new_beams[prefix]
                    new_beams[prefix] = (_log_add(old[0], new_pb), old[1], old[2], old[3], old[4])
                else:
                    new_beams[prefix] = (new_pb, NEG_INF, lm_sc, nw, text)

                for c in range(V):
                    if c == self.blank_token_id:
                        continue
                    c_lp = lp[c].item()

                    if len(prefix) > 0 and c == prefix[-1]:
                        new_prefix = prefix + (c,)
                        new_pnb_ext = pb + c_lp
                        new_lm_sc = lm_sc
                        new_nw = nw
                        new_text = text
                        if c == word_delim_id:
                            new_text_candidate = self._ids_to_text(list(new_prefix))
                            new_lm_sc = self.lm_model.score(new_text_candidate, bos=True, eos=False)
                            new_nw = len(new_text_candidate.split())
                            new_text = new_text_candidate

                        if new_prefix in new_beams:
                            old = new_beams[new_prefix]
                            new_beams[new_prefix] = (old[0], _log_add(old[1], new_pnb_ext), old[2], old[3], old[4])
                        else:
                            new_beams[new_prefix] = (NEG_INF, new_pnb_ext, new_lm_sc, new_nw, new_text)

                        collapse_pnb = pnb + c_lp
                        if prefix in new_beams:
                            old = new_beams[prefix]
                            new_beams[prefix] = (old[0], _log_add(old[1], collapse_pnb), old[2], old[3], old[4])
                        else:
                            new_beams[prefix] = (NEG_INF, collapse_pnb, lm_sc, nw, text)
                    else:
                        new_prefix = prefix + (c,)
                        new_pnb_ext = total_ac + c_lp
                        new_lm_sc = lm_sc
                        new_nw = nw
                        new_text = text
                        if c == word_delim_id:
                            new_text_candidate = self._ids_to_text(list(new_prefix))
                            new_lm_sc = self.lm_model.score(new_text_candidate, bos=True, eos=False)
                            new_nw = len(new_text_candidate.split())
                            new_text = new_text_candidate

                        if new_prefix in new_beams:
                            old = new_beams[new_prefix]
                            new_beams[new_prefix] = (old[0], _log_add(old[1], new_pnb_ext), old[2], old[3], old[4])
                        else:
                            new_beams[new_prefix] = (NEG_INF, new_pnb_ext, new_lm_sc, new_nw, new_text)

            scored = []
            for prefix, (pb_n, pnb_n, lm_s, n_w, txt) in new_beams.items():
                ac_score = _log_add(pb_n, pnb_n)
                combined = ac_score + self.alpha * lm_s + self.beta * n_w
                scored.append((combined, prefix, pb_n, pnb_n, lm_s, n_w, txt))

            top = heapq.nlargest(self.beam_width, scored, key=lambda x: x[0])
            beams = {prefix: (pb_n, pnb_n, lm_s, n_w, txt)
                     for _, prefix, pb_n, pnb_n, lm_s, n_w, txt in top}

        best_text = None
        best_score = NEG_INF
        for prefix, (pb, pnb, lm_sc, nw, txt) in beams.items():
            ac_score = _log_add(pb, pnb)
            final_text = self._ids_to_text(list(prefix))
            full_lm_score = self.lm_model.score(final_text, bos=True, eos=True)
            num_words = len(final_text.split())
            combined = ac_score + self.alpha * full_lm_score + self.beta * num_words
            if combined > best_score:
                best_score = combined
                best_text = final_text

        return best_text

    def lm_rescore(self, beams: List[Tuple[List[int], float]]) -> str:
        """
        Perform second-pass LM rescoring on beam search outputs.

        Args:
            beams (List[Tuple[List[int], float]]): List of (token_ids, log_prob)
                tuples from beam_search_decode(logits, return_beams=True).

        Returns:
            str: Best rescored transcript.
        """
        if not self.lm_model:
            raise ValueError("KenLM model required for LM rescoring")

        best_text = None
        best_score = float('-inf')

        for token_ids, acoustic_log_prob in beams:
            text = self._ids_to_text(token_ids)
            lm_score = self.lm_model.score(text, bos=True, eos=True)
            num_words = len(text.split())
            combined = acoustic_log_prob + self.alpha * lm_score + self.beta * num_words
            if combined > best_score:
                best_score = combined
                best_text = text

        return best_text

    # -----------------------------------------------------------------------
    # Provided — do NOT modify
    # -----------------------------------------------------------------------

    def decode(self, audio_input: torch.Tensor, method: str = "greedy") -> str:
        """
        Run the full decoding pipeline on a raw audio tensor.

        Args:
            audio_input (torch.Tensor): 1-D or 2-D audio waveform at 16 kHz.
            method (str): One of "greedy", "beam", "beam_lm", "beam_lm_rescore".

        Returns:
            str: Decoded transcript (lowercase).
        """
        inputs = self.processor(audio_input, return_tensors="pt", sampling_rate=16000)
        with torch.no_grad():
            logits = self.model(inputs.input_values.squeeze(0)).logits[0]

        # Temperature scaling (Task 3): flatten/sharpen the distribution
        # before log_softmax.  T=1.0 is a no-op.  Your decoders must call
        # torch.log_softmax on the logits they receive — do not call it here.
        logits = logits / self.temperature

        if method == "greedy":
            return self.greedy_decode(logits)
        elif method == "beam":
            return self.beam_search_decode(logits)
        elif method == "beam_lm":
            return self.beam_search_with_lm(logits)
        elif method == "beam_lm_rescore":
            beams = self.beam_search_decode(logits, return_beams=True)
            return self.lm_rescore(beams)
        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose one of: 'greedy', 'beam', 'beam_lm', 'beam_lm_rescore'."
            )


# ---------------------------------------------------------------------------
# Quick debug helper — run this file directly to sanity-check your decoder
# on the provided examples/ clips before evaluating on the full test sets.
# ---------------------------------------------------------------------------

def test(decoder: Wav2Vec2Decoder, audio_path: str, reference: str) -> None:
    import jiwer

    audio_input, sr = torchaudio.load(audio_path)
    assert sr == 16000, f"Expected 16 kHz, got {sr} Hz for {audio_path}"

    print("=" * 60)
    print(f"REF : {reference}")

    for method in ["greedy", "beam", "beam_lm", "beam_lm_rescore"]:
        try:
            hyp = decoder.decode(audio_input, method=method)
        except NotImplementedError:
            print(f"  [{method}] not yet implemented")
            continue
        except ValueError as e:
            print(f"  [{method}] skipped ({e})")
            continue
        cer = jiwer.cer(reference, hyp)
        wer = jiwer.wer(reference, hyp)
        print(f"  [{method}] {hyp}")
        print(f"           WER={wer:.2%}  CER={cer:.2%}")


if __name__ == "__main__":
    # Reference transcripts are lowercase to match the evaluation manifests.
    # examples/ clips are for quick debugging only — use data/librispeech_test_other/
    # and data/earnings22_test/ for all reported metrics.
    test_samples = [
        ("examples/sample1.wav", "if you are generous here is a fitting opportunity for the exercise of your magnanimity if you are proud here am i your rival ready to acknowledge myself your debtor for an act of the most noble forbearance"),
        ("examples/sample2.wav", "and if any of the other cops had private rackets of their own izzy was undoubtedly the man to find it out and use the information with a beat such as that even going halves and with all the graft to the upper brackets he'd still be able to make his pile in a matter of months"),
        ("examples/sample3.wav", "guess a man gets used to anything hell maybe i can hire some bums to sit around and whoop it up when the ships come in and bill this as a real old martian den of sin"),
        ("examples/sample4.wav", "it was a tune they had all heard hundreds of times so there was no difficulty in turning out a passable imitation of it to the improvised strains of i didn't want to do it the prisoner strode forth to freedom"),
        ("examples/sample5.wav", "marguerite tired out with this long confession threw herself back on the sofa and to stifle a slight cough put up her handkerchief to her lips and from that to her eyes"),
        ("examples/sample6.wav", "at this time all participants are in a listen only mode"),
        ("examples/sample7.wav", "the increase was mainly attributable to the net increase in the average size of our fleets"),
        ("examples/sample8.wav", "operating surplus is a non cap financial measure which is defined as fully in our press release"),
    ]

    decoder = Wav2Vec2Decoder(lm_model_path=None)  # set lm_model_path for Tasks 4+

    for audio_path, reference in test_samples:
        test(decoder, audio_path, reference)
