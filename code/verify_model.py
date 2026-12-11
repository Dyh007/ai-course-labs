"""Numerical checks for the reproduction's encoder and autoregressive decoder."""

import argparse
from io import BytesIO
import json
import math
from statistics import median
from time import perf_counter

import torch
from torch import nn

from model import DecoderState, Encoded, MI2LaTeX, positional_encoding_2d


def verify_position_encoding():
    # Scalar form of the frequency and channel indexing in positionalembedding2d.py.
    channels, height, width = 16, 3, 7
    expected = torch.empty((channels, height, width))
    for channel in range(channels):
        local_channel = channel % (channels // 2)
        frequency = 10000 ** (-(local_channel // 2) * 4 / channels)
        trig = math.sin if local_channel % 2 == 0 else math.cos
        for y in range(height):
            for x in range(width):
                coordinate = x if channel < channels // 2 else y
                expected[channel, y, x] = trig(coordinate * frequency)
    actual = positional_encoding_2d(channels, height, width)
    torch.testing.assert_close(expected, actual)
    return float((expected - actual).abs().max())


def conditional_probabilities(image, prefix):
    """Handwritten next-token distributions with a dependency on the first token."""
    primary, secondary = (3, 4) if image != 1 else (4, 3)
    if image == 2:
        probabilities = (0.10, 0.10, 0.80)
    elif not prefix:
        probabilities = (0.55, 0.44, 0.01)
    elif len(prefix) == 1:
        probabilities = (0.36, 0.34, 0.30) if prefix[0] == primary else (0.94, 0.05, 0.01)
    elif prefix == (secondary, primary):
        probabilities = (0.01, 0.01, 0.98)
    else:
        probabilities = (0.32, 0.34, 0.34)
    return dict(zip((primary, secondary, 2), probabilities))


class ScriptedDecoder(MI2LaTeX):
    def __init__(self):
        super().__init__(5, hidden_size=2, layers=1, channels=(4,) * 6)

    def decode_step(self, previous_token, encoded, state):
        steps = state.hidden[:, 0, 0].to(torch.long)
        first_tokens = state.hidden[:, 0, 1].to(torch.long)
        logits = state.hidden.new_full((steps.numel(), self.vocab_size), -torch.inf)
        image_indices = encoded.memory[:, 0, 0].to(torch.long)
        for row, (image, step, first, previous) in enumerate(zip(
            image_indices.tolist(), steps.tolist(), first_tokens.tolist(), previous_token.tolist()
        )):
            prefix = (first, previous) if step >= 2 else ((previous,) if step == 1 else ())
            for token, probability in conditional_probabilities(image, prefix).items():
                logits[row, token] = math.log(probability)
        first_tokens = torch.where(steps == 1, previous_token, first_tokens)
        next_hidden = torch.stack((steps + 1, first_tokens), dim=1)[:, None, :].to(state.hidden.dtype)
        return logits, DecoderState(next_hidden, state.cell, state.attention_output), None


def exhaustive_search(image, prefix=(), score=0.0, max_len=3):
    if len(prefix) >= max_len or prefix[-1:] == (2,):
        return score, prefix
    return max(exhaustive_search(image, prefix + (token,), score + math.log(probability), max_len)
               for token, probability in conditional_probabilities(image, prefix).items())


def verify_beam():
    model = ScriptedDecoder().eval()
    memory = torch.arange(3, dtype=torch.float32).view(-1, 1, 1)
    state = DecoderState(torch.zeros(3, 1, 2), torch.zeros(3, 1, 2), torch.zeros(3, 2))
    encoded = Encoded(memory, memory, state)
    greedy = model.greedy(encoded, max_len=3)
    torch.testing.assert_close(model.beam_search(encoded, beam_size=1, max_len=3), greedy)
    # At step 2 at most seven prefixes survive; width nine preserves all of them.
    beam = model.beam_search(encoded, beam_size=9, max_len=3)
    exact = [exhaustive_search(image)[1] for image in range(3)]
    for actual, expected in zip(beam.tolist(), exact, strict=True):
        assert tuple(token for token in actual if token != model.pad_id) == expected
    assert not torch.equal(beam, greedy)
    assert model.beam_search(encoded, beam_size=3, max_len=1)[0, 0] == 3
    completed = model.beam_search(encoded, beam_size=3, max_len=1, prefer_completed=True)
    torch.testing.assert_close(completed, torch.full((3, 1), model.eos_id))
    torch.testing.assert_close(model.beam_search(encoded, beam_size=1, max_len=1, prefer_completed=True),
                               model.greedy(encoded, max_len=1))
    return beam.tolist()


def verify_paper_cnn(model):
    widths = (64, 128, 256, 256, 512, 512)
    pools = {1: (2, 2), 2: (2, 2), 4: (1, 2), 5: (2, 1)}
    expected_shapes = [(20, 61), (10, 30), (10, 30), (10, 15), (5, 15), (5, 15)]
    x = torch.zeros(1, 1, 41, 123)
    actual_shapes = []
    for stage, (block, width, spatial) in enumerate(zip(model.cnn, widths, expected_shapes, strict=True), start=1):
        conv = block[0]
        assert conv.out_channels == width
        assert conv.kernel_size == (3, 3) and conv.stride == conv.padding == (1, 1)
        assert any(isinstance(layer, nn.BatchNorm2d) for layer in block) == (stage in (3, 5, 6))
        assert any(isinstance(layer, nn.ReLU) for layer in block)
        if stage in pools:
            assert isinstance(block[-1], nn.MaxPool2d)
            assert block[-1].stride == block[-1].kernel_size == pools[stage]
        else:
            assert all(not isinstance(layer, nn.MaxPool2d) for layer in block)
        x = block(x)
        assert x.shape == (1, width, *spatial)
        actual_shapes.append(list(x.shape))
    return actual_shapes


def verify_checkpointed_dropout():
    models = [
        MI2LaTeX(12, hidden_size=16, channels=(4, 8, 8, 12, 16, 16), bidirectional=True,
                 dropout=0.4, checkpoint_decoder=checkpoint_decoder).train()
        for checkpoint_decoder in (False, True)
    ]
    models[1].load_state_dict(models[0].state_dict())
    images = torch.rand(2, 1, 16, 24)
    decoder_inputs = torch.tensor([[1, 3, 4, 5], [1, 6, 7, 8]])
    logits = []
    for model in models:
        torch.manual_seed(81)
        output = model(images, decoder_inputs)
        output.square().mean().backward()
        logits.append(output.detach())
    torch.testing.assert_close(*logits)
    errors = []
    for (direct_name, direct), (checkpointed_name, checkpointed) in zip(
        models[0].named_parameters(), models[1].named_parameters(), strict=True
    ):
        assert direct_name == checkpointed_name and direct.grad is not None
        torch.testing.assert_close(direct.grad, checkpointed.grad)
        errors.append(float((direct.grad - checkpointed.grad).abs().max()))
    return max(errors)


def verify_legacy_bidirectional_weights():
    kwargs = dict(vocab_size=12, hidden_size=16, channels=(4, 8, 8, 12, 16, 16), bidirectional=True)
    model = MI2LaTeX(**kwargs).eval()
    legacy = nn.LSTM(model.lstm.input_size, model.hidden_size // 2, num_layers=model.layers,
                     batch_first=True, bidirectional=True).eval()
    state = {name: value for name, value in model.state_dict().items() if not name.startswith("lstm.")}
    state.update({f"lstm.{name}": value for name, value in legacy.state_dict().items()})
    model.load_state_dict(state, strict=True)
    prefix = torch.randn(3, 5, model.lstm.input_size)
    initial = tuple(torch.randn(2 * model.layers, 3, model.hidden_size // 2) for _ in range(2))
    expected = legacy(prefix, initial)[1]
    actual = model.lstm(prefix, initial)
    torch.testing.assert_close(actual, expected)
    return max(float((a - e).abs().max().detach()) for a, e in zip(actual, expected, strict=True))


def verify_model(bidirectional=False):
    kwargs = dict(vocab_size=12, hidden_size=16, channels=(4, 8, 8, 12, 16, 16), dropout=0.0,
                  bidirectional=bidirectional)
    model = MI2LaTeX(**kwargs).eval()
    images = torch.rand(3, 1, 40, 120)
    decoder_input = torch.tensor([[1, 3, 4, 5], [1, 6, 7, 8], [1, 5, 9, 10]])
    with torch.no_grad():
        encoded = model.encode(images)
        assert encoded.memory.shape == (3, 75, 16)
        assert encoded.spatial_shape == (5, 15)
        pooled = encoded.memory.mean(1)
        h0 = (pooled @ model.initial_hidden.weight.T + model.initial_hidden.bias).tanh().reshape_as(
            encoded.state.hidden
        )
        c0 = (pooled @ model.initial_cell.weight.T + model.initial_cell.bias).tanh().reshape_as(
            encoded.state.cell
        )
        torch.testing.assert_close(h0, encoded.state.hidden)
        torch.testing.assert_close(c0, encoded.state.cell)
        first_logits, next_state, attention = model.decode_step(decoder_input[:, 0], encoded, encoded.state)
        assert first_logits.shape == (3, kwargs["vocab_size"])
        torch.testing.assert_close(attention.sum(dim=1), torch.ones(3))
        query = h0[:, -1] @ model.attention_query.weight.T
        memory_keys = encoded.memory @ model.attention_key.weight.T
        energies = ((query[:, None, :] + memory_keys).tanh() @ model.attention_score.weight.T).squeeze(-1)
        torch.testing.assert_close(energies.softmax(1), attention)
        context = torch.einsum("bl,bld->bd", attention, encoded.memory)
        expected_output = (torch.cat([next_state.hidden[:, -1], context], dim=1)
                           @ model.attention_output.weight.T).tanh()
        torch.testing.assert_close(next_state.attention_output, expected_output)
        torch.testing.assert_close(first_logits, expected_output @ model.classifier.weight.T + model.classifier.bias)

        altered = decoder_input.clone()
        altered[:, 2:] = 11
        logits = model(images, decoder_input)
        torch.testing.assert_close(logits[:, :2], model(images, altered)[:, :2], atol=0, rtol=0)
        assert (logits[:, 2:] - model(images, altered)[:, 2:]).abs().max() > 0
        greedy = model.greedy(encoded, max_len=8)
        torch.testing.assert_close(model.beam_search(encoded, beam_size=1, max_len=8), greedy)
        winner = model.beam_search(encoded, max_len=8, prefer_completed=True)
        trace = model.attention_trace(encoded, winner)
        assert trace.shape == (*winner.shape, 75)
        torch.testing.assert_close(trace[:, 0], attention)
        torch.testing.assert_close(trace.sum(dim=-1), torch.ones_like(winner, dtype=trace.dtype))

        buffer = BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        loaded = MI2LaTeX(**kwargs).eval()
        loaded.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(model.beam_search(encoded, max_len=8),
                                   loaded.beam_search(loaded.encode(images), max_len=8))

    model.train()
    encoded = model.encode(images)
    tokens, logprob = model.sample(encoded, max_len=7, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        reconstructed = torch.zeros(3)
        state = encoded.state
        previous = decoder_input[:, 0]
        finished = torch.zeros(3, dtype=torch.bool)
        for current in tokens.unbind(dim=1):
            step_logits, state, _ = model.decode_step(previous, encoded, state)
            distribution = step_logits.masked_fill(model.invalid_output, -torch.inf).log_softmax(-1)
            selected = distribution.gather(1, current[:, None]).squeeze(1)
            assert torch.equal(current == model.pad_id, finished)
            reconstructed += torch.where(finished, 0.0, selected)
            finished |= current == model.eos_id
            previous = current
        torch.testing.assert_close(reconstructed, logprob)
    (-logprob.mean()).backward()
    assert model.classifier.weight.grad.norm() > 0
    assert model.cnn[0][0].weight.grad.norm() > 0
    if bidirectional:
        assert model.lstm.bidirectional and model.lstm.num_layers == 2
        for layer in model.lstm:
            assert layer.weight_ih_l0.grad.norm() > 0
            assert layer.weight_ih_l0_reverse.grad.norm() > 0
    return {"memory_shape": list(encoded.memory.shape), "attention_shape": list(attention.shape),
            "sample_includes_eos": bool((tokens == model.eos_id).any()),
            "sample_classifier_gradient_norm": float(model.classifier.weight.grad.norm())}


def benchmark(args):
    device = torch.device(args.device)
    model_kwargs = {} if args.paper_width else {
        "hidden_size": 64, "channels": (12, 16, 24, 24, 32, 32),
    }
    model = MI2LaTeX(483, bidirectional=True, classifier_bias=False,
                     checkpoint_decoder=not args.no_checkpoint, **model_kwargs).to(device)
    model.train(not args.inference and args.workload != "beam")
    images = torch.rand(args.batch_size, 1, *args.image_size, device=device)
    if args.workload in ("beam", "rl"):
        # Force every rollout through the requested length for a reproducible stress test.
        model.invalid_output[model.eos_id] = True
    if args.workload == "rl":
        from runner import rl_pass

        optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
        vocab = ["<pad>", "<bos>", "<eos>", *(str(i) for i in range(3, model.vocab_size))]
        rows = [{"tokens": vocab[3:11]}] * args.batch_size
        config = {"baseline_samples": 20, "baseline_chunk": args.baseline_chunk, "gradient_clip": 5.0}
    synchronize = {
        "cpu": lambda: None, "cuda": lambda: torch.cuda.synchronize(device),
        "mps": torch.mps.synchronize,
    }[device.type]
    results = []
    for length in args.benchmark:
        inputs = torch.full((args.batch_size, length), 3, dtype=torch.long, device=device)
        inputs[:, 0] = 1
        timings = []
        for iteration in range(args.repeats + 1):
            model.zero_grad(set_to_none=True)
            synchronize()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            if args.workload == "beam":
                with torch.inference_mode():
                    model.beam_search(model.encode(images), beam_size=5, max_len=length)
            elif args.workload == "rl":
                rl_pass(model, [(images, None, rows)], device, vocab, config, length, optimizer)
            elif args.inference:
                with torch.inference_mode():
                    model(images, inputs)
            else:
                model(images, inputs).square().mean().backward()
            synchronize()
            if iteration:
                timings.append(perf_counter() - start)
        results.append({
            "decoder_steps": length,
            "prefix_positions_per_sequence": length * (length + 1) // 2,
            "seconds_median": median(timings),
            "cuda_peak_allocated_mib": (torch.cuda.max_memory_allocated(device) / 2**20
                                        if device.type == "cuda" else None),
        })
    return {"device": str(device), "image_size": args.image_size, "batch_size": args.batch_size,
            "workload": args.workload, "baseline_samples": 20 if args.workload == "rl" else None,
            "baseline_chunk": args.baseline_chunk if args.workload == "rl" else None,
            "beam_size": 5 if args.workload == "beam" else None,
            "mode": "forward" if args.inference or args.workload == "beam" else "forward_and_backward",
            "architecture": model.architecture(), "runs": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", nargs="+", type=int, metavar="LENGTH",
                        help="measure the selected workload at fixed decoder lengths")
    parser.add_argument("--workload", choices=("mle", "beam", "rl"), default="mle",
                        help="teacher forcing, beam width 5, or REINFORCE with 20 baseline samples")
    parser.add_argument("--baseline-chunk", type=int, default=4, help="parallel samples for the RL benchmark")
    parser.add_argument("--paper-width", action="store_true", help="use the full paper model for benchmarking")
    parser.add_argument("--inference", action="store_true", help="benchmark forced-prefix forward only")
    parser.add_argument("--no-checkpoint", action="store_true", help="disable the decoder checkpoint in benchmarks")
    parser.add_argument("--device", default="cpu", help="benchmark on cpu, mps or cuda[:index]")
    parser.add_argument("--image-size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"), default=(40, 120))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.batch_size, args.threads, args.repeats, args.baseline_chunk) < 1 or min(args.image_size) < 16:
        parser.error("batch size, thread and repeat counts must be positive, and both image dimensions must be ≥16")
    if args.benchmark and min(args.benchmark) < 1:
        parser.error("benchmark lengths must be positive")
    if args.inference and args.workload == "rl":
        parser.error("The RL benchmark includes a backward pass")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.benchmark:
        print(json.dumps(benchmark(args), indent=2))
        return
    paper = MI2LaTeX(483, bidirectional=True, classifier_bias=False).eval()
    with torch.inference_mode():
        paper_shapes = verify_paper_cnn(paper)
    assert paper.parameter_counts()["total"] == 10_082_912
    results = verify_model()
    results.update(position_max_abs_error=verify_position_encoding(), beam_paths=verify_beam(),
                   bidirectional=verify_model(bidirectional=True),
                   checkpoint_dropout_gradient_max_abs_error=verify_checkpointed_dropout(),
                   legacy_bidirectional_max_abs_error=verify_legacy_bidirectional_weights(),
                   paper_width_cnn_shapes=paper_shapes,
                   paper_width_architecture=paper.architecture(),
                   paper_width_parameters=paper.parameter_counts(),
                   status="passed")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
