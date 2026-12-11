"""The image encoder, causal decoder and search from MI2LaTeX §3 and §5.3."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


PAPER_CHANNELS = (64, 128, 256, 256, 512, 512)


def positional_encoding_2d(channels, height, width, *, device=None, dtype=None):
    """Implement §3.2.2 as [D, H', W'], with x channels followed by y channels."""
    if channels <= 0 or channels % 4:
        raise ValueError("Position encoding requires a positive multiple of four channels")
    half = channels // 2
    frequencies = torch.exp(
        torch.arange(0, half, 2, dtype=torch.float32, device=device)
        * (-math.log(10000.0) / half)
    )
    x = torch.arange(width, dtype=torch.float32, device=device)[:, None] * frequencies
    y = torch.arange(height, dtype=torch.float32, device=device)[:, None] * frequencies
    x = torch.stack((x.sin(), x.cos()), dim=-1).flatten(1).T
    y = torch.stack((y.sin(), y.cos()), dim=-1).flatten(1).T
    encoding = torch.cat((x[:, None, :].expand(-1, height, -1),
                          y[:, :, None].expand(-1, -1, width)), dim=0)
    return encoding.to(dtype=dtype) if dtype is not None else encoding


@dataclass(frozen=True)
class DecoderState:
    hidden: Tensor  # [B, layers, hidden_size]
    cell: Tensor
    attention_output: Tensor  # [B, hidden_size]
    # Checkpointed training keeps step tensors, so it retains only one copy of each input.
    prefix_inputs: Tensor | tuple[Tensor, ...] | None = None

    def index_select(self, indices):
        prefix = self.prefix_inputs
        if isinstance(prefix, tuple):
            prefix = tuple(step.index_select(0, indices) for step in prefix)
        elif prefix is not None:
            prefix = prefix.index_select(0, indices)
        return DecoderState(self.hidden.index_select(0, indices),
                            self.cell.index_select(0, indices),
                            self.attention_output.index_select(0, indices), prefix)


@dataclass(frozen=True)
class Encoded:
    memory: Tensor  # [B, spatial_positions, channels]
    keys: Tensor  # precomputed W_2(memory) for additive attention
    state: DecoderState
    spatial_shape: tuple[int, int] | None = None

    def index_select(self, indices):
        return Encoded(self.memory.index_select(0, indices),
                       self.keys.index_select(0, indices),
                       self.state.index_select(indices), self.spatial_shape)

    def repeat_interleave(self, repeats):
        indices = torch.arange(self.memory.size(0), device=self.memory.device)
        return self.index_select(indices.repeat_interleave(repeats, output_size=indices.numel() * repeats))


class StackedBidirectionalLSTM(nn.ModuleList):
    """Stack the two-direction layers of Figure 3 with checkpoint-safe dropout."""

    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__(
            nn.LSTM(input_size if layer == 0 else 2 * hidden_size, hidden_size,
                    batch_first=True, bidirectional=True)
            for layer in range(num_layers)
        )
        self.input_size = input_size
        self.num_layers = num_layers
        self.bidirectional = True
        self.dropout = dropout
        self.register_load_state_dict_pre_hook(self._load_old_layer_names)

    @staticmethod
    def _load_old_layer_names(module, state_dict, prefix, *_unused):
        # Protocol 2 stored all layers in a single PyTorch nn.LSTM.
        for index, layer in enumerate(module):
            for name, _ in layer.named_parameters():
                old_key = prefix + name.replace("_l0", f"_l{index}")
                if old_key in state_dict:
                    state_dict[prefix + f"{index}.{name}"] = state_dict.pop(old_key)

    def forward(self, inputs, initial):
        initial_hidden, initial_cell = initial
        hidden_states, cell_states = [], []
        for index, layer in enumerate(self):
            if index:
                # Explicit inter-layer dropout uses the PyTorch RNG state, so activation
                # checkpointing replays its mask on CUDA as well as on CPU.
                inputs = F.dropout(inputs, self.dropout, training=self.training)
            directions = slice(2 * index, 2 * index + 2)
            inputs, (hidden, cell) = layer(inputs, (initial_hidden[directions], initial_cell[directions]))
            hidden_states.append(hidden)
            cell_states.append(cell)
        return torch.cat(hidden_states), torch.cat(cell_states)


class MI2LaTeX(nn.Module):
    """Image encoder with a causal decoder and optional bidirectional prefix processing.

    Figure 3 gives the stacked bidirectional layers. To satisfy the conditional
    distribution in §3.3 during training and generation, the two directions see
    only inputs available at the current time. The 512-dimensional paper-width
    hidden state is treated as the concatenation of two 256-dimensional states.
    """

    def __init__(self, vocab_size, pad_id=0, bos_id=1, eos_id=2, embedding_dim=32,
                 hidden_size=512, layers=2, dropout=0.4, channels=PAPER_CHANNELS,
                 bidirectional=False, checkpoint_decoder=True, classifier_bias=True):
        super().__init__()
        if len(channels) != 6 or min(channels) < 1 or channels[-1] % 4:
            raise ValueError("Use six positive CNN widths with a final width divisible by four")
        if hidden_size < 1 or layers < 1:
            raise ValueError("The LSTM needs a positive width and layer count")
        if bidirectional and hidden_size % 2:
            raise ValueError("The combined bidirectional state width must be even")
        if len({pad_id, bos_id, eos_id}) != 3 or not all(
            0 <= index < vocab_size for index in (pad_id, bos_id, eos_id)
        ):
            raise ValueError("PAD, BOS and EOS must be distinct vocabulary entries")
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.hidden_size = hidden_size
        self.layers = layers
        self.channels = tuple(channels)
        self.bidirectional = bidirectional
        self.checkpoint_decoder = checkpoint_decoder

        # Table 1 is printed from output to input. Here the stages follow data flow.
        pool_shapes = {1: (2, 2), 2: (2, 2), 4: (1, 2), 5: (2, 1)}
        blocks = []
        for layer, (in_channels, out_channels) in enumerate(zip((1, *channels[:-1]), channels), start=1):
            use_bn = layer in (3, 5, 6)
            block = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn)]
            if use_bn:
                block.append(nn.BatchNorm2d(out_channels))
            block.append(nn.ReLU(inplace=True))
            if layer in pool_shapes:
                block.append(nn.MaxPool2d(pool_shapes[layer]))
            blocks.append(nn.Sequential(*block))
        self.cnn = nn.Sequential(*blocks)

        feature_channels = channels[-1]
        self.initial_hidden = nn.Linear(feature_channels, layers * hidden_size)
        self.initial_cell = nn.Linear(feature_channels, layers * hidden_size)
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        if bidirectional:
            self.lstm = StackedBidirectionalLSTM(embedding_dim + hidden_size, hidden_size // 2, layers, dropout)
        else:
            self.lstm = nn.ModuleList(
                nn.LSTMCell(embedding_dim + hidden_size if layer == 0 else hidden_size, hidden_size)
                for layer in range(layers)
            )
        self.attention_key = nn.Linear(feature_channels, hidden_size, bias=False)
        self.attention_query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention_score = nn.Linear(hidden_size, 1, bias=False)
        self.attention_output = nn.Linear(hidden_size + feature_channels, hidden_size, bias=False)
        self.classifier = nn.Linear(hidden_size, vocab_size, bias=classifier_bias)
        self.dropout = nn.Dropout(dropout)

        invalid_output = torch.zeros(vocab_size, dtype=torch.bool)
        invalid_output[pad_id] = invalid_output[bos_id] = True
        self.register_buffer("invalid_output", invalid_output, persistent=False)

    def encode(self, images):
        """Encode grayscale [B,1,H,W] with H and W at least 8."""
        features = self.cnn(images)
        _, channels, height, width = features.shape
        position = positional_encoding_2d(channels, height, width, device=features.device, dtype=features.dtype)
        memory = (features + position).flatten(2).transpose(1, 2)
        # §3.3.2: mean the position-augmented memory and initialize h_0 and c_0.
        pooled = memory.mean(dim=1)
        hidden = self.initial_hidden(pooled).tanh().reshape(-1, self.layers, self.hidden_size)
        cell = self.initial_cell(pooled).tanh().reshape(-1, self.layers, self.hidden_size)
        first_output = memory.new_zeros(memory.size(0), self.hidden_size)
        prefix_inputs = (memory.new_empty(memory.size(0), 0, self.lstm.input_size)
                         if self.bidirectional else None)
        state = DecoderState(hidden, cell, first_output, prefix_inputs)
        return Encoded(memory, self.attention_key(memory), state, (height, width))

    def _prefix_states(self, prefix, initial_hidden, initial_cell):
        batch = prefix.size(0)
        shape = (batch, self.layers * 2, self.hidden_size // 2)
        initial = (initial_hidden.reshape(shape).transpose(0, 1).contiguous(),
                   initial_cell.reshape(shape).transpose(0, 1).contiguous())
        hidden, cell = self.lstm(prefix, initial)
        # h_n holds the last forward state and the full reverse state of each layer.
        # The last item of the output sequence has only one reverse timestep.
        return (hidden.transpose(0, 1).reshape(batch, self.layers, self.hidden_size),
                cell.transpose(0, 1).reshape(batch, self.layers, self.hidden_size))

    def _unidirectional_states(self, layer_input, state):
        hidden_states = []
        cell_states = []
        for layer, lstm_cell in enumerate(self.lstm):
            if layer:
                layer_input = self.dropout(hidden_states[-1])
            hidden, cell = lstm_cell(layer_input, (state.hidden[:, layer], state.cell[:, layer]))
            hidden_states.append(hidden)
            cell_states.append(cell)
        return torch.stack(hidden_states, dim=1), torch.stack(cell_states, dim=1)

    def _decode_with_attention(self, layer_input, encoded, state, prefix_inputs):
        # §3.4: a_{it} = beta^T tanh(W_1 h_{t-1} + W_2 e_i).
        query = self.attention_query(state.hidden[:, -1]).unsqueeze(1)
        scores = self.attention_score((encoded.keys + query).tanh()).squeeze(-1)
        # alpha_t = softmax(a_t) over spatial positions, C_t = sum_i alpha_{it} e_i.
        weights = scores.softmax(dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoded.memory).squeeze(1)
        if self.bidirectional:
            prefix = torch.stack(prefix_inputs, dim=1) if isinstance(prefix_inputs, tuple) else prefix_inputs
            hidden, cell = self._prefix_states(prefix, encoded.state.hidden, encoded.state.cell)
        else:
            hidden, cell = self._unidirectional_states(layer_input, state)
        # O_t = tanh(W_3 [h_t, C_t]). The classifier applies W_4 to O_t.
        attention_output = self.attention_output(torch.cat((hidden[:, -1], context), dim=-1)).tanh()
        logits = self.classifier(self.dropout(attention_output))
        return logits, hidden, cell, attention_output, weights

    def decode_step(self, previous_token, encoded, state):
        """Advance one token and return logits, recurrent state and spatial weights."""
        # §3.3.1 and §3.4: x_t = [embedding(y_{t-1}), O_{t-1}].
        layer_input = torch.cat((self.embedding(previous_token), state.attention_output), dim=-1)
        prefix_inputs = state.prefix_inputs
        recompute = self.bidirectional and self.checkpoint_decoder and self.training and torch.is_grad_enabled()
        if recompute:
            if isinstance(prefix_inputs, Tensor):
                prefix_inputs = prefix_inputs.unbind(dim=1)
            prefix_inputs = (*prefix_inputs, layer_input)
        elif self.bidirectional:
            if isinstance(prefix_inputs, tuple):
                prefix_inputs = torch.stack((*prefix_inputs, layer_input), dim=1)
            else:
                prefix_inputs = torch.cat((prefix_inputs, layer_input.unsqueeze(1)), dim=1)
        args = (layer_input, encoded, state, prefix_inputs)
        if recompute:
            # Rebuild attention and the contiguous LSTM prefix in backward. Autograd
            # keeps the dependencies on historical attention and the image encoder.
            logits, hidden, cell, attention_output, weights = checkpoint(
                self._decode_with_attention, *args, use_reentrant=False,
            )
        else:
            logits, hidden, cell, attention_output, weights = self._decode_with_attention(*args)
        return logits, DecoderState(hidden, cell, attention_output, prefix_inputs), weights

    def forward(self, images, decoder_inputs):
        """Teacher forcing, where decoder_inputs starts with BOS."""
        encoded = self.encode(images)
        state = encoded.state
        steps = []
        for previous_token in decoder_inputs.unbind(dim=1):
            logits, state, _ = self.decode_step(previous_token, encoded, state)
            steps.append(logits)
        return torch.stack(steps, dim=1)

    def _log_distribution(self, logits):
        return logits.float().masked_fill(self.invalid_output, -torch.inf).log_softmax(dim=-1)

    def _rollout(self, encoded, max_len, sample, generator=None):
        if max_len < 1:
            raise ValueError("max_len must be positive")
        state = encoded.state
        batch_size = encoded.memory.size(0)
        device = encoded.memory.device
        previous_token = torch.full((batch_size,), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        sum_logprob = torch.zeros(batch_size, device=device)
        steps = []
        for _ in range(max_len):
            logits, state, _ = self.decode_step(previous_token, encoded, state)
            logprob = self._log_distribution(logits)
            if sample:
                next_token = torch.multinomial(logprob.detach().exp(), 1, generator=generator).squeeze(1)
            else:
                next_token = logprob.argmax(dim=-1)
            selected = logprob.gather(1, next_token[:, None]).squeeze(1)
            sum_logprob = sum_logprob + selected.masked_fill(finished, 0.0)
            previous_token = next_token.masked_fill(finished, self.pad_id)
            steps.append(previous_token)
            finished = finished | (next_token == self.eos_id)
            if finished.all():
                break
        return torch.stack(steps, dim=1), sum_logprob

    def sample(self, encoded, max_len, generator=None):
        """Sample categorical trajectories and their differentiable log probabilities."""
        return self._rollout(encoded, max_len, sample=True, generator=generator)

    @torch.no_grad()
    def greedy(self, encoded, max_len=200):
        tokens, _ = self._rollout(encoded, max_len, sample=False)
        return tokens

    @torch.no_grad()
    def beam_search(self, encoded, beam_size=5, max_len=200, *, prefer_completed=False):
        """Batched beam search by summed log probabilities, with EOS beams carried forward."""
        if beam_size < 1 or max_len < 1:
            raise ValueError("beam_size and max_len must be positive")
        batch_size = encoded.memory.size(0)
        device = encoded.memory.device
        memory = encoded.repeat_interleave(beam_size)
        state = memory.state
        previous_token = torch.full((batch_size, beam_size), self.bos_id, dtype=torch.long, device=device)
        scores = torch.full((batch_size, beam_size), -torch.inf, device=device)
        scores[:, 0] = 0.0
        finished = torch.zeros_like(previous_token, dtype=torch.bool)
        history = previous_token.new_empty((batch_size, beam_size, 0))
        offsets = torch.arange(batch_size, device=device)[:, None] * beam_size
        for _ in range(max_len):
            logits, new_state, _ = self.decode_step(previous_token.reshape(-1), memory, state)
            logprob = self._log_distribution(logits).reshape(batch_size, beam_size, self.vocab_size)
            # A finished beam has a single zero-cost transition to an output pad.
            logprob = logprob.masked_fill(finished[:, :, None], -torch.inf)
            logprob[:, :, self.pad_id] = torch.where(finished, 0.0, -torch.inf)
            candidates = (scores[:, :, None] + logprob).flatten(1)
            if beam_size == 1:
                scores, choices = candidates.max(dim=1, keepdim=True)
            else:
                scores, choices = candidates.topk(beam_size, dim=1)
            parents = choices // self.vocab_size
            previous_token = choices % self.vocab_size
            history = torch.cat((history.gather(1, parents[:, :, None].expand(-1, -1, history.size(2))),
                                 previous_token[:, :, None]), dim=2)
            finished = finished.gather(1, parents) | (previous_token == self.eos_id)
            state = new_state.index_select((offsets + parents).reshape(-1))
            if (finished | scores.isneginf()).all():
                break
        if prefer_completed:
            # Beams are sorted by score. Pick the first completed finite beam, or beam zero.
            best = (finished & scores.isfinite()).to(torch.long).argmax(dim=1)
            return history[torch.arange(batch_size, device=device), best]
        return history[:, 0]

    @torch.no_grad()
    def attention_trace(self, encoded, tokens):
        """Replay a selected sequence, including its EOS, to recover each spatial weighting."""
        previous = tokens.new_full((tokens.size(0),), self.bos_id)
        state = encoded.state
        steps = []
        for current in tokens.unbind(dim=1):
            _, state, weights = self.decode_step(previous, encoded, state)
            steps.append(weights)
            previous = current
        return torch.stack(steps, dim=1)

    def parameter_counts(self):
        counts = {name: sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
                  for name, module in self.named_children()}
        counts["total"] = sum(counts.values())
        return counts

    def architecture(self):
        """Describe the instantiated architecture alongside `parameter_counts()`."""
        directions = 2 if self.bidirectional else 1
        lstm_parameters_by_layer = [
            sum(value.numel() for value in layer.parameters() if value.requires_grad)
            for layer in self.lstm
        ]
        return {
            "channels": list(self.channels),
            "embedding_dim": self.embedding.embedding_dim,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "directions": directions,
            "hidden_size_per_direction": self.hidden_size // directions,
            "decoder_recurrence": "bidirectional_known_prefix" if self.bidirectional else "unidirectional",
            "dropout": self.dropout.p,
            "checkpoint_decoder": bool(self.bidirectional and self.checkpoint_decoder),
            "classifier_bias": self.classifier.bias is not None,
            "vocab_size": self.vocab_size,
            "lstm_parameters_by_layer": lstm_parameters_by_layer,
        }
