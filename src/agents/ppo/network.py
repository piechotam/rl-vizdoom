"""Recurrent actor-critic for stacked 60x45 RGB frames and game-state features.

The CNN encoder, the game-state MLP and the auxiliary head have the same
layout and names as in ``DuelingQNetwork``, so a trained DQN can initialize
them (``load_dqn_weights``). On top of them sits a fully connected layer, an
optional LSTM (memory of enemies that left the view) and the policy and value
heads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.agents.dqn.network import AUX_HIDDEN, FEATURE_HIDDEN
from src.preprocessing import FRAME_CHANNELS, FRAME_HEIGHT, FRAME_WIDTH

LSTMState = tuple[torch.Tensor, torch.Tensor]  # (h, c), each (1, B, hidden)
# Parts shared with the DQN network (same names and shapes)
DQN_SHARED_PREFIXES = ("encoder.", "features.", "aux.")


def _init(layer: nn.Linear, std: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class RecurrentActorCritic(nn.Module):
    def __init__(
        self,
        num_actions: int,
        stack_size: int = 4,
        hidden: int = 512,
        feature_dim: int = 0,
        aux_dim: int = 0,
        lstm: bool = True,
        lstm_hidden: int = 256,
    ) -> None:
        super().__init__()
        in_channels = stack_size * FRAME_CHANNELS
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, FRAME_HEIGHT, FRAME_WIDTH)
            n_conv = self.encoder(dummy).shape[1]
        self.features = (
            nn.Sequential(nn.Linear(feature_dim, FEATURE_HIDDEN), nn.ReLU())
            if feature_dim
            else None
        )
        n_in = n_conv + (FEATURE_HIDDEN if feature_dim else 0)
        self.body = nn.Sequential(_init(nn.Linear(n_in, hidden), np.sqrt(2)), nn.ReLU())
        self.lstm_hidden = lstm_hidden
        self.lstm = nn.LSTM(hidden, lstm_hidden) if lstm else None
        if self.lstm is not None:
            for name, param in self.lstm.named_parameters():
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "weight" in name:
                    nn.init.orthogonal_(param, 1.0)
        n_out = lstm_hidden if lstm else hidden
        self.policy = _init(nn.Linear(n_out, num_actions), 0.01)
        self.value = _init(nn.Linear(n_out, 1), 1.0)
        self.aux = (
            nn.Sequential(
                nn.Linear(n_conv, AUX_HIDDEN), nn.ReLU(), nn.Linear(AUX_HIDDEN, aux_dim)
            )
            if aux_dim
            else None
        )

    def initial_state(self, batch: int, device: torch.device | str) -> LSTMState:
        size = self.lstm_hidden if self.lstm is not None else 1
        zeros = torch.zeros(1, batch, size, device=device)
        return zeros, zeros.clone()

    def forward(
        self,
        x: torch.Tensor,
        features: torch.Tensor | None,
        state: LSTMState,
        done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, LSTMState]:
        """Run ``T`` steps of ``B`` games.

        Inputs are time-major and flattened: ``x`` is ``(T * B, C, H, W)``
        uint8, ``done`` is ``(T * B,)`` and marks the first step of a new
        episode (the LSTM state is zeroed before that step). Returns policy
        logits ``(T * B, A)``, values ``(T * B,)``, auxiliary logits and the
        final state.
        """
        conv = self.encoder(x.float() / 255.0)
        aux = self.aux(conv) if self.aux is not None else None
        h = conv
        if self.features is not None:
            if features is None:
                raise ValueError("this network needs game-state features")
            h = torch.cat([conv, self.features(features)], dim=1)
        h = self.body(h)
        if self.lstm is not None:
            batch = state[0].shape[1]
            h_seq = h.reshape(-1, batch, h.shape[-1])
            keep = (1.0 - done.float()).reshape(-1, batch)
            outputs = []
            hc, cc = state
            for t in range(h_seq.shape[0]):
                k = keep[t].view(1, -1, 1)
                out, (hc, cc) = self.lstm(h_seq[t : t + 1], (hc * k, cc * k))
                outputs.append(out)
            h = torch.cat(outputs).reshape(-1, self.lstm_hidden)
            state = (hc, cc)
        return self.policy(h), self.value(h).squeeze(-1), aux, state


def load_dqn_weights(model: RecurrentActorCritic, path: str | Path) -> list[str]:
    """Copy the encoder, game-state MLP and aux head of a DQN checkpoint.

    Only tensors whose name and shape match are copied; returns their names.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    own = model.state_dict()
    copied = {
        name: tensor
        for name, tensor in checkpoint["model"].items()
        if name.startswith(DQN_SHARED_PREFIXES)
        and name in own
        and own[name].shape == tensor.shape
    }
    model.load_state_dict(copied, strict=False)
    return sorted(copied)
