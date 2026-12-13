from functools import cache
from typing import TYPE_CHECKING

import torch
from einops import repeat
from torch import nn

if TYPE_CHECKING:
    from .model import WildfireModel


class BaseTrainer:
    """Base trainer for calibrating a [`WildfireModel`][pytorchfire.WildfireModel].

    Attributes:
        model (WildfireModel): Model to calibrate.
        lr (float): Optimizer learning rate (recommended `4e-3` to `1e-2`).
        optimizer (torch.optim.Optimizer): Optimizer (defaults to `AdamW`).
        max_epochs (int): Training epochs (recommended `>= 10`).
        max_steps (int): Maximum simulation steps per rollout.
        steps_update_interval (int): Step increment per iteration inside an epoch.
        update_steps_first (int): Initial steps attached to the autograd graph.
        update_steps_last (int): Final steps attached to the autograd graph.
        update_steps_in_between (int): Evenly spaced intermediate steps attached to the autograd graph.
        device (torch.device): Training device.
        seed (int | None): Optional RNG seed.
    """

    model: 'WildfireModel'
    lr: float
    optimizer: torch.optim.Optimizer
    max_epochs: int
    max_steps: int
    steps_update_interval: int
    update_steps_first: int
    update_steps_last: int
    update_steps_in_between: int
    device: torch.device
    seed: int | None

    def __init__(self, model: 'WildfireModel', optimizer: torch.optim.Optimizer = None,
                 device: torch.device = torch.device('cpu')):
        """Initialize the trainer with `model`, optional `optimizer` (default `AdamW`), and `device`."""
        self.model = model
        self.lr = 0.005
        if optimizer is None:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)
        self.optimizer = optimizer
        self.max_epochs = 10
        self.max_steps = 300
        self.steps_update_interval = 10

        self.update_steps_first = 3
        self.update_steps_last = 4
        self.update_steps_in_between = 5

        self.device = device
        self.seed = None

    def reset(self):
        """Reset model state and reinitialize `AdamW` with `self.lr`."""
        self.model.reset(seed=self.seed)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr)

    @staticmethod
    @cache
    def steps_to_attach(max_steps: int, update_steps_first: int, update_steps_last: int,
                        update_steps_in_between: int) -> list[int]:
        """Return sorted step indices whose ignition probabilities are attached to `accumulator`."""
        if max_steps <= update_steps_first + update_steps_last + update_steps_in_between:
            return sorted(range(max_steps))
        update_steps = set()

        update_steps.update(range(update_steps_first))
        update_steps.update(range(max_steps - update_steps_last, max_steps))

        start = update_steps_first
        end = max_steps - update_steps_last
        steps_in_between = end - start
        interval = steps_in_between // (update_steps_in_between + 1)
        for i in range(1, update_steps_in_between + 1):
            update_steps.add(start + i * interval)

        return sorted(update_steps)

    def check_if_attach(self, current_steps: int, max_steps: int) -> bool:
        """Return whether `current_steps` should be attached to the autograd graph."""
        return current_steps in self.steps_to_attach(max_steps, self.update_steps_first, self.update_steps_last,
                                                     self.update_steps_in_between)

    @staticmethod
    def criterion(inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute bounding-box cropped `BCEWithLogitsLoss + pooled MSELoss` between `[H, W]` float tensors."""
        inputs = inputs.float()
        target = target.float()

        non_zero_indices = torch.nonzero(inputs + target)
        if non_zero_indices.numel() > 0:
            min_row, min_col = non_zero_indices.min(dim=0)[0]
            max_row, max_col = non_zero_indices.max(dim=0)[0]
            inputs = inputs[min_row:max_row + 1, min_col:max_col + 1]
            target = target[min_row:max_row + 1, min_col:max_col + 1]

        bce_loss_fn = nn.BCEWithLogitsLoss()
        bce_loss = bce_loss_fn(inputs, target)

        window_size = min(4, inputs.shape[0], inputs.shape[1])
        stride = window_size

        inputs = repeat(inputs, 'h w -> 1 1 h w')
        target = repeat(target, 'h w -> 1 1 h w')

        avg_pool = nn.AvgPool2d(kernel_size=window_size, stride=stride)

        inputs_avg = avg_pool(inputs)
        target_avg = avg_pool(target)

        mse_loss_fn = nn.MSELoss()
        mse_loss = mse_loss_fn(inputs_avg, target_avg)

        return bce_loss + mse_loss

    def backward(self, loss: torch.Tensor):
        """Back-propagate scalar `loss`, step optimizer, and clamp physical parameters to valid bounds."""
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        with torch.no_grad():
            self.model.a.clamp_(min=0.0, max=1.0)
            self.model.c_1.clamp_(min=0.0, max=1.0)
            self.model.c_2.clamp_(min=0.0, max=1.0)
            self.model.c_3.clamp_(min=-0.5, max=0.5)
            self.model.p_h.clamp_(min=0.2, max=1.0)

    def train(self):
        """Placeholder training loop; override in a subclass to supply real targets and dynamic inputs."""
        print('Modify the train method to train your model')

        # Remove this line after implementing the train method
        self.model.initial_ignition = (torch.rand_like(self.model.initial_ignition, dtype=torch.float) > .9)

        self.reset()
        self.model.to(self.device)
        self.model.train()

        max_iterations = self.max_steps // self.steps_update_interval

        for epochs in range(self.max_epochs):
            self.model.reset()
            epoch_seed = self.model.seed
            running_loss = 0.0
            for iterations in range(max_iterations):
                iter_max_steps = min(self.max_steps, (iterations + 1) * self.steps_update_interval)
                for steps in range(iter_max_steps):
                    self.model.compute(attach=self.check_if_attach(steps, iter_max_steps))

                outputs = self.model.accumulator
                targets = self.model.accumulator  # replace with your target

                loss = self.criterion(outputs, targets)
                running_loss += loss.item()

                self.backward(loss)
                self.model.reset(epoch_seed)

                print(
                    f"Epoch [{epochs + 1}/{self.max_epochs}],"
                    f"Iteration {iterations + 1}/{max_iterations},"
                    f"Epoch Loss: {running_loss / max_iterations}"
                )

    def evaluate(self):
        """Placeholder evaluation loop; override in a subclass to log or compare against observations."""
        print('Modify the evaluate method to evaluate your model')

        self.reset()
        self.model.to(self.device)
        self.model.eval()

        with torch.no_grad():
            for steps in range(self.max_steps):
                self.model.compute()
                print(f"Step [{steps + 1}/{self.max_steps}]")
