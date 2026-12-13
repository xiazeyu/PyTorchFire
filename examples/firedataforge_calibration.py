"""Calibrate PyTorchFire parameters (a, p_h, c_1, c_2) against a FireDataForge event's final perimeter.

Usage:
    python firedataforge_calibration.py /path/to/output/CA3432611848120191010 --device cuda:0 --max_epochs 30
"""

import argparse
import shlex
from datetime import timedelta

import torch
from tqdm import tqdm

from pytorchfire import BaseTrainer, load_event
from pytorchfire.utils import jaccard_index


class FireDataForgeTrainer(BaseTrainer):
    """Calibrate a WildfireModel against one FireDataForge event's perimeter."""

    def __init__(self, model, event, device, steps):
        super().__init__(model, device=device)
        self.event = event
        self.max_steps = steps
        self.span = (event.t_end - event.t_start) if (event.t_start and event.t_end) else None
        self.dt = self.span / steps if self.span else timedelta(hours=1)

    def fit(self):
        target = self.event.target(device=self.device).float()

        self.reset()
        self.model.to(self.device)
        self.model.train()

        best = {"jaccard": -1.0}
        with tqdm(range(self.max_epochs), desc="calibrating") as bar:
            for epoch in bar:
                self.model.reset()
                epoch_seed = self.model.seed
                self.model.wind_velocity.zero_()
                self.model.wind_towards_direction.zero_()

                clock = self.event.clock(self.dt, start=self.event.t_start)
                start_time = clock.now
                for step in range(self.max_steps):
                    clock.apply_wind(self.model)
                    self.model.compute(attach=self.check_if_attach(step, self.max_steps))
                    if self.span is not None and start_time is not None:
                        clock.tick((start_time + self.span * (step + 1) / self.max_steps) - clock.now)
                    else:
                        clock.tick()

                loss = self.criterion(self.model.accumulator, target)

                affected = self.model.state[0] | self.model.state[1]
                jac = jaccard_index(target.bool(), affected)
                # Snapshot exact float parameters that produced `jac` before stepping the optimizer.
                params = {k: getattr(self.model, k).item()
                          for k in ("a", "p_h", "c_1", "c_2")}
                if jac > best["jaccard"]:
                    best = {"jaccard": jac, "seed": epoch_seed, **params}

                self.backward(loss)
                bar.set_postfix(
                    loss=round(loss.item(), 4),
                    jaccard=round(jac, 4),
                    **{k: round(v, 4) for k, v in params.items()},
                )

                self.model.reset(seed=epoch_seed)

        return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir",
                        help="FireDataForge event directory (output/<event_id>)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_epochs", type=int, default=30)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--p_h", type=float, default=0.4)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.max_epochs <= 0:
        parser.error("--max_epochs must be positive")

    device = torch.device(args.device)
    event = load_event(args.event_dir)
    if not event.has("burn_perimeter"):
        raise FileNotFoundError(
            f"Event {event.event_id} has no burn_perimeter layer to calibrate against")
    print(event)

    model = event.build_model(params={"p_h": torch.tensor(args.p_h)},
                              wind_frame=None, keep_acc_mask=False, device=device)

    trainer = FireDataForgeTrainer(model, event, device=device, steps=args.steps)
    trainer.max_epochs = args.max_epochs
    trainer.lr = args.lr

    best = trainer.fit()
    print("\nbest calibration:")
    for key, value in best.items():
        print(f"  {key:8s}: {value}")
    print("\nreplay it with:")
    print(f"  python firedataforge_simulate.py {shlex.quote(args.event_dir)} "
          f"--steps {args.steps} --a {best['a']!r} --p_h {best['p_h']!r} "
          f"--c_1 {best['c_1']!r} --c_2 {best['c_2']!r} --seed {best['seed']} "
          f"--device {shlex.quote(args.device)}")


if __name__ == "__main__":
    main()
