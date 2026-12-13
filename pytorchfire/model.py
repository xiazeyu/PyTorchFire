import torch
from einops import repeat, reduce
from torch import nn

DEFAULT_SIZE = 500


# noinspection PyAttributeOutsideInit
class WildfireModel(nn.Module):
    """Differentiable GPU-accelerated wildfire Cellular Automata (CA) model.

    Based on [Alexandridis et al. (2008)](https://doi.org/10.1016/j.amc.2008.06.046).
    Cell-to-neighbor propagation probability:

    $$ p_\\text{propagate} = p_h (1 + p_\\text{veg}) (1 + p_\\text{den}) (1 + p_\\text{fuel}) p_w p_s p_t $$

    where:

    $$ p_w = \\exp(c_1 V_w) \\exp(c_2 V_w (\\cos(\\theta_w) - 1)) $$

    $$ p_s = \\exp(a \\theta_s) $$

    $$ p_t = \\exp(c_3 \\cdot (T - T_\\text{ref}) / (T_\\text{ref} + 273.15)) $$

    Mapped into the unit interval via:

    $$ f_p(x) = \\tanh(c \\cdot x) \\text{, where } c=1.1486328125 $$

    and combined across 8 neighbors:

    $$ p_{\\text{ignite}, i} = 1 - \\prod_{j=1}^{8} (1 - p_{\\text{propagate}, i, j}) $$

    Attributes:
        keep_acc_mask (bool): Keep `accumulator_mask` for visualization (default `False`).
        a (nn.Parameter): Scalar slope scaling factor (`[]`, float).
        p_h (nn.Parameter): Scalar baseline propagation probability (`[]`, float).
        c_1 (nn.Parameter): Scalar wind velocity scaling factor (`[]`, float).
        c_2 (nn.Parameter): Scalar wind direction scaling factor (`[]`, float).
        c_3 (nn.Parameter): Scalar temperature anomaly scaling factor (`[]`, float; `0` disables).
        p_continue (nn.Parameter): Non-learnable probability a burning cell stays burning (`[]`, float).
        p_veg (torch.Tensor): Vegetation-type factor (`[H, W]`, float).
        p_den (torch.Tensor): Vegetation-density factor (`[H, W]`, float).
        p_fuel (torch.Tensor): SB40 fuel model factor in `[0, 1]` (`[H, W]`, float; default `0.0`).
        wind_velocity (torch.Tensor): Wind speed in m/s (`[H, W]`, float).
        wind_towards_direction (torch.Tensor): Wind direction in degrees CCW from +x / East (`[H, W]`, float).
        slope (torch.Tensor): Neighbor slopes in degrees (`[H, W, 3, 3]`, float).
        temperature (torch.Tensor): Ambient temperature in °C (`[H, W]`, float; default `20.0`).
        T_ref (torch.Tensor): Reference temperature in °C (`[H, W]`, float; default `20.0`).
        initial_ignition (torch.Tensor): Initial burning mask (`[H, W]`, bool).
        state (torch.Tensor): Cell states (`[2, H, W]`, bool): `[0, 0]` burnable, `[1, 0]` burning, `[0, 1]` burned.
        accumulator (torch.Tensor): Soft burn accumulator for backpropagation (`[H, W]`, float, training mode).
        accumulator_mask (torch.Tensor): Mask of accumulated rings (`[H, W]`, bool, when `keep_acc_mask=True`).
        seed (int): RNG seed (update via `reset(seed)`).

    Examples:
        ```python
        from pytorchfire import WildfireModel

        model = WildfireModel().cuda()
        for _ in range(100):
            model.compute()
        ```
    """

    keep_acc_mask: bool
    a: nn.Parameter
    p_h: nn.Parameter
    c_1: nn.Parameter
    c_2: nn.Parameter
    c_3: nn.Parameter
    T_ref: torch.Tensor
    p_continue: nn.Parameter
    p_veg: torch.Tensor
    p_den: torch.Tensor
    p_fuel: torch.Tensor
    wind_velocity: torch.Tensor
    wind_towards_direction: torch.Tensor
    slope: torch.Tensor
    temperature: torch.Tensor
    initial_ignition: torch.Tensor
    state: torch.Tensor
    accumulator: torch.Tensor
    accumulator_mask: torch.Tensor
    seed: int

    def __init__(self, env_data: dict = None, params: dict = None, keep_acc_mask: bool = False):
        """Initialize the wildfire CA model.

        Parameters:
            env_data (dict): Optional overrides for `p_veg`, `p_den`, `p_fuel`,
                `wind_velocity`, `wind_towards_direction`, `slope`, `temperature`,
                `T_ref`, and `initial_ignition`.
            params (dict): Optional scalar overrides for `a`, `p_h`, `c_1`, `c_2`,
                `c_3`, and `p_continue`.
            keep_acc_mask (bool): Store `accumulator_mask` during training (default `False`).
        """
        super(WildfireModel, self).__init__()

        env_data = {} if env_data is None else env_data
        params = {} if params is None else params
        self.keep_acc_mask = keep_acc_mask

        self.register_parameter('a', nn.Parameter(params.get('a', torch.tensor(.0))))
        self.register_parameter('p_h', nn.Parameter(params.get('p_h', torch.tensor(.3))))
        self.register_parameter('c_1', nn.Parameter(params.get('c_1', torch.tensor(.0))))
        self.register_parameter('c_2', nn.Parameter(params.get('c_2', torch.tensor(.0))))
        # Match c_2's device/dtype so callers omitting c_3 work on GPU.
        self.register_parameter('c_3', nn.Parameter(params.get('c_3', torch.zeros_like(self.c_2.data))))
        self.register_parameter('p_continue',
                                nn.Parameter(params.get('p_continue', torch.tensor(.3)), requires_grad=False))

        self.register_buffer('p_veg', env_data.get('p_veg', torch.zeros(DEFAULT_SIZE, DEFAULT_SIZE)))
        self.register_buffer('p_den', env_data.get('p_den', torch.zeros_like(self.p_veg)))
        self.register_buffer('p_fuel', env_data.get('p_fuel', torch.zeros_like(self.p_veg)))
        self.register_buffer('wind_velocity', env_data.get('wind_velocity', torch.zeros_like(self.p_veg)))
        self.register_buffer('wind_towards_direction',
                             env_data.get('wind_towards_direction', torch.zeros_like(self.p_veg)))
        self.register_buffer('slope', env_data.get('slope', repeat(torch.zeros_like(self.p_veg), 'h w -> h w 3 3')))
        self.register_buffer('temperature', env_data.get('temperature', torch.full_like(self.p_veg, 20.0)))
        self.register_buffer('T_ref', env_data.get('T_ref', torch.full_like(self.p_veg, 20.0)))
        self.register_buffer('initial_ignition',
                             env_data.get('initial_ignition', torch.zeros_like(self.p_veg, dtype=torch.bool)))
        self.register_buffer('state', self._initialize_state(self.initial_ignition))
        if self.training:
            self.register_buffer('accumulator', self._initialize_accumulator(self.initial_ignition))
            if self.keep_acc_mask:
                self.register_buffer('accumulator_mask', self._initialize_accumulator_mask(self.accumulator))
        self.seed = self._initialize_seed()

        self.sanity_check()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Back-fill neutral defaults for legacy checkpoints saved before c_3/p_fuel/temperature.
        new_keys = [prefix + k for k in ('c_3', 'p_fuel', 'temperature', 'T_ref')]
        p_veg, c_2 = state_dict.get(prefix + 'p_veg'), state_dict.get(prefix + 'c_2')
        if p_veg is not None and c_2 is not None and not any(k in state_dict for k in new_keys):
            state_dict[prefix + 'c_3'] = torch.zeros_like(c_2)
            state_dict[prefix + 'p_fuel'] = torch.zeros_like(p_veg)
            state_dict[prefix + 'temperature'] = torch.full_like(p_veg, 20.0)
            state_dict[prefix + 'T_ref'] = torch.full_like(p_veg, 20.0)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sanity_check(self):
        """Assert consistent shapes, dtypes, and devices across all parameters and buffers."""
        assert self.a.shape == self.p_h.shape == self.c_1.shape == self.c_2.shape == self.c_3.shape == self.p_continue.shape == ()
        assert (
                self.p_veg.shape == self.p_den.shape == self.p_fuel.shape == self.wind_velocity.shape == self.wind_towards_direction.shape == self.temperature.shape == self.T_ref.shape == self.initial_ignition.shape)
        assert self.slope.shape == (*self.p_veg.shape, 3, 3)
        assert self.state.shape == (2, *self.p_veg.shape)
        assert (
                self.a.device == self.p_h.device == self.c_1.device == self.c_2.device == self.c_3.device == self.p_continue.device == self.p_veg.device == self.p_den.device == self.p_fuel.device == self.wind_velocity.device == self.wind_towards_direction.device == self.temperature.device == self.T_ref.device == self.slope.device == self.initial_ignition.device == self.state.device)
        assert self.initial_ignition.dtype == self.state.dtype == torch.bool
        if self.training:
            assert self.accumulator.shape == self.initial_ignition.shape
            assert self.accumulator.device == self.state.device
            if self.keep_acc_mask:
                assert self.accumulator_mask.shape == self.accumulator.shape
                assert self.accumulator_mask.device == self.state.device
                assert self.accumulator_mask.dtype == torch.bool

    @staticmethod
    def _initialize_state(initial_ignition: torch.Tensor) -> torch.Tensor:
        return torch.stack((initial_ignition.clone(), torch.zeros_like(initial_ignition, dtype=torch.bool)), dim=0)

    @staticmethod
    def _initialize_accumulator(initial_ignition: torch.Tensor) -> torch.Tensor:
        return (initial_ignition.clone() * 1.0).requires_grad_(True)

    @staticmethod
    def _initialize_accumulator_mask(accumulator: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(accumulator, dtype=torch.bool)

    @staticmethod
    def _initialize_seed(seed: int = None) -> int:
        seed = seed if seed is not None else torch.Generator().seed()
        torch.manual_seed(seed)
        return seed

    def reset(self, seed: int = None):
        """Reset simulation state, accumulator, and RNG (generates a new seed if omitted)."""
        self.sanity_check()

        self.state = self._initialize_state(self.initial_ignition)
        if self.training:
            self.accumulator = self._initialize_accumulator(self.initial_ignition)
            if self.keep_acc_mask:
                self.accumulator_mask = self._initialize_accumulator_mask(self.accumulator)
        self.seed = self._initialize_seed(seed)

    def detach_accumulator(self):
        """Detach `accumulator` from the autograd graph while keeping it differentiable for future steps."""
        if self.training:
            self.accumulator = self.accumulator.detach().clone().requires_grad_(True)

    def p_ignite(self) -> torch.Tensor:
        """Return differentiable per-cell ignition probability (`[H, W]`, float) from current neighbors."""
        burning, _ = self.state

        # Shift directional slope factors from source cell to target cell so
        # p_s[dst, a, b] uses the slope from the burning source into dst.
        p_s_raw = torch.exp(self.a * self.slope)
        p_s = torch.ones_like(p_s_raw)
        p_s[:-1, :-1, 0, 0] = p_s_raw[1:, 1:, 0, 0]
        p_s[:-1, :, 0, 1] = p_s_raw[1:, :, 0, 1]
        p_s[:-1, 1:, 0, 2] = p_s_raw[1:, :-1, 0, 2]
        p_s[:, :-1, 1, 0] = p_s_raw[:, 1:, 1, 0]
        p_s[:, 1:, 1, 2] = p_s_raw[:, :-1, 1, 2]
        p_s[1:, :-1, 2, 0] = p_s_raw[:-1, 1:, 2, 0]
        p_s[1:, :, 2, 1] = p_s_raw[:-1, :, 2, 1]
        p_s[1:, 1:, 2, 2] = p_s_raw[:-1, :-1, 2, 2]

        # Neighbor propagation angles (deg CCW from +x / East).
        wind_offset = torch.tensor([[3, 2, 1], [4, 0, 0], [5, 6, 7]], device=p_s.device) * 45

        wind_offset_tiled = repeat(wind_offset, 'c1 c2 -> 1 1 c1 c2', c1=3, c2=3)
        wind_towards_direction_expanded = repeat(self.wind_towards_direction, 'h w -> h w 1 1')
        wind_velocity_expanded = repeat(self.wind_velocity, 'h w -> h w 1 1')
        p_w = torch.exp(self.c_1 * wind_velocity_expanded) * torch.exp(self.c_2 * wind_velocity_expanded * (
                torch.cos(torch.deg2rad((wind_offset_tiled - wind_towards_direction_expanded) % 360)) - 1))

        T_anomaly = (self.temperature - self.T_ref) / (self.T_ref + 273.15)
        p_t = torch.exp(self.c_3 * T_anomaly)

        p_propagate = repeat(
            self.p_h * (1 + self.p_veg) * (1 + self.p_den) * (1 + self.p_fuel) * p_t,
            'h w -> h w 1 1'
        ) * p_s * p_w

        prob_like_act_c = 1.1486328125
        p_propagate = torch.tanh(prob_like_act_c * p_propagate)

        # Gather neighbor propagation probabilities without out-of-bounds access.
        p_out = torch.zeros_like(p_propagate)
        p_out[:-1, :-1, 0, 0] = torch.where(burning[1:, 1:], p_propagate[:-1, :-1, 0, 0], 0)
        p_out[:-1, :, 0, 1] = torch.where(burning[1:, :], p_propagate[:-1, :, 0, 1], 0)
        p_out[:-1, 1:, 0, 2] = torch.where(burning[1:, :-1], p_propagate[:-1, 1:, 0, 2], 0)
        p_out[:, :-1, 1, 0] = torch.where(burning[:, 1:], p_propagate[:, :-1, 1, 0], 0)
        p_out[:, 1:, 1, 2] = torch.where(burning[:, :-1], p_propagate[:, 1:, 1, 2], 0)
        p_out[1:, :-1, 2, 0] = torch.where(burning[:-1, 1:], p_propagate[1:, :-1, 2, 0], 0)
        p_out[1:, :, 2, 1] = torch.where(burning[:-1, :], p_propagate[1:, :, 2, 1], 0)
        p_out[1:, 1:, 2, 2] = torch.where(burning[:-1, :-1], p_propagate[1:, 1:, 2, 2], 0)
        p_out = 1 - reduce(1 - p_out, 'h w c1 c2 -> h w', 'prod', c1=3, c2=3)

        return p_out

    def compute(self, attach: bool = False):
        """Advance the CA by one step.

        Parameters:
            attach (bool): Attach newly ignited cells' probabilities to `accumulator` for backprop.
        """
        burning, burned = self.state
        new_state = self.state.clone()
        new_burning, new_burned = new_state

        p_ignite = self.p_ignite()
        rand_propagate, rand_continue = torch.rand_like(p_ignite), torch.rand_like(p_ignite)

        burnable = ~(burning | burned)
        new_burning_digits = torch.where(burnable, nn.functional.relu(p_ignite - rand_propagate), 0)
        new_burning_mask = new_burning_digits > 0

        if self.training:
            if attach:
                self.accumulator = self.accumulator + torch.where(new_burning_mask, p_ignite, 0)
                if self.keep_acc_mask:
                    self.accumulator_mask[new_burning_mask] = True
            else:
                self.accumulator = self.accumulator + torch.where(new_burning_mask, p_ignite.detach(), 0)
        new_burning[new_burning_mask] = True

        will_burn_out_digits = torch.where(burning, nn.functional.relu(rand_continue - self.p_continue), 0)
        will_burn_out_mask = will_burn_out_digits > 0
        new_burning[will_burn_out_mask] = False
        new_burned[will_burn_out_mask] = True

        self.state = new_state
