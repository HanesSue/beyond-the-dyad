"""All active experiment settings, independently serializable for each run."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    representation: str = "cisr"
    n_components: int = 8
    random_seed: int = 20261202
    calibration_messages: int = 10
    self_history_window: int = 10
    include_environment: bool = True
    include_self_history: bool = True
    include_echo: bool = True
    # Public game conditions only: no target length, inferred alliance, or labels.
    environment_features: tuple[str, ...] = ("year", "year_squared", "fall", "winter")
    calendar_origin_year: int = 1901
    environment_prior_sd: float = 1.0
    environment_noise_sd: float = 1.0
    shared_prior_variance: float = 1.0
    input_noise_variance: float = 1.0
    tau2_grid: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0)
    output_noise_sd_grid: tuple[float, ...] = (0.5, 1.0, 1.5)
    phi_prior_mean: float = 0.0
    phi_prior_sd: float = 0.5
    kappa_prior_mean: float = 0.0
    kappa_prior_sd: float = 0.5
    rho_prior_mean: float = 0.0
    rho_prior_sd: float = 0.5
    # The 10-message calibration already establishes a behavioral baseline.
    # Default predicts CHANGES in belief after that cutoff. The older b anchor
    # remains an explicit sensitivity option, not a silently different model.
    adaptation_reference: str = "calibration_posterior"
    # Fixed readout, not an additional fitted parameter in the first experiment.
    readout_partner_weight: float = 1.0
    models: tuple[str, ...] = ("baseline", "partner_only", "fully_pooled", "hierarchical")
    verify_data_hashes: bool = True

    def validate(self):
        if self.representation not in {"cisr", "styledistance"}: raise ValueError("Use cisr or styledistance; raw 18-feature rates require a separate likelihood")
        if self.n_components < 1 or self.n_components > 768: raise ValueError("Invalid n_components")
        if self.calibration_messages < 1 or self.self_history_window < 1: raise ValueError("History sizes must be positive")
        if self.shared_prior_variance <= 0 or self.input_noise_variance <= 0: raise ValueError("Prior/input variances must be positive")
        if not self.tau2_grid or any(t < 0 for t in self.tau2_grid): raise ValueError("tau2_grid must be nonnegative")
        if not self.output_noise_sd_grid or any(s <= 0 for s in self.output_noise_sd_grid): raise ValueError("Noise SD must be positive")
        if self.adaptation_reference not in {"calibration_posterior", "personal_baseline"}: raise ValueError("Unknown reference")
        if not 0 <= self.readout_partner_weight <= 1: raise ValueError("Readout weight outside [0,1]")
        allowed={"baseline", "partner_only", "fully_pooled", "hierarchical"}
        if not self.models or set(self.models)-allowed: raise ValueError("Unknown model")
        if set(self.environment_features)-{"year", "year_squared", "fall", "winter"}: raise ValueError("Only registered pre-message public context is supported")
        for x in (self.environment_prior_sd,self.environment_noise_sd,self.phi_prior_sd,self.kappa_prior_sd,self.rho_prior_sd):
            if x <= 0: raise ValueError("Prior/noise SD must be positive")
        return self

    def to_dict(self): return asdict(self)

    def coefficient_prior(self, names):
        return ([getattr(self,f"{n}_prior_mean") for n in names],
                [getattr(self,f"{n}_prior_sd") for n in names])
