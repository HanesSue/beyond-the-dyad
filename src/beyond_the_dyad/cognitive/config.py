"""实验设置。每次运行都把全部设置写进输出目录。

方差和标准差分开命名：``*_variance`` 与 ``tau2_grid`` 填方差，
``*_sd`` 与 ``output_noise_sd_grid`` 填标准差。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

MODELS = ("baseline", "partner_only", "fully_pooled", "hierarchical")
CONTEXT_FEATURES = ("year", "year_squared", "fall", "winter")
REPRESENTATIONS = ("cisr", "styledistance")
ADAPTATION_REFERENCES = ("calibration_posterior", "personal_baseline")


@dataclass(frozen=True)
class ExperimentConfig:
    representation: str = "cisr"
    n_components: int = 8  # 训练局 PCA 保留的维数
    random_seed: int = 20261202  # 随机化 PCA 的种子
    calibration_messages: int = (
        10  # 每人最早多少条有效发言用来估计个人基线 b，不评分
    )
    self_history_window: int = 10  # 本人近期表达 h 取最近多少条有效发言
    include_environment: bool = True
    include_self_history: bool = True  # phi 项
    include_echo: bool = True  # kappa 项
    # 只用发言前公开的年份和季节，不用目标消息本身的长度、
    # 推断出的联盟或标签
    environment_features: tuple[str, ...] = CONTEXT_FEATURES
    calendar_origin_year: int = 1901
    environment_prior_sd: float = 1.0
    environment_noise_sd: float = 1.0
    shared_prior_variance: float = 1.0  # v0
    input_noise_variance: float = 1.0  # r
    tau2_grid: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0)
    output_noise_sd_grid: tuple[float, ...] = (0.5, 1.0, 1.5)
    phi_prior_mean: float = 0.0
    phi_prior_sd: float = 0.5
    kappa_prior_mean: float = 0.0
    kappa_prior_sd: float = 0.5
    rho_prior_mean: float = 0.0
    rho_prior_sd: float = 0.5
    # calibration_posterior：rho 读校准结束之后信念的变化；
    # personal_baseline：读相对个人基线 b 的偏移
    adaptation_reference: str = "calibration_posterior"
    # 层级模型读伙伴后验的权重（1 只读伙伴，0 只读共享层），固定，不拟合
    readout_partner_weight: float = 1.0
    models: tuple[str, ...] = MODELS

    @classmethod
    def from_dict(cls, values: dict) -> ExperimentConfig:
        """从 JSON 读出的字典建立设置，列表转成元组。"""
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"未知的设置：{sorted(unknown)}")
        return cls(
            **{
                k: tuple(v) if isinstance(v, list) else v
                for k, v in values.items()
            }
        ).validate()

    def validate(self) -> ExperimentConfig:
        if self.representation not in REPRESENTATIONS:
            raise ValueError(
                "representation 只能是 cisr 或 styledistance；"
                "18 项特征需要另写计数似然"
            )
        if not 1 <= self.n_components <= 768:
            raise ValueError("n_components 应在 1 到 768 之间")
        if self.calibration_messages < 1 or self.self_history_window < 1:
            raise ValueError(
                "calibration_messages 和 self_history_window 应为正整数"
            )
        if self.shared_prior_variance <= 0 or self.input_noise_variance <= 0:
            raise ValueError(
                "shared_prior_variance 和 input_noise_variance 应为正数"
            )
        if not self.tau2_grid or any(t < 0 for t in self.tau2_grid):
            raise ValueError("tau2_grid 不能为空，且不能有负数")
        if not self.output_noise_sd_grid or any(
            s <= 0 for s in self.output_noise_sd_grid
        ):
            raise ValueError("output_noise_sd_grid 不能为空，且应为正数")
        if self.adaptation_reference not in ADAPTATION_REFERENCES:
            raise ValueError(
                f"adaptation_reference 只能是 {ADAPTATION_REFERENCES}"
            )
        if not 0 <= self.readout_partner_weight <= 1:
            raise ValueError("readout_partner_weight 应在 0 到 1 之间")
        if not self.models or set(self.models) - set(MODELS):
            raise ValueError(f"models 只能取自 {MODELS}")
        if set(self.environment_features) - set(CONTEXT_FEATURES):
            raise ValueError(
                f"environment_features 只能取自 {CONTEXT_FEATURES}"
            )
        sds = (
            self.environment_prior_sd,
            self.environment_noise_sd,
            self.phi_prior_sd,
            self.kappa_prior_sd,
            self.rho_prior_sd,
        )
        if any(sd <= 0 for sd in sds):
            raise ValueError("先验和噪声的标准差应为正数")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def coefficient_prior(self, names) -> tuple[list[float], list[float]]:
        """phi、kappa、rho 中给定几项的先验均值和标准差。"""
        return (
            [getattr(self, f"{n}_prior_mean") for n in names],
            [getattr(self, f"{n}_prior_sd") for n in names],
        )
