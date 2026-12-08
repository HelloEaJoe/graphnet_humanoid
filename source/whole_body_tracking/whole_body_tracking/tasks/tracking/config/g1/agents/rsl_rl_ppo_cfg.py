from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
@configclass
class BodyActorCriticCfg(RslRlPpoActorCriticCfg):
    nbodies: int = 29
    env_name: str = "g1"
    actor_type: str = 'mlp'
    critic_type: str = 'mlp'
    dim_feedforward: int = 512
    nheads: int = 4
    nlayers: int = 2
    is_mixed: bool = False
    mu_activation: str = "tanh"
    device: str = "cuda:0"
    embedding_dim: int = 128
    use_graphnet_tokenizer: bool = False
    graphnet_tokenizer_nlayers: int = 2
    graphnet_tokenizer_hidden_dim: int = 256
    graphnet_tokenizer_activation: str = "elu"  # Activation for GraphNet tokenizer

@configclass
class G1FlatPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "g1_flat"
    empirical_normalization = True #TODO
    policy = BodyActorCriticCfg(
        class_name = "GnnActorCritic",
        init_noise_std=1.0, #TODO std初始随机值
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu", #TODO 函数长什么样子
        # GraphNet tokenizer parameters
        use_graphnet_tokenizer = True,
        graphnet_tokenizer_hidden_dim=256,
        graphnet_tokenizer_nlayers=2,
        graphnet_tokenizer_activation="elu",  # Activation for GraphNet tokenizer
        nbodies = 31,
        env_name = "g1",
        actor_type = 'graphnet',
        critic_type = 'graphnet',
        dim_feedforward = 512,
        nheads = 4,
        nlayers = 2,
        is_mixed = False,
        mu_activation = "tanh",
        device = "cuda:0",
        embedding_dim = 128,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True, #TODO clip的作用是什么
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive", #TODO
        gamma=0.99, #TODO
        lam=0.95, #TODO
        desired_kl=0.01,  #TODO
        max_grad_norm=1.0, #TODO
    )


LOW_FREQ_SCALE = 0.5


@configclass
class G1FlatLowFreqPPORunnerCfg(G1FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.num_steps_per_env = round(self.num_steps_per_env * LOW_FREQ_SCALE)
        self.algorithm.gamma = self.algorithm.gamma ** (1 / LOW_FREQ_SCALE)
        self.algorithm.lam = self.algorithm.lam ** (1 / LOW_FREQ_SCALE)