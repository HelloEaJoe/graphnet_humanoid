from __future__ import annotations
import numpy as np

import torch
import torch.nn as nn
from torch.distributions import Normal
from torch.nn.modules import rnn

from whole_body_tracking.modules.transformers import MLP, Transformer, BodyTransformer, BodyActor, BodyCritic, GraphNet
from rsl_rl.modules import (
    ActorCritic,
)



import torch
import torch.nn as nn
from torch.distributions import Normal

from rsl_rl.utils import resolve_nn_activation

class GnnActorCritic(ActorCritic):
    def __init__(
        self,
        num_actor_obs,
        num_critic_obs,
        num_actions,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=1.0,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs.keys()])
            )
        super().__init__(
            num_actions=num_actions,
            num_actor_obs=num_actor_obs,
            num_critic_obs=num_critic_obs,
            **kwargs,
        )

        ####################################################################
        # BodyTranformer中多余的参数

        actor_type = kwargs['actor_type']
        critic_type = kwargs['critic_type']
        env_name = kwargs['env_name']
        nbodies = kwargs['nbodies']
        dim_feedforward = kwargs['dim_feedforward']
        nheads = kwargs['nheads']
        nlayers = kwargs['nlayers']
        is_mixed = kwargs['is_mixed']
        mu_activation = kwargs['mu_activation']
        device = kwargs['device']
        embedding_dim = num_actor_obs
        
        #####################################################################
        # GraphNet tokenizer parameters (optional)
        use_graphnet_tokenizer = kwargs.get('use_graphnet_tokenizer', False)
        graphnet_tokenizer_hidden_dim = kwargs.get('graphnet_tokenizer_hidden_dim', dim_feedforward)
        graphnet_tokenizer_nlayers = kwargs.get('graphnet_tokenizer_nlayers', 2)
        # Handle activation: can be string or already a module
        graphnet_tokenizer_activation_param = kwargs.get('graphnet_tokenizer_activation', activation)
        if isinstance(graphnet_tokenizer_activation_param, str):
            graphnet_tokenizer_activation = get_activation(graphnet_tokenizer_activation_param)
        else:
            graphnet_tokenizer_activation = graphnet_tokenizer_activation_param
        
        # Shared GraphNet feature extractor (if both actor and critic use graphnet)
        # Following PIC paper: permutation-invariant GNN features are shared between actor and critic
        shared_graphnet = None
        if actor_type == "graphnet" and critic_type == "graphnet":
            # Create shared permutation-invariant GraphNet feature extractor
            # This learns enhanced representations that are used by both actor and critic
            shared_graphnet = GraphNet(env_name, embedding_dim, hidden_dim=dim_feedforward, nlayers=nlayers, activation=get_activation(activation), perm_invariant=True)
            print("Using shared GraphNet feature extractor for both actor and critic")

        if actor_type == 'mlp':
            actor_net = MLP(embedding_dim*nbodies, hidden_sizes=(dim_feedforward,dim_feedforward))
        elif actor_type == 'transformer':
            actor_net = Transformer(embedding_dim, dim_feedforward=dim_feedforward, nhead=nheads, nlayers=nlayers)
        elif actor_type == "body_transformer":
            actor_net = BodyTransformer(env_name, embedding_dim, dim_feedforward=dim_feedforward, nhead=nheads, num_layers=nlayers, is_mixed=is_mixed, first_hard_layer=0)
        elif actor_type == "graphnet":
            if shared_graphnet is not None:
                actor_net = shared_graphnet  # Use shared feature extractor
            else:
                actor_net = GraphNet(env_name, embedding_dim, hidden_dim=dim_feedforward, nlayers=nlayers, activation=get_activation(activation), perm_invariant=False)
        else:
            print("invalid actor type")
            return
        print("actor_type:",actor_type)
        self.actor = BodyActor(
            env_name, 
            actor_net, 
            embedding_dim=embedding_dim, 
            action_dim=num_actions, 
            stack_time=False, 
            global_input=actor_type=='mlp', 
            mu_activation=get_activation(mu_activation), 
            device=device,
            use_graphnet_tokenizer=use_graphnet_tokenizer,
            graphnet_tokenizer_hidden_dim=graphnet_tokenizer_hidden_dim,
            graphnet_tokenizer_nlayers=graphnet_tokenizer_nlayers,
            graphnet_tokenizer_activation=graphnet_tokenizer_activation
        )


        critic_env_name = env_name + "_critic"
        if critic_type == 'mlp':
            critic_net = MLP(embedding_dim*nbodies, hidden_sizes=(dim_feedforward,dim_feedforward))
        elif critic_type == 'transformer':
            critic_net = Transformer(embedding_dim, dim_feedforward=dim_feedforward, nhead=nheads, nlayers=nlayers)
        elif critic_type == "body_transformer":
            critic_net = BodyTransformer(critic_env_name, embedding_dim, dim_feedforward=dim_feedforward, nhead=nheads, num_layers=nlayers, is_mixed=is_mixed, first_hard_layer=0)
        elif critic_type == "graphnet":
            if shared_graphnet is not None:
                critic_net = shared_graphnet  # Use shared feature extractor
            else:
                critic_net = GraphNet(critic_env_name, embedding_dim, hidden_dim=dim_feedforward, nlayers=nlayers, activation=get_activation(activation), perm_invariant=True)
        else:
            print("invalid critic type")
            return

        self.critic = BodyCritic(
            critic_env_name, 
            critic_net, 
            embedding_dim=embedding_dim, 
            stack_time=False, 
            global_input=critic_type=='mlp', 
            device=device,
            use_graphnet_tokenizer=use_graphnet_tokenizer,
            graphnet_tokenizer_hidden_dim=graphnet_tokenizer_hidden_dim,
            graphnet_tokenizer_nlayers=graphnet_tokenizer_nlayers,
            graphnet_tokenizer_activation=graphnet_tokenizer_activation
        )

        print(f"Actor MLP: {self.actor}")
        print(f"Critic MLP: {self.critic}")
def get_activation(act_name):
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.ReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None