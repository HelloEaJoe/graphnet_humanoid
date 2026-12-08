import torch

import torch.nn as nn

from positional_encodings.torch_encodings import PositionalEncoding1D

from .transformer_utils import MixedTransformerEncoder

from whole_body_tracking.utils.mappings import Mapping
import math

class ObsTokenizer(torch.nn.Module):
    def __init__(self, name, output_dim, stack_time=True, device='cuda', use_graphnet=False, graphnet_hidden_dim=256, graphnet_nlayers=2, graphnet_activation=None):
        super(ObsTokenizer, self).__init__()

        self.mapping = Mapping(name)
        self.map = self.mapping.get_map()

        self.output_dim = output_dim
        self.use_graphnet = use_graphnet
        self.stack_time = stack_time
        self.device = device
        print("self.device",self.device)

        self.zero_token = torch.nn.Parameter(torch.zeros(1, output_dim), requires_grad=False)

        if use_graphnet:
            # Use GraphNet for tokenization: projects each body part to unified dim, then applies GNN
            # First, project each body part's features to a unified dimension
            self.input_projections = torch.nn.ModuleDict()
            max_input_dim = max([len(self.map[k][0]) for k in self.map.keys() if len(self.map[k][0]) > 0], default=1)
            self.unified_input_dim = max_input_dim  # Use max dimension or could use a fixed value
            
            for k in self.map.keys():
                input_dim = len(self.map[k][0])
                if input_dim > 0:
                    self.input_projections[k] = torch.nn.Linear(input_dim, self.unified_input_dim)
                else:
                    self.input_projections[k] = None
            
            # GraphNet processes the graph of body parts
            self.graphnet = GraphNet(
                name=name,
                input_dim=self.unified_input_dim,
                hidden_dim=graphnet_hidden_dim,
                nlayers=graphnet_nlayers,
                activation=graphnet_activation or nn.ReLU(),
                perm_invariant=False  # Keep per-node features for tokenization
            )
            # Final projection to output_dim
            self.output_projection = torch.nn.Linear(self.unified_input_dim, output_dim)
        else:
            # Original MLP-based tokenization
            base = lambda input_dim : torch.nn.Sequential(torch.nn.Linear(input_dim, output_dim))
            self.tokenizers = torch.nn.ModuleDict()
            for k in self.map.keys():
                self.tokenizers[k] = base(len(self.map[k][0])) 
        
        self.to(device)
            
    def forward(self, x):
        x = self.mapping.create_observation(x, stack_time=self.stack_time)
        
        if self.use_graphnet:
            # Prepare graph input: (B, N, D) where N is number of body parts
            batch_size = next(iter(x.values())).shape[0] if x else 1
            nbodies = len(self.map.keys())
            unified_input_dim = self.graphnet.output_dim  # Get unified dimension from GraphNet
            
            # Project each body part to unified dimension and stack
            body_features = []
            body_keys = list(self.map.keys())
            for key in body_keys:
                inputs = x[key].to(self.device)
                if inputs.shape[-1] == 0 or self.input_projections[key] is None:
                    # Zero-dimensional input: use zero token
                    proj_input = torch.zeros(batch_size, unified_input_dim, device=self.device)
                else:
                    proj_input = self.input_projections[key](inputs)
                body_features.append(proj_input.unsqueeze(1))  # (B, 1, unified_dim)
            
            # Stack to form graph: (B, N, unified_dim)
            graph_input = torch.cat(body_features, dim=1)
            
            # Apply GraphNet
            graph_output = self.graphnet(graph_input)  # (B, N, unified_dim)
            
            # Project to output_dim
            tokens = self.output_projection(graph_output)  # (B, N, output_dim)
            
            return tokens
        else:
            # Original MLP-based tokenization
            outputs = []
            for key in x.keys():
                inputs = x[key].to(self.device)
                if inputs.shape[-1] == 0:
                    outputs.append(self.zero_token.expand(*inputs.shape[:-1], -1).unsqueeze(1))
                else:
                    outputs.append(self.tokenizers[key](inputs).unsqueeze(1))
            return torch.cat(outputs, dim=1)
    
class ActionTokenizer(torch.nn.Module):
    def __init__(self, name, output_dim, action_dim, device='cuda', use_graphnet=False, graphnet_hidden_dim=256, graphnet_nlayers=2, graphnet_activation=None):
        super(ActionTokenizer, self).__init__()

        self.mapping = Mapping(name)
        self.map = self.mapping.get_map()

        self.output_dim = output_dim
        self.action_dim = action_dim
        self.use_graphnet = use_graphnet
        self.device = device

        self.zero_token = torch.nn.Parameter(torch.zeros(1, output_dim), requires_grad=False)

        if use_graphnet:
            # Use GraphNet for tokenization: projects each body part to unified dim, then applies GNN
            # First, project each body part's actions to a unified dimension
            self.input_projections = torch.nn.ModuleDict()
            max_input_dim = max([len(self.map[k][1]) for k in self.map.keys() if len(self.map[k][1]) > 0], default=1)
            self.unified_input_dim = max_input_dim  # Use max dimension or could use a fixed value
            
            for k in self.map.keys():
                input_dim = len(self.map[k][1])
                if input_dim > 0:
                    self.input_projections[k] = torch.nn.Linear(input_dim, self.unified_input_dim)
                else:
                    self.input_projections[k] = None
            
            # GraphNet processes the graph of body parts
            self.graphnet = GraphNet(
                name=name,
                input_dim=self.unified_input_dim,
                hidden_dim=graphnet_hidden_dim,
                nlayers=graphnet_nlayers,
                activation=graphnet_activation or nn.ReLU(),
                perm_invariant=False  # Keep per-node features for tokenization
            )
            # Final projection to output_dim
            self.output_projection = torch.nn.Linear(self.unified_input_dim, output_dim)
        else:
            # Original MLP-based tokenization
            base = lambda input_dim : torch.nn.Sequential(torch.nn.Linear(input_dim, output_dim))
            self.tokenizers = torch.nn.ModuleDict()
            for k in self.map.keys():
                self.tokenizers[k] = base(len(self.map[k][1]))
        
        self.to(device)

    def forward(self, x):
        x = self.mapping.create_action(x)
        
        if self.use_graphnet:
            # Prepare graph input: (B, N, D) where N is number of body parts
            batch_size = next(iter(x.values())).shape[0] if x else 1
            nbodies = len(self.map.keys())
            unified_input_dim = self.graphnet.output_dim  # Get unified dimension from GraphNet
            
            # Project each body part to unified dimension and stack
            body_features = []
            body_keys = list(self.map.keys())
            for key in body_keys:
                inputs = x[key].to(self.device)
                if inputs.shape[-1] == 0 or self.input_projections[key] is None:
                    # Zero-dimensional input: use zero token
                    proj_input = torch.zeros(batch_size, unified_input_dim, device=self.device)
                else:
                    proj_input = self.input_projections[key](inputs)
                body_features.append(proj_input.unsqueeze(1))  # (B, 1, unified_dim)
            
            # Stack to form graph: (B, N, unified_dim)
            graph_input = torch.cat(body_features, dim=1)
            
            # Apply GraphNet
            graph_output = self.graphnet(graph_input)  # (B, N, unified_dim)
            
            # Project to output_dim
            tokens = self.output_projection(graph_output)  # (B, N, output_dim)
            
            return tokens
        else:
            # Original MLP-based tokenization
            outputs = []
            for key in x.keys():
                inputs = x[key].to(self.device)
                if inputs.shape[-1] == 0:
                    outputs.append(self.zero_token.expand(*inputs.shape[:-1], -1).unsqueeze(1))
                else:
                    outputs.append(self.tokenizers[key](inputs).unsqueeze(1))
            return torch.cat(outputs, dim=1)
    
class ActionDetokenizer(torch.nn.Module):
    def __init__(self, name, embedding_dim, action_dim, global_input=False, device='cuda'):
        super(ActionDetokenizer, self).__init__()

        self.mapping = Mapping(name)
        self.map = self.mapping.get_map()

        self.nbodies = len(self.map.keys())

        self.embedding_dim = embedding_dim
        self.action_dim = action_dim

        self.device = device

        base = lambda output_dim : torch.nn.Linear(embedding_dim, output_dim)
        self.detokenizers = torch.nn.ModuleDict()
        if global_input:
            self.detokenizers['global'] = base(action_dim)
        else:
            for k in self.map.keys():
                self.detokenizers[k] = base(len(self.map[k][1])) 

    def forward(self, x):

        if 'global' in self.detokenizers:
            return self.detokenizers['global'](x.to(self.device))
        
        action = torch.zeros(x.shape[0], self.action_dim).to(self.device)
        for i, k in enumerate(self.map.keys()):
            curr_action = self.detokenizers[k](x[:,i,:])
            action[:, self.map[k][1]] = curr_action.float()
        return action
    
class ValueDetokenizer(torch.nn.Module):
    def __init__(self, name, embedding_dim, global_input=False, device='cuda'):
        super(ValueDetokenizer, self).__init__()

        self.mapping = Mapping(name)
        self.map = self.mapping.get_map()

        self.nbodies = len(self.map.keys())

        self.embedding_dim = embedding_dim

        self.device = device

        base = lambda output_dim : torch.nn.Linear(embedding_dim, output_dim)
        self.detokenizers = torch.nn.ModuleDict()
        if global_input:
            self.detokenizers['global'] = base(1)
        else:
            for k in self.map.keys():
                self.detokenizers[k] = base(1) 

    def forward(self, x):

        if 'global' in self.detokenizers:
            return self.detokenizers['global'](x.to(self.device))
        
        values = torch.zeros(x.shape[0], x.shape[1]).to(self.device)
        for i, k in enumerate(self.map.keys()):
            values[:,i] = self.detokenizers[k](x[:,i,:]).squeeze(-1)
        return torch.mean(values, dim=1, keepdim=True)

class BodyActor(nn.Module):
    def __init__(self, name, net, embedding_dim, action_dim, stack_time=True, global_input=False, mu_activation=None, device='cuda', 
                 use_graphnet_tokenizer=False, graphnet_tokenizer_hidden_dim=256, graphnet_tokenizer_nlayers=2, graphnet_tokenizer_activation=None):
        super(BodyActor, self).__init__()

        self.tokenizer = ObsTokenizer(name, embedding_dim, stack_time, device, 
                                     use_graphnet=use_graphnet_tokenizer,
                                     graphnet_hidden_dim=graphnet_tokenizer_hidden_dim,
                                     graphnet_nlayers=graphnet_tokenizer_nlayers,
                                     graphnet_activation=graphnet_tokenizer_activation)
        self.net = net
        self.detokenizer = ActionDetokenizer(name, net.output_dim, action_dim, global_input, device=device)

        self.tokenizer.to(device)
        self.net.to(device)
        self.detokenizer.to(device)

        self.mu_activation = mu_activation

    def forward(self, x):
        x = self.tokenizer(x) # (B, nbodies, lookback_steps, embedding_dim)
        
        x = self.net(x)

        x = self.detokenizer(x)

        if self.mu_activation is not None:
            x = self.mu_activation(x)
        
        return x

    def mode(self, x):
        return self.forward(x)

class BodyCritic(nn.Module):
    def __init__(self, mapping, net, embedding_dim, stack_time=True, global_input=False, device='cuda',
                 use_graphnet_tokenizer=False, graphnet_tokenizer_hidden_dim=256, graphnet_tokenizer_nlayers=2, graphnet_tokenizer_activation=None):
        super(BodyCritic, self).__init__()

        self.tokenizer = ObsTokenizer(mapping, embedding_dim, stack_time, device,
                                     use_graphnet=use_graphnet_tokenizer,
                                     graphnet_hidden_dim=graphnet_tokenizer_hidden_dim,
                                     graphnet_nlayers=graphnet_tokenizer_nlayers,
                                     graphnet_activation=graphnet_tokenizer_activation)
        self.net = net
        self.detokenizer = ValueDetokenizer(mapping, net.output_dim, global_input, device=device)

        self.tokenizer.to(device)
        self.net.to(device)
        self.detokenizer.to(device)

    def forward(self, x):

        x = self.tokenizer(x) # (B, nbodies, lookback_steps, embedding_dim)
        x = self.net(x)
        
        x = self.detokenizer(x)
        
        return x

    def mode(self, x):
        return self.forward(x)
    
class MLP(torch.nn.Module):
    def __init__(self, input_dim, hidden_sizes=(1024, 1024), activation=torch.nn.ReLU()):
        super(MLP, self).__init__()
        self.input_dim = input_dim
        self.hidden_sizes = hidden_sizes
        self.activation = activation

        self.layers = []
        in_size = input_dim
        for next_size in hidden_sizes:
            self.layers.append(torch.nn.Linear(in_size, next_size))
            self.layers.append(self.activation)
            in_size = next_size
        self.layers.append(torch.nn.Linear(in_size, input_dim))
        
        self.model = torch.nn.Sequential(*self.layers)

        self.output_dim = input_dim
        self.init_weights()

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        return self.model(x)
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def init_weights(self):
        self.apply(self._init_weights)

class Transformer(torch.nn.Module):
    def __init__(self, input_dim, dim_feedforward=256, nhead=6, nlayers=3):
        super(Transformer, self).__init__()
        encoder_layer =  torch.nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True, dropout=0.)
        self.encoder = torch.nn.TransformerEncoder(encoder_layer,num_layers=nlayers)

        max_nbodies = 13  # TODO: not hard-coded
        self.embed_absolute_position = nn.Embedding(max_nbodies, embedding_dim=input_dim)  # max_num_limbs

        self.output_dim = input_dim
        self.init_weights()

    def forward(self, x):
        batch_size, nbodies, embedding_dim = x.shape
        limb_indices = torch.arange(0, nbodies, device=x.device)
        limb_idx_embedding = self.embed_absolute_position(limb_indices)
        x = x + limb_idx_embedding
        x = self.encoder(x)
        return x
    
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def init_weights(self):
        self.apply(self._init_weights)
    
class SoftBiasTransformer(Transformer):
    def __init__(self, name, input_dim, dim_feedforward=256, nhead=6, nlayers=3):
        super(SoftBiasTransformer, self).__init__(input_dim, dim_feedforward, nhead, nlayers)
        shortest_path_matrix = Mapping(name).shortest_path_matrix
        self.sp_embeddings = torch.nn.Embedding(int(shortest_path_matrix.max())+1, 1, dtype=torch.float)

        self.register_buffer('shortest_path_matrix', shortest_path_matrix.long())

    def forward(self, x):
        sp_embeddings = self.sp_embeddings(self.shortest_path_matrix) # (nbodies x nbodies) -> (nbodies x nbodies x 1)
        sp_embeddings = sp_embeddings.squeeze(-1) # (nbodies x nbodies x 1) -> (nbodies x nbodies)

        x = self.encoder(x, mask=sp_embeddings)

        return x
    
class BodyTransformer(Transformer):
    def __init__(self, name, input_dim, dim_feedforward=256, nhead=6, num_layers=3, is_mixed=True, first_hard_layer=0):
        super(BodyTransformer, self).__init__(input_dim, dim_feedforward, nhead)
        shortest_path_matrix = Mapping(name).shortest_path_matrix
        adjacency_matrix = shortest_path_matrix < 2

        self.nbodies = adjacency_matrix.shape[0]

        # We assume (B x nbodies x input_dim) batches
        encoder_layer = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=dim_feedforward, batch_first=True, dropout=0.)

        self.encoder = MixedTransformerEncoder(encoder_layer, num_layers=num_layers)

        self.embed_absolute_position = nn.Embedding(self.nbodies, embedding_dim=input_dim)

        self.is_mixed = is_mixed

        self.first_hard_layer = first_hard_layer

        self.register_buffer('adjacency_matrix', adjacency_matrix)

        self.init_weights()

    def forward(self, x):
        limb_indices = torch.arange(0, self.nbodies, device=x.device)
        limb_idx_embedding = self.embed_absolute_position(limb_indices)
        x = x + limb_idx_embedding
        x = self.encoder(x, mask=~self.adjacency_matrix, is_mixed=self.is_mixed, return_intermediate=False, first_hard_layer=self.first_hard_layer)

        return x


class GraphConv(nn.Module):
    """Simple graph convolution layer using mean aggregation."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, N, D), adj: (N, N)
        batch_size, num_nodes, _ = x.shape
        device = x.device

        # ensure self-connections
        adj_with_self = adj + torch.eye(num_nodes, device=device, dtype=adj.dtype)
        deg = adj_with_self.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        norm_adj = adj_with_self / deg

        agg = torch.bmm(norm_adj.unsqueeze(0).expand(batch_size, -1, -1), x)
        return self.linear(agg)


class GraphNet(nn.Module):
    """GCN-style encoder inspired by PIC with optional permutation-invariant readout.
    
    Key features matching PIC:
    1. Graph convolution layers with mean aggregation
    2. Residual connections (nn_gc layers) for skip connections
    3. Normalization by number of nodes
    4. Global pooling (mean/max) for permutation invariance when enabled
    """
    def __init__(
        self,
        name: str,
        input_dim: int,
        hidden_dim: int = 256,
        nlayers: int = 2,
        activation: nn.Module | None = None,
        perm_invariant: bool = False,
    ):
        super().__init__()
        self.activation = activation or nn.ReLU()
        self.perm_invariant = perm_invariant

        shortest_path_matrix = Mapping(name).shortest_path_matrix
        adjacency_matrix = (shortest_path_matrix < math.inf).float()  # allow all reachable nodes
        self.register_buffer('adjacency_matrix', adjacency_matrix)
        self.nbodies = adjacency_matrix.shape[0]

        # Graph convolution layers (like gc1, gc2 in PIC)
        layers = []
        # Residual MLP layers (like nn_gc1, nn_gc2 in PIC)
        residual_layers = []
        
        in_dim = input_dim
        for i in range(max(1, nlayers - 1)):
            layers.append(GraphConv(in_dim, hidden_dim))
            residual_layers.append(nn.Linear(in_dim, hidden_dim))
            in_dim = hidden_dim
        
        # Final layer
        layers.append(GraphConv(in_dim, input_dim))
        residual_layers.append(nn.Linear(in_dim, input_dim))
        
        self.layers = nn.ModuleList(layers)
        self.residual_layers = nn.ModuleList(residual_layers)

        self.output_dim = input_dim
        self.init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for i, (layer, res_layer) in enumerate(zip(self.layers, self.residual_layers)):
            # Graph convolution (like gc1/gc2 in PIC)
            feat = layer(h, self.adjacency_matrix)
            feat = self.activation(feat)
            
            # Residual connection (like nn_gc1/nn_gc2 in PIC)
            feat_res = self.activation(res_layer(h))
            
            # Combine and normalize (matching PIC: feat += nn_gc, feat /= n_agents)
            h = feat + feat_res
            h = h / self.nbodies
            
            # Apply activation except for last layer
            if i < len(self.layers) - 1:
                h = self.activation(h)

        if self.perm_invariant:
            # Global mean pooling for permutation invariance (like PIC's out.mean(1))
            # This eliminates node order information, making output permutation-invariant
            pooled = h.mean(dim=1, keepdim=True)  # (B,1,D)
            h = pooled.expand(-1, self.nbodies, -1)
        return h

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def init_weights(self):
        self.apply(self._init_weights)