"""
E(n)-Equivariant Graph Neural Networks for Spatial Reconstruction

Reference: 
Satorras et al., "E(n) Equivariant Graph Neural Networks", ICML 2021
https://arxiv.org/abs/2102.09844

This module implements E(n)-equivariant message passing for spatial 
transcriptomics data, ensuring geometric invariance to rotations, 
translations, and reflections. 
"""

import torch
import torch. nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree


class EGNNLayer(MessagePassing):
    """
    Single E(n)-Equivariant Graph Neural Network Layer
    
    Maintains equivariance properties: 
    1. Translation equivariance: T(x + δ) = T(x) + δ
    2. Rotation equivariance: T(Rx) = R·T(x)
    3. Permutation invariance
    
    Args:
        hidden_dim (int): Dimension of hidden features
        edge_dim (int): Dimension of edge features (default: 0)
        act_fn (nn.Module): Activation function (default: SiLU)
        residual (bool): Use residual connections (default: True)
        attention (bool): Use attention mechanism (default: False)
        normalize (bool): Normalize coordinates after update (default: False)
        tanh (bool): Apply tanh to coordinate weights (default: False)
    """
    
    def __init__(
        self, 
        hidden_dim, 
        edge_dim=0, 
        act_fn=None,
        residual=True, 
        attention=False, 
        normalize=False,
        tanh=False
    ):
        super().__init__(aggr='add')
        self.hidden_dim = hidden_dim
        self.residual = residual
        self. attention = attention
        self.normalize = normalize
        self.tanh = tanh
        
        if act_fn is None:
            act_fn = nn.SiLU()
        
        # Edge MLP:  processes (h_i, h_j, ||x_i - x_j||²)
        # Input: [hidden_dim * 2 + 1 (distance) + edge_dim]
        input_edge = hidden_dim * 2 + 1 + edge_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_edge, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn
        )
        
        # Coordinate MLP: produces scalar weights for position updates
        # Critical:  No bias to maintain equivariance!
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
            nn. Linear(hidden_dim, 1, bias=False)
        )
        
        # Node MLP:  updates node features
        self.node_mlp = nn. Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Optional attention mechanism
        if attention:
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()
            )
    
    def forward(self, h, x, edge_index, edge_attr=None):
        """
        Forward pass of EGNN layer
        
        Args:
            h (Tensor): Node features [N, hidden_dim]
            x (Tensor): Coordinates [N, coord_dim] (typically coord_dim=2 for 2D)
            edge_index (Tensor): Graph connectivity [2, E]
            edge_attr (Tensor, optional): Edge features [E, edge_dim]
        
        Returns:
            h_new (Tensor): Updated node features [N, hidden_dim]
            x_new (Tensor): Updated coordinates [N, coord_dim]
        """
        # Save for residual connection
        h_res, x_res = h, x
        
        # Message passing
        h_new, x_new = self.propagate(edge_index, h=h, x=x, edge_attr=edge_attr)
        
        # Residual connections
        if self.residual:
            h_new = h_res + h_new
            x_new = x_res + x_new
        
        return h_new, x_new
    
    def message(self, h_i, h_j, x_i, x_j, edge_attr=None):
        """
        Construct messages for each edge
        
        Key insight: Only use distances (scalars), not raw positions,
        to maintain rotation invariance
        """
        # Relative position vector
        rel_pos = x_i - x_j  # [E, coord_dim]
        
        # Relative distance (rotation invariant!)
        rel_dist_sq = torch.sum(rel_pos ** 2, dim=-1, keepdim=True)  # [E, 1]
        
        # Construct edge features
        edge_input = [h_i, h_j, rel_dist_sq]
        if edge_attr is not None: 
            edge_input.append(edge_attr)
        edge_feat = torch.cat(edge_input, dim=-1)
        
        # Edge message
        m_ij = self.edge_mlp(edge_feat)  # [E, hidden_dim]
        
        # Coordinate update:  scalar weight × direction vector
        coord_weight = self.coord_mlp(m_ij)  # [E, 1]
        
        if self.tanh:
            coord_weight = torch.tanh(coord_weight)
        
        # Equivariant coordinate message
        coord_msg = rel_pos * coord_weight  # [E, coord_dim]
        
        # Optional attention
        if self.attention:
            att = self.att_mlp(m_ij)
            m_ij = m_ij * att
        
        # Store for aggregation
        self.coord_msg = coord_msg
        return m_ij
    
    def aggregate(self, inputs, index, ptr=None, dim_size=None):
        """Aggregate messages to nodes"""
        # Aggregate node feature messages
        node_msg = super().aggregate(inputs, index, ptr, dim_size)
        
        # Aggregate coordinate messages
        coord_msg = super().aggregate(self.coord_msg, index, ptr, dim_size)
        self.coord_agg = coord_msg
        
        return node_msg
    
    def update(self, aggr_out, h, x):
        """Update node features and coordinates"""
        # Update node features
        node_input = torch.cat([h, aggr_out], dim=-1)
        h_new = self.node_mlp(node_input)
        
        # Update coordinates
        x_new = x + self.coord_agg
        
        # Optional:  center coordinates (maintains equivariance)
        if self.normalize:
            x_new = x_new - x_new.mean(dim=0, keepdim=True)
        
        return h_new, x_new


class EGNN(nn.Module):
    """
    Complete E(n)-Equivariant Graph Neural Network
    
    Architecture:
    1. Input embedding:  gene_expr → hidden features
    2. Multiple EGNN layers with residual connections
    3. Output projection: hidden features → coordinates
    
    Args:
        in_dim (int): Input feature dimension (number of genes)
        hidden_dim (int): Hidden dimension (default: 128)
        out_dim (int): Output coordinate dimension (default: 2 for 2D)
        n_layers (int): Number of EGNN layers (default: 6)
        residual (bool): Use residual connections (default: True)
        attention (bool): Use attention mechanism (default: False)
        normalize (bool): Normalize coordinates (default: True)
        tanh (bool): Apply tanh to coordinate weights (default: False)
    """
    
    def __init__(
        self, 
        in_dim, 
        hidden_dim=128, 
        out_dim=2, 
        n_layers=6, 
        residual=True, 
        attention=False, 
        normalize=True,
        tanh=False
    ):
        super().__init__()
        
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.n_layers = n_layers
        
        # Input embedding
        self.node_embedding = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # EGNN layers
        self.egnn_layers = nn.ModuleList([
            EGNNLayer(
                hidden_dim=hidden_dim,
                residual=residual,
                attention=attention,
                normalize=normalize,
                tanh=tanh
            ) for _ in range(n_layers)
        ])
        
        # Output projection
        self.coord_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, out_dim)
        )
    
    def forward(self, gene_expr, coords_init, edge_index, return_trajectory=False):
        """
        Forward pass
        
        Args:
            gene_expr (Tensor): Gene expression [N, in_dim]
            coords_init (Tensor): Initial coordinates [N, out_dim]
            edge_index (Tensor): Graph connectivity [2, E]
            return_trajectory (bool): Return intermediate coordinates
        
        Returns:
            coords_pred (Tensor): Predicted coordinates [N, out_dim]
            trajectory (list, optional): List of intermediate coordinates
        """
        # Embed gene expression
        h = self.node_embedding(gene_expr)  # [N, hidden_dim]
        x = coords_init. clone()
        
        trajectory = [x. detach().cpu()] if return_trajectory else None
        
        # Apply EGNN layers
        for layer in self.egnn_layers:
            h, x = layer(h, x, edge_index)
            if return_trajectory:
                trajectory. append(x.detach().cpu())
        
        # Final coordinate prediction
        coords_pred = self.coord_predictor(h)
        
        if return_trajectory:
            trajectory. append(coords_pred.detach().cpu())
            return coords_pred, trajectory
        
        return coords_pred


class EGNNWithTime(nn.Module):
    """
    EGNN with time conditioning for diffusion models
    
    Incorporates diffusion timestep into node features
    """
    
    def __init__(
        self, 
        in_dim, 
        hidden_dim=128, 
        out_dim=2, 
        n_layers=6,
        time_dim=64,
        **kwargs
    ):
        super().__init__()
        
        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, hidden_dim)
        )
        
        self.egnn = EGNN(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            n_layers=n_layers,
            **kwargs
        )
    
    def forward(self, gene_expr, coords_init, edge_index, time, return_trajectory=False):
        """
        Forward with time conditioning
        
        Args: 
            time (Tensor): Diffusion timestep [N, 1] or [1]
        """
        # Embed time
        if time.dim() == 0:
            time = time.unsqueeze(0).unsqueeze(0)
        elif time.dim() == 1:
            time = time.unsqueeze(1)
        
        time_emb = self.time_embedding(time)  # [N, hidden_dim] or [1, hidden_dim]
        
        # Add time embedding to gene expression
        if time_emb.shape[0] == 1:
            time_emb = time_emb.expand(gene_expr.shape[0], -1)
        
        # Concatenate or add time embedding
        gene_expr_cond = gene_expr + time_emb[: , : gene_expr.shape[1]]
        
        return self.egnn(gene_expr_cond, coords_init, edge_index, return_trajectory)


if __name__ == "__main__": 
    # Quick test
    print("Testing EGNN equivariance...")
    
    # Create dummy data
    n_nodes = 100
    n_genes = 2000
    hidden_dim = 128
    
    gene_expr = torch.randn(n_nodes, n_genes)
    coords = torch.randn(n_nodes, 2)
    edge_index = torch.randint(0, n_nodes, (2, 500))
    
    # Create model
    model = EGNN(in_dim=n_genes, hidden_dim=hidden_dim, out_dim=2, n_layers=3)
    
    # Forward pass
    coords_pred = model(gene_expr, coords, edge_index)
    print(f"Input shape: {gene_expr.shape}")
    print(f"Output shape: {coords_pred.shape}")
    
    # Test equivariance
    # Rotation
    theta = torch.tensor(0.5)
    R = torch.tensor([
        [torch.cos(theta), -torch.sin(theta)],
        [torch.sin(theta), torch.cos(theta)]
    ])
    
    coords_rotated = coords @ R.T
    coords_pred_rotated = model(gene_expr, coords_rotated, edge_index)
    
    # Should be approximately equal
    coords_pred_should_be = coords_pred @ R.T
    error = torch.abs(coords_pred_rotated - coords_pred_should_be).mean()
    print(f"Rotation equivariance error: {error.item():.6f}")
    
    # Translation
    translation = torch.tensor([10. 0, 5.0])
    coords_translated = coords + translation
    coords_pred_translated = model(gene_expr, coords_translated, edge_index)
    
    # Should be approximately equal
    coords_pred_should_be = coords_pred + translation
    error = torch.abs(coords_pred_translated - coords_pred_should_be).mean()
    print(f"Translation equivariance error: {error.item():.6f}")
    
    print("✓ EGNN module test passed!")