"""
EGNN Model Wrapper for LUNA

Integrates EGNN with LUNA's DataHolder format and diffusion framework
"""

import torch
import torch.nn as nn
from models.egnn import EGNN, EGNNWithTime
from models.graph_builder import GraphBuilder, CachedGraphBuilder
from utils.data. dataholder import DataHolder


class EGNNModel(nn.Module):
    """
    EGNN Model compatible with LUNA's training pipeline
    
    Wraps EGNN to work with DataHolder inputs and diffusion time conditioning
    
    Args:
        input_dims (dict): Input dimensions
            - node_features_dimensions: Number of genes
            - diffusion_time_dimensions:  Diffusion time embedding dim
        n_layers (int): Number of EGNN layers
        hidden_dim (int): Hidden dimension
        graph_config (dict): Graph construction configuration
            - method:  'knn', 'delaunay', 'radius', 'hybrid'
            - k_neighbors: Number of neighbors for KNN
            - radius:  Radius for radius graph
            - cache_graph: Whether to cache graph structure
        output_dims (dict): Output dimensions
        positionMLP_eps (float): Small epsilon for numerical stability
    """
    
    def __init__(
        self,
        input_dims,
        n_layers=6,
        hidden_dim=128,
        graph_config=None,
        output_dims=None,
        positionMLP_eps=1e-9,
        **kwargs
    ):
        super().__init__()
        
        self.n_layers = n_layers
        self. hidden_dim = hidden_dim
        self.input_dimensions_node_features = input_dims["node_features_dimensions"]
        self.positionMLP_eps = positionMLP_eps
        
        # Graph builder configuration
        if graph_config is None:
            graph_config = {
                'method': 'knn',
                'k_neighbors': 10,
                'cache_graph': False
            }
        
        self.graph_method = graph_config. get('method', 'knn')
        self.k_neighbors = graph_config.get('k_neighbors', 10)
        self.radius = graph_config.get('radius', None)
        self.cache_graph = graph_config.get('cache_graph', False)
        
        # Create graph builder
        if self.cache_graph:
            self.graph_builder = CachedGraphBuilder(
                method=self.graph_method,
                k=self.k_neighbors,
                radius=self.radius
            )
        else:
            self.graph_builder = GraphBuilder(
                method=self.graph_method,
                k=self.k_neighbors,
                radius=self. radius
            )
        
        # Diffusion time embedding
        if input_dims. get("diffusion_time_dimensions", 0) > 0:
            self.has_time = True
            self.time_mlp = nn.Sequential(
                nn.Linear(input_dims["diffusion_time_dimensions"], hidden_dim),
                nn.SiLU(),
                nn. Linear(hidden_dim, hidden_dim)
            )
        else:
            self.has_time = False
        
        # Input projection (gene expression -> hidden)
        self.node_embedding = nn.Sequential(
            nn. Linear(self.input_dimensions_node_features, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # Core EGNN
        self.egnn = EGNN(
            in_dim=hidden_dim,  # Already embedded
            hidden_dim=hidden_dim,
            out_dim=2,  # 2D coordinates
            n_layers=n_layers,
            residual=kwargs.get('residual', True),
            attention=kwargs.get('attention', False),
            normalize=kwargs.get('normalize_coords', True),
            tanh=kwargs.get('tanh', False)
        )
        
        # Output projection (optional refinement)
        self.coord_refine = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 2)
        )
    
    def forward(self, data:  DataHolder) -> DataHolder:
        """
        Forward pass
        
        Args:
            data (DataHolder): Input data containing: 
                - node_features: Gene expression [B, N, n_genes]
                - positions: Current coordinates [B, N, 2]
                - diffusion_time: Time embedding [B, N, time_dim]
                - node_mask: Valid node mask [B, N]
        
        Returns:
            DataHolder: Output with predicted positions
        """
        node_mask = data.node_mask  # [B, N]
        node_features = data.node_features  # [B, N, n_genes]
        diffusion_time = data.diffusion_time  # [B, N, time_dim]
        positions = data.positions  # [B, N, 2]
        
        batch_size, n_nodes, _ = node_features.shape
        device = node_features.device
        
        # Flatten batch dimension for graph processing
        node_features_flat = node_features.reshape(-1, node_features.shape[-1])  # [B*N, n_genes]
        positions_flat = positions.reshape(-1, 2)  # [B*N, 2]
        node_mask_flat = node_mask.reshape(-1)  # [B*N]
        
        # Embed node features
        h = self.node_embedding(node_features_flat)  # [B*N, hidden_dim]
        
        # Add time conditioning if available
        if self.has_time:
            diffusion_time_flat = diffusion_time.reshape(-1, diffusion_time. shape[-1])
            time_emb = self.time_mlp(diffusion_time_flat)  # [B*N, hidden_dim]
            h = h + time_emb
        
        # Build graph for each sample in batch
        all_edge_indices = []
        for b in range(batch_size):
            # Get coordinates for this batch sample
            start_idx = b * n_nodes
            end_idx = (b + 1) * n_nodes
            coords_b = positions_flat[start_idx:end_idx]
            mask_b = node_mask_flat[start_idx:end_idx]
            
            # Only use valid nodes for graph construction
            valid_indices = torch.where(mask_b)[0]
            coords_valid = coords_b[valid_indices]
            
            if len(valid_indices) > 1:
                # Build graph
                edge_index = self.graph_builder.build_graph(coords_valid)
                
                # Map back to full indices
                edge_index_mapped = valid_indices[edge_index]
                
                # Adjust for batch offset
                edge_index_adjusted = edge_index_mapped + start_idx
                
                all_edge_indices.append(edge_index_adjusted)
        
        # Concatenate all edge indices
        if len(all_edge_indices) > 0:
            edge_index_batch = torch.cat(all_edge_indices, dim=1)
        else:
            # Fallback:  create empty edge index
            edge_index_batch = torch.empty((2, 0), dtype=torch.long, device=device)
        
        # Run EGNN
        coords_pred_flat = self.egnn(
            gene_expr=h,
            coords_init=positions_flat,
            edge_index=edge_index_batch
        )  # [B*N, 2]
        
        # Optional refinement
        coords_pred_flat = coords_pred_flat + self.coord_refine(coords_pred_flat)
        
        # Reshape back to batch
        coords_pred = coords_pred_flat.reshape(batch_size, n_nodes, 2)
        
        # Apply mask and center
        coords_pred = coords_pred * node_mask. unsqueeze(-1)
        
        # Center coordinates (per batch sample)
        coords_mean = coords_pred.sum(dim=1, keepdim=True) / (node_mask.sum(dim=1, keepdim=True).unsqueeze(-1) + self.positionMLP_eps)
        coords_pred = coords_pred - coords_mean
        
        # Create output DataHolder
        out = DataHolder(
            node_features=node_features,  # Pass through
            diffusion_time=diffusion_time,  # Pass through
            positions=coords_pred,
            node_mask=node_mask
        ).mask()
        
        return out
    
    def clear_graph_cache(self):
        """Clear cached graphs"""
        if self.cache_graph:
            self.graph_builder.clear_cache()


if __name__ == "__main__": 
    # Test EGNN model
    print("Testing EGNNModel...")
    
    # Create dummy data
    batch_size = 4
    n_nodes = 50
    n_genes = 2000
    
    node_features = torch.randn(batch_size, n_nodes, n_genes)
    positions = torch.randn(batch_size, n_nodes, 2)
    diffusion_time = torch.randn(batch_size, n_nodes, 64)
    node_mask = torch.ones(batch_size, n_nodes)
    
    data = DataHolder(
        node_features=node_features,
        positions=positions,
        diffusion_time=diffusion_time,
        node_mask=node_mask
    )
    
    # Create model
    input_dims = {
        "node_features_dimensions": n_genes,
        "diffusion_time_dimensions": 64
    }
    
    graph_config = {
        "method": "knn",
        "k_neighbors": 10
    }
    
    model = EGNNModel(
        input_dims=input_dims,
        n_layers=3,
        hidden_dim=128,
        graph_config=graph_config
    )
    
    # Forward pass
    output = model(data)
    
    print(f"Input shape: {node_features.shape}")
    print(f"Output shape: {output.positions.shape}")
    print(f"Output centered: {output.positions.mean(dim=1).abs().max().item():.6f}")
    
    print("✓ EGNNModel test passed!")