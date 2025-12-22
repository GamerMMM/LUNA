"""
Graph Construction Strategies for Spatial Transcriptomics

Provides multiple methods to build graphs from spatial coordinates:
- K-Nearest Neighbors (KNN)
- Radius-based connectivity
- Delaunay triangulation
- Hybrid approaches
"""

import torch
import numpy as np
from scipy.spatial import Delaunay
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph


class GraphBuilder:
    """
    Flexible graph construction for spatial data
    
    Args:
        method (str): Graph construction method
            - 'knn': K-nearest neighbors
            - 'radius': Fixed radius connectivity
            - 'delaunay': Delaunay triangulation
            - 'hybrid': Delaunay + KNN
        k (int): Number of neighbors for KNN (default: 10)
        radius (float): Radius for radius graph (default: None)
        self_loops (bool): Add self-loops (default: False)
    """
    
    def __init__(self, method='knn', k=10, radius=None, self_loops=False):
        self.method = method
        self.k = k
        self. radius = radius
        self.self_loops = self_loops
        
        # Validate parameters
        if method == 'knn' and k is None:
            raise ValueError("k must be specified for KNN method")
        if method == 'radius' and radius is None: 
            raise ValueError("radius must be specified for radius method")
    
    def build_graph(self, coords, features=None, return_edge_attr=False):
        """
        Build graph from coordinates
        
        Args:
            coords (Tensor or ndarray): Spatial coordinates [N, 2]
            features (Tensor or ndarray, optional): Node features [N, D]
            return_edge_attr (bool): Return edge attributes (distances)
        
        Returns:
            edge_index (Tensor): Graph connectivity [2, E]
            edge_attr (Tensor, optional): Edge features (distances) [E, 1]
        """
        # Convert to numpy if needed
        if isinstance(coords, torch.Tensor):
            coords_np = coords.cpu().numpy()
            is_torch = True
        else:
            coords_np = coords
            is_torch = False
        
        # Build graph based on method
        if self.method == 'knn':
            edge_index = self._knn_graph(coords_np)
        elif self.method == 'radius':
            edge_index = self._radius_graph(coords_np)
        elif self.method == 'delaunay':
            edge_index = self._delaunay_graph(coords_np)
        elif self.method == 'hybrid':
            edge_index = self._hybrid_graph(coords_np)
        else:
            raise ValueError(f"Unknown method:  {self.method}")
        
        # Convert to torch
        if is_torch or isinstance(features, torch.Tensor):
            edge_index = torch.tensor(edge_index, dtype=torch.long)
            if coords.device. type == 'cuda':
                edge_index = edge_index.to(coords.device)
        
        # Compute edge attributes if requested
        if return_edge_attr:
            edge_attr = self._compute_edge_features(coords, edge_index)
            return edge_index, edge_attr
        
        return edge_index
    
    def _knn_graph(self, coords):
        """Build K-nearest neighbors graph"""
        n = coords.shape[0]
        
        # Fit KNN
        nbrs = NearestNeighbors(
            n_neighbors=min(self.k + 1, n),  # +1 for self
            algorithm='auto'
        ).fit(coords)
        
        distances, indices = nbrs.kneighbors(coords)
        
        # Remove self-loops (first neighbor is self)
        indices = indices[:, 1:]
        
        # Build edge list
        src = np.repeat(np.arange(n), min(self.k, n - 1))
        dst = indices. flatten()
        
        edge_index = np.stack([src, dst], axis=0)
        
        # Make undirected
        edge_index = self._to_undirected(edge_index)
        
        return edge_index
    
    def _radius_graph(self, coords):
        """Build radius graph"""
        # Compute adjacency matrix
        adj = radius_neighbors_graph(
            coords, 
            radius=self. radius, 
            mode='connectivity',
            include_self=False
        )
        
        # Convert to edge list
        edge_index = np.array(adj.nonzero())
        
        return edge_index
    
    def _delaunay_graph(self, coords):
        """Build Delaunay triangulation graph"""
        try:
            tri = Delaunay(coords)
        except Exception as e:
            print(f"Warning: Delaunay triangulation failed: {e}")
            print("Falling back to KNN graph")
            return self._knn_graph(coords)
        
        # Extract edges from simplices
        edges = set()
        for simplex in tri.simplices:
            # Each simplex is a triangle (3 vertices)
            for i in range(3):
                for j in range(i + 1, 3):
                    edge = tuple(sorted([simplex[i], simplex[j]]))
                    edges.add(edge)
        
        # Convert to array
        edges = np.array(list(edges)).T
        
        # Make undirected (already sorted, so just add reverse)
        edge_index = np.concatenate([edges, edges[[1, 0]]], axis=1)
        
        return edge_index
    
    def _hybrid_graph(self, coords):
        """Hybrid:  Delaunay + KNN"""
        # Get Delaunay edges
        edge_delaunay = self._delaunay_graph(coords)
        
        # Get KNN edges
        edge_knn = self._knn_graph(coords)
        
        # Merge and remove duplicates
        edge_index = np.concatenate([edge_delaunay, edge_knn], axis=1)
        edge_index = np.unique(edge_index, axis=1)
        
        return edge_index
    
    def _to_undirected(self, edge_index):
        """Convert directed edges to undirected"""
        edge_index_T = edge_index[[1, 0], :]
        edge_index = np.concatenate([edge_index, edge_index_T], axis=1)
        edge_index = np.unique(edge_index, axis=1)
        return edge_index
    
    def _compute_edge_features(self, coords, edge_index):
        """Compute edge features (distances)"""
        if isinstance(coords, np.ndarray):
            coords = torch.from_numpy(coords).float()
        if isinstance(edge_index, np.ndarray):
            edge_index = torch. from_numpy(edge_index).long()
        
        # Get source and target coordinates
        src, dst = edge_index
        coords_src = coords[src]
        coords_dst = coords[dst]
        
        # Compute distances
        distances = torch.norm(coords_src - coords_dst, dim=-1, keepdim=True)
        
        return distances


class CachedGraphBuilder(GraphBuilder):
    """
    Graph builder with caching for efficiency
    
    Useful when graph structure doesn't change between forward passes
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache = {}
    
    def build_graph(self, coords, features=None, return_edge_attr=False, cache_key=None):
        """
        Build graph with caching
        
        Args: 
            cache_key:  Unique identifier for caching (e.g., batch index)
        """
        if cache_key is not None and cache_key in self.cache:
            return self.cache[cache_key]
        
        result = super().build_graph(coords, features, return_edge_attr)
        
        if cache_key is not None: 
            self.cache[cache_key] = result
        
        return result
    
    def clear_cache(self):
        """Clear the cache"""
        self.cache = {}


def build_batch_graphs(coords_list, method='knn', k=10, **kwargs):
    """
    Build graphs for a batch of coordinate sets
    
    Args:
        coords_list (list of Tensors): List of coordinate tensors
        method (str): Graph construction method
        k (int): Number of neighbors
        **kwargs: Additional arguments for GraphBuilder
    
    Returns:
        edge_index (Tensor): Batched edge indices [2, E_total]
        batch (Tensor): Batch assignment for each node [N_total]
    """
    builder = GraphBuilder(method=method, k=k, **kwargs)
    
    all_edges = []
    all_batch = []
    offset = 0
    
    for batch_idx, coords in enumerate(coords_list):
        # Build graph
        edge_index = builder.build_graph(coords)
        
        # Adjust indices for batching
        edge_index_adjusted = edge_index + offset
        all_edges.append(edge_index_adjusted)
        
        # Track batch assignment
        batch = torch.full((coords.shape[0],), batch_idx, dtype=torch.long)
        all_batch.append(batch)
        
        offset += coords.shape[0]
    
    # Concatenate
    edge_index_batch = torch.cat(all_edges, dim=1)
    batch_tensor = torch.cat(all_batch, dim=0)
    
    return edge_index_batch, batch_tensor


if __name__ == "__main__": 
    # Test graph builder
    print("Testing GraphBuilder...")
    
    # Create dummy coordinates
    n_cells = 200
    coords = np.random.randn(n_cells, 2)
    
    # Test different methods
    methods = ['knn', 'delaunay', 'radius', 'hybrid']
    
    for method in methods:
        print(f"\n{method. upper()} Graph:")
        
        if method == 'radius':
            builder = GraphBuilder(method=method, radius=1.0)
        else:
            builder = GraphBuilder(method=method, k=10)
        
        edge_index = builder.build_graph(coords)
        print(f"  Nodes: {n_cells}")
        print(f"  Edges: {edge_index.shape[1]}")
        print(f"  Avg degree: {edge_index.shape[1] / n_cells:. 2f}")
    
    print("\n✓ GraphBuilder test passed!")