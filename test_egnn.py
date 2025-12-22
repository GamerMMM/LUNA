"""
Training script for EGNN-based spatial reconstruction
"""

import torch
import torch. nn as nn
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
import wandb
from tqdm import tqdm

from models.egnn import EGNN
from models.graph_builder import GraphBuilder
# from data.dataset import SpatialDataset  # 假设你已有数据集类
from utils.diffusion_model.setup.setup import (
    setup_callbacks,
    setup_dataset
)

class EGNNTrainer:
    def __init__(self, model, optimizer, device, graph_builder, 
                 loss_fn='mse', lambda_reg=0.01):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.graph_builder = graph_builder
        self.lambda_reg = lambda_reg
        
        # Loss functions
        if loss_fn == 'mse':
            self.coord_loss = nn.MSELoss()
        elif loss_fn == 'huber':
            self.coord_loss = nn. HuberLoss()
        else:
            raise ValueError(f"Unknown loss:  {loss_fn}")
    
    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_loss = 0
        
        for batch_idx, data in enumerate(tqdm(dataloader, desc=f"Epoch {epoch}")):
            gene_expr = data['gene_expr'].to(self. device)
            coords_true = data['coords']. to(self.device)
            
            # Initialize coordinates (random or PCA)
            coords_init = self._initialize_coords(gene_expr)
            
            # Build graph
            edge_index, _ = self.graph_builder.build_graph(coords_init)
            edge_index = edge_index.to(self.device)
            
            # Forward pass
            coords_pred = self.model(gene_expr, coords_init, edge_index)
            
            # Align predictions to ground truth (Procrustes)
            coords_pred_aligned = self._procrustes_align(coords_pred, coords_true)
            
            # Compute loss
            loss_coord = self.coord_loss(coords_pred_aligned, coords_true)
            loss_reg = self._compute_regularization(coords_pred, edge_index)
            loss = loss_coord + self.lambda_reg * loss_reg
            
            # Backward pass
            self.optimizer. zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def _initialize_coords(self, gene_expr):
        """初始化坐标 (可以用PCA或随机)"""
        from sklearn.decomposition import PCA
        
        pca = PCA(n_components=2)
        coords_init = pca.fit_transform(gene_expr. cpu().numpy())
        return torch.tensor(coords_init, dtype=torch.float32, device=self.device)
    
    def _procrustes_align(self, coords_pred, coords_true):
        """Procrustes对齐（去除旋转/平移/缩放的影响）"""
        # Center
        pred_mean = coords_pred.mean(dim=0, keepdim=True)
        true_mean = coords_true. mean(dim=0, keepdim=True)
        
        pred_centered = coords_pred - pred_mean
        true_centered = coords_true - true_mean
        
        # Scale
        pred_scale = torch.norm(pred_centered, dim=-1).mean()
        true_scale = torch.norm(true_centered, dim=-1).mean()
        pred_normalized = pred_centered / (pred_scale + 1e-8)
        true_normalized = true_centered / (true_scale + 1e-8)
        
        # Rotation (SVD)
        H = pred_normalized.T @ true_normalized
        U, _, Vt = torch.svd(H)
        R = Vt.T @ U.T
        
        # Apply transformation
        coords_aligned = (pred_normalized @ R) * true_scale + true_mean
        
        return coords_aligned
    
    def _compute_regularization(self, coords, edge_index):
        """正则化：鼓励边长度的平滑性"""
        src, dst = edge_index
        edge_lengths = torch.norm(coords[src] - coords[dst], dim=-1)
        return edge_lengths.var()


def main():
    # Hyperparameters
    config = {
        'hidden_dim': 128,
        'n_layers': 6,
        'lr': 1e-3,
        'batch_size':  8,
        'n_epochs': 100,
        'k_neighbors': 10
    }
    
    # Initialize
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model
    model = EGNN(
        in_dim=2000,  # n_genes
        hidden_dim=config['hidden_dim'],
        out_dim=2,
        n_layers=config['n_layers']
    ).to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    
    # Graph builder
    graph_builder = GraphBuilder(method='knn', k=config['k_neighbors'])
    
    # Trainer
    trainer = EGNNTrainer(model, optimizer, device, graph_builder)
    
    # TODO: Load your dataset
    # dataloader = DataLoader(dataset, batch_size=config['batch_size'])
    datamodule, dataset_infos = setup_dataset(config)
    
    # Training loop
    for epoch in range(config['n_epochs']):
        train_loss = trainer.train_epoch(datamodule.train_dataloader(), epoch)
        print(f"Epoch {epoch}: Loss = {train_loss:.4f}")


if __name__ == '__main__':
    main()