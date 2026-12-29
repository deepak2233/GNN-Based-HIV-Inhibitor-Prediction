import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear
from torch_geometric.nn import GATConv, GINConv, TopKPooling, TransformerConv
from torch_geometric.nn import global_mean_pool as gap


class GNN3(torch.nn.Module):
    def __init__(self, feature_size, edge_feature_size, embedding_size=256):
        super(GNN3, self).__init__()

        # Isomorphism layer (GIN for WL-test expressiveness)
        nn1 = torch.nn.Sequential(
            Linear(feature_size, embedding_size),
            BatchNorm1d(embedding_size),
            torch.nn.ReLU(),
            Linear(embedding_size, embedding_size),
        )
        self.isomorphism = GINConv(nn1)
        self.gin_bn = BatchNorm1d(embedding_size)

        # Transformer layer (local attention on the supplied edges)
        self.transformer = TransformerConv(embedding_size, embedding_size, heads=4)
        self.transformer_bn = BatchNorm1d(embedding_size * 4)
        self.transformer_reduce = Linear(embedding_size * 4, embedding_size)

        # Edge-aware GAT + TopKPooling blocks (passes bond features)
        self.conv1 = GATConv(
            embedding_size, embedding_size, heads=3, dropout=0.3, edge_dim=edge_feature_size
        )
        self.bn1 = BatchNorm1d(embedding_size * 3)
        self.head_transform1 = Linear(embedding_size * 3, embedding_size)
        self.pool1 = TopKPooling(embedding_size, ratio=0.8)

        self.conv2 = GATConv(
            embedding_size, embedding_size, heads=3, dropout=0.3, edge_dim=edge_feature_size
        )
        self.bn2 = BatchNorm1d(embedding_size * 3)
        self.head_transform2 = Linear(embedding_size * 3, embedding_size)
        self.pool2 = TopKPooling(embedding_size, ratio=0.5)

        self.conv3 = GATConv(
            embedding_size, embedding_size, heads=3, dropout=0.3, edge_dim=edge_feature_size
        )
        self.bn3 = BatchNorm1d(embedding_size * 3)
        self.head_transform3 = Linear(embedding_size * 3, embedding_size)
        self.pool3 = TopKPooling(embedding_size, ratio=0.3)

        # Output MLP (concatenated multi-scale)
        self.linear1 = Linear(embedding_size * 3, 512)
        self.linear_bn = BatchNorm1d(512)
        self.linear2 = Linear(512, 1)

    def forward(self, x, edge_attr, edge_index, batch_index):
        # GIN layer — structural topology awareness
        x = self.isomorphism(x, edge_index)
        x = self.gin_bn(x)
        x = F.relu(x)

        # Transformer layer over graph neighbors
        x = self.transformer(x, edge_index)
        x = self.transformer_bn(x)
        x = F.relu(x)
        x = self.transformer_reduce(x)

        # First edge-aware GAT block
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.head_transform1(x)
        x, edge_index, edge_attr, batch_index, _, _ = self.pool1(
            x, edge_index, edge_attr, batch_index
        )
        x1 = gap(x, batch_index)

        # Second edge-aware GAT block
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.head_transform2(x)
        x, edge_index, edge_attr, batch_index, _, _ = self.pool2(
            x, edge_index, edge_attr, batch_index
        )
        x2 = gap(x, batch_index)

        # Third edge-aware GAT block
        x = self.conv3(x, edge_index, edge_attr=edge_attr)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.head_transform3(x)
        x, edge_index, edge_attr, batch_index, _, _ = self.pool3(
            x, edge_index, edge_attr, batch_index
        )
        x3 = gap(x, batch_index)

        # Concat multi-scale pooled vectors
        x = torch.cat([x1, x2, x3], dim=1)

        # Output block
        x = self.linear1(x)
        x = self.linear_bn(x)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.linear2(x)

        return x
