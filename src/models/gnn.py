import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


class NARGNN(torch.nn.Module):
    def __init__(self, input_node_dim=2, input_edge_dim=2, hidden_dim=64, heads=4, dropout=0.0,
                 use_gru=True, use_reinject=True):
        super().__init__()
        self.dropout_rate = dropout
        self.use_gru = use_gru
        self.use_reinject = use_reinject

        # Match RecurrentNashGNN capacity: operate in hidden_dim * heads space
        self.embedding_size = hidden_dim * heads

        # Encoder: project raw features to full embedding space
        self.encoder = torch.nn.Linear(input_node_dim, self.embedding_size)

        # Processor (Recurrent GAT) — same dims as RecurrentNashGNN
        self.conv = GATv2Conv(
            in_channels=self.embedding_size,
            out_channels=hidden_dim,
            heads=heads,
            concat=True,
            edge_dim=input_edge_dim
        )

        # Memory Unit (GRU)
        if use_gru:
            gru_input_size = self.embedding_size * 2 if use_reinject else self.embedding_size
            self.gru = torch.nn.GRUCell(gru_input_size, self.embedding_size)

        # Decoder
        self.decoder = torch.nn.Linear(self.embedding_size, 1)

    def forward(self, data, steps=30):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # 1. Encode
        h_0 = F.elu(self.encoder(x))
        h = h_0

        all_step_predictions = []

        # 2. Process (Unroll loop)
        for _ in range(steps):
            # Message Passing
            h_msg = self.conv(h, edge_index, edge_attr=edge_attr)
            h_msg = F.elu(h_msg)
            h_msg = F.dropout(h_msg, p=self.dropout_rate, training=self.training)

            # Update hidden state
            if self.use_gru:
                if self.use_reinject:
                    gru_input = torch.cat([h_msg, h_0], dim=-1)
                else:
                    gru_input = h_msg
                h = self.gru(gru_input, h)
            else:
                h = h_msg

            # Decode at this step
            step_out = self.decoder(h)
            all_step_predictions.append(step_out)

        # 3. Stack -> [Batch_Nodes, Steps]
        return torch.stack(all_step_predictions, dim=1).squeeze(-1)
