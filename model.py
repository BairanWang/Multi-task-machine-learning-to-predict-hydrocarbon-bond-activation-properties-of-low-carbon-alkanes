import torch

from torch import nn
from torch.nn import Module


class BatchNorm(Module):
    mean = None
    std = None
    def __init__(self, dim=1) -> None:
        super().__init__()
        self.dim = dim
    
    def forward(self, x):
        self.mean = x.mean()
        self.std = x.std()
        return (x - self.mean) / (self.std + 1e-6)


class SelfAttention(Module):
    def __init__(self, hidden_size) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.o_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        # x: (batch_size, seq_len, hidden_size)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        attention = torch.matmul(query, key.transpose(1, 2)) / (self.hidden_size ** 0.5)
        attention = nn.functional.softmax(attention, dim=-1)

        output = torch.matmul(attention, value)
        output = self.o_proj(output)
        return output
    

class EncoderLayer(Module):
    def __init__(self, hidden_size) -> None:
        super().__init__()

        self.self_attention = SelfAttention(hidden_size)
        self.activation = nn.ReLU()

        self.out_project = nn.Linear(
            in_features=hidden_size,
            out_features=hidden_size,
        )
    
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # x: (batch_size, seq_len, hidden_size)
        hidden_state = self.self_attention(x)
        hidden_state = self.dropout(hidden_state)
        hidden_state = hidden_state + x

        # hidden_state: (batch_size, seq_len, hidden_size)
        hidden_state = self.activation(hidden_state)

        # hidden_state: (batch_size, seq_len, hidden_size)
        hidden_state = self.out_project(hidden_state)
        hidden_state = self.dropout(hidden_state)
        return hidden_state
    

class EncoderRegressor(nn.Module):
    def __init__(self, seq_len, in_features, hidden_size, num_layers, out_features) -> None:
        super().__init__()
        self.input_norm = BatchNorm(dim=1)
        self.input_embedding = nn.Linear(
            in_features=in_features,
            out_features=hidden_size,
        )
        self.layers = nn.ModuleList([
            EncoderLayer(hidden_size) for _ in range(num_layers)
        ])

        self.regressor = nn.Linear(
            in_features=hidden_size * seq_len,
            out_features=out_features,
        )

    def forward(self, x):
        # x: (batch_size, seq_len, in_features)
        x = self.input_norm(x)
        x = self.input_embedding(x)
        for layer in self.layers:
            # x: (batch_size, seq_len, hidden_size)
            x = layer(x)
        
        batch_size, seq_len, hidden_size = x.shape
        x = x.view(batch_size, seq_len * hidden_size).contiguous()
        x = self.regressor(x)
        return x
    

class InteractionEncoderRegressor(nn.Module):
    def __init__(self, seq_len, in_features, hidden_size, num_layers, out_features) -> None:
        super().__init__()
        kernel_size = 3
        self.interaction_model = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=in_features, kernel_size=kernel_size),
            nn.ReLU(),
            nn.Conv1d(in_channels=in_features, out_channels=in_features, kernel_size=kernel_size),
            nn.ReLU(),
        )
        self.conv_output_size = seq_len - (kernel_size - 1) * 2
        self.up_proj = nn.Sequential(
            nn.Linear(
                in_features=self.conv_output_size,
                out_features=seq_len,
            ),
            nn.ReLU(),
            nn.Linear(
                in_features=seq_len,
                out_features=seq_len,
            ),
        )

        self.encoder = EncoderRegressor(
            seq_len=seq_len,
            in_features=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            out_features=out_features,
        )

    def forward(self, x):
        # x: (batch_size, seq_len, in_features)
        # -> (batch_size, in_feature, seq_len)
        batch_size, seq_len, in_features = x.shape
        y = self.interaction_model(x.reshape(batch_size, in_features, seq_len))
        y = self.up_proj(y)
        z = self.encoder(y.reshape(batch_size, seq_len, in_features))
        return z


class MLPRegressor(nn.Module):
    def __init__(self, in_features, hidden_size, num_layers, out_features) -> None:
        super().__init__()
        self.input_embedding = nn.Linear(
            in_features=in_features,
            out_features=hidden_size,
        )
        self.layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
        ])
        self.activation = nn.ReLU()

        self.regressor = nn.Linear(
            in_features=hidden_size,
            out_features=out_features,
        )

    def forward(self, x):
        # x: (batch_size, seq_len, in_features)
        if len(x.shape) > 2:
            x = x.view(x.shape[0], -1)
        
        x = self.input_embedding(x)
        for layer in self.layers:
            # x: (batch_size, seq_len, hidden_size)
            x = layer(x)
            x = self.activation(x)
        
        x = self.regressor(x)
        return x


MODEL_MAPPING = {
    "encoder": EncoderRegressor,
    "mlp": MLPRegressor,
    "interaction": InteractionEncoderRegressor,
}


if __name__ == "__main__":
    # model = EncoderRegressor(
    model = InteractionEncoderRegressor(
        seq_len=9,
        in_features=1,
        hidden_size=16,
        num_layers=2,
        out_features=4,
    )
    x = torch.randn(3, 9, 1)
    y = model(x)
    print(y.shape)