
import torch
import torch.nn as nn

ACTIVATIONS = {
    "sigmoid": nn.Sigmoid(),
    "tanh": nn.Tanh(),
    "relu": nn.ReLU(),
}


class BaseTextClassifier(nn.Module):


    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        embed_dim: int = 100,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        pad_idx: int = 0,
    ):
        super().__init__()

        assert activation in ACTIVATIONS, f"Invalid activation: {activation}"

        self.embed = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=pad_idx,
        )

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.activation = ACTIVATIONS[activation]

        self.fc_hidden = None
        self.fc_out = None

    @property
    def feature_dim(self) -> int:
        raise NotImplementedError("Subclasses must define feature_dim")

    def init_head(self):
     
        self.fc_hidden = nn.Linear(self.feature_dim, self.hidden_size)
        self.fc_out = nn.Linear(self.hidden_size, 1)

    def init_hidden(self, batch_size: int, device):
      
        raise NotImplementedError

    def forward_rnn(self, x: torch.Tensor) -> torch.Tensor:
 
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        feats = self.forward_rnn(x)
        h = self.fc_hidden(feats)
        h = self.activation(h)
        logits = self.fc_out(h)
        probs = torch.sigmoid(logits)
        return probs.squeeze(-1)  


# RNN CLASSIFIER

class RNNClassifier(BaseTextClassifier):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        embed_dim: int = 100,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        pad_idx: int = 0,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
        )

        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self._feature_dim = hidden_size
        self.init_head()

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def init_hidden(self, batch_size: int, device):
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)

    def forward_rnn(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        embedded = self.embed(x)
        h0 = self.init_hidden(batch_size, x.device)
        _, hn = self.rnn(embedded, h0)
        return hn[-1] 



# LSTM CLASSIFIER

class LSTMClassifier(BaseTextClassifier):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        embed_dim: int = 100,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        pad_idx: int = 0,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self._feature_dim = hidden_size
        self.init_head()

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def init_hidden(self, batch_size: int, device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0

    def forward_rnn(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        embedded = self.embed(x)
        h0, c0 = self.init_hidden(batch_size, x.device)
        _, (hn, _) = self.lstm(embedded, (h0, c0))
        return hn[-1]



# Bidirectional LSTM CLASSIFIER

class BiLSTMClassifier(BaseTextClassifier):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 64,
        embed_dim: int = 100,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: str = "relu",
        pad_idx: int = 0,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            embed_dim=embed_dim,
            num_layers=num_layers,
            dropout=dropout,
            activation=activation,
            pad_idx=pad_idx,
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )

        self._feature_dim = hidden_size * 2
        self.init_head()

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def init_hidden(self, batch_size: int, device):
        h0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size, device=device)
        return h0, c0

    def forward_rnn(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        embedded = self.embed(x)
        h0, c0 = self.init_hidden(batch_size, x.device)
        _, (hn, _) = self.lstm(embedded, (h0, c0))
     
        forward_last = hn[-2]
        backward_last = hn[-1]
        return torch.cat([forward_last, backward_last], dim=1)
