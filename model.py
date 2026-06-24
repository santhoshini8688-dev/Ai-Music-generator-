import torch
import torch.nn as nn

class MusicLSTM(nn.Module):
    """
    An LSTM recurrent neural network model to learn and generate music note sequences.
    """
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, num_layers=2, dropout=0.3):
        super(MusicLSTM, self).__init__()
        
        # Embedding layer to represent notes/chords in continuous dense space
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Multi-layer LSTM network to capture sequential patterns over time
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        # Dense output layer to predict the next note/chord index
        self.fc = nn.Linear(hidden_dim, vocab_size)
        
    def forward(self, x, hidden=None):
        # Input x shape: (batch_size, sequence_length)
        embedded = self.embedding(x)  # (batch_size, sequence_length, embedding_dim)
        
        # lstm_out shape: (batch_size, sequence_length, hidden_dim)
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # Predict based on the final time-step of the LSTM sequence
        last_step_out = lstm_out[:, -1, :]  # (batch_size, hidden_dim)
        logits = self.fc(last_step_out)     # (batch_size, vocab_size)
        
        return logits, hidden
