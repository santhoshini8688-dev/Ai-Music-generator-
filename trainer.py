import os
import time
import json
import pickle
import threading
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import MusicLSTM

class MusicDataset(Dataset):
    """
    A custom PyTorch Dataset for music sequences.
    """
    def __init__(self, inputs, targets):
        self.inputs = torch.tensor(inputs, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

class TrainingManager:
    """
    A thread-safe manager to coordinate background training and report status to the Flask app.
    """
    def __init__(self):
        self.status = {
            "status": "idle",       # idle, training, paused, completed, error
            "current_epoch": 0,
            "total_epochs": 0,
            "loss": 0.0,
            "progress": 0.0,
            "error_message": "",
            "dataset_info": None
        }
        self.stop_requested = False
        self.thread = None
        self._lock = threading.Lock()

    def get_status(self):
        with self._lock:
            return self.status.copy()

    def update_status(self, **kwargs):
        with self._lock:
            self.status.update(kwargs)

    def stop_training(self):
        self.stop_requested = True
        if self.thread and self.thread.is_alive():
            # Wait for thread to finish for a short time
            self.thread.join(timeout=2.0)
        self.status["status"] = "idle"

    def start_training(self, dataset_path, model_save_path, vocab_path, epochs=20, batch_size=64, lr=0.001, hidden_dim=256, num_layers=2):
        self.stop_training() # Ensure previous thread is cleaned up
        
        self.stop_requested = False
        self.thread = threading.Thread(
            target=self._train_loop,
            args=(dataset_path, model_save_path, vocab_path, epochs, batch_size, lr, hidden_dim, num_layers),
            daemon=True
        )
        self.thread.start()

    def _train_loop(self, dataset_path, model_save_path, vocab_path, epochs, batch_size, lr, hidden_dim, num_layers):
        try:
            self.update_status(status="training", current_epoch=0, total_epochs=epochs, loss=0.0, progress=0.0, error_message="")
            
            # Load dataset
            if not os.path.exists(dataset_path):
                raise FileNotFoundError(f"Dataset pickle file not found at {dataset_path}")
            
            with open(dataset_path, "rb") as f:
                dataset_data = pickle.load(f)
                
            inputs = dataset_data["network_input"]
            targets = dataset_data["network_output"]
            vocab_size = dataset_data["vocab_size"]
            
            self.update_status(dataset_info={
                "vocab_size": vocab_size,
                "total_sequences": len(inputs),
                "total_notes": dataset_data["total_notes"]
            })
            
            if len(inputs) == 0:
                raise ValueError("Dataset is empty. Not enough MIDI notes to form sequences.")
                
            dataset = MusicDataset(inputs, targets)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
            
            # Initialize Model
            model = MusicLSTM(vocab_size=vocab_size, hidden_dim=hidden_dim, num_layers=num_layers)
            
            # Load existing checkpoint if available to resume training
            if os.path.exists(model_save_path):
                try:
                    # Allow starting from previous weights if vocab size matches
                    checkpoint = torch.load(model_save_path, map_location=torch.device('cpu'))
                    # Check compatibility
                    if checkpoint['embedding.weight'].shape[0] == vocab_size:
                        model.load_state_dict(checkpoint)
                        print("Resuming training from existing checkpoint weights.")
                except Exception as e:
                    print(f"Could not load checkpoint: {e}. Starting training from scratch.")
            
            model.train()
            
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            
            print(f"Starting background training: epochs={epochs}, batch_size={batch_size}, lr={lr}")
            
            for epoch in range(1, epochs + 1):
                epoch_loss = 0.0
                batch_count = 0
                
                for x_batch, y_batch in dataloader:
                    if self.stop_requested:
                        print("Training stop requested.")
                        self.update_status(status="idle")
                        return
                        
                    optimizer.zero_grad()
                    logits, _ = model(x_batch)
                    loss = criterion(logits, y_batch)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    batch_count += 1
                    
                average_loss = epoch_loss / max(1, batch_count)
                progress = (epoch / epochs) * 100.0
                
                self.update_status(
                    current_epoch=epoch,
                    loss=round(average_loss, 4),
                    progress=round(progress, 1)
                )
                
                # Save model state checkpoint
                os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
                torch.save(model.state_dict(), model_save_path)
                
                # Small sleep to let CPU breathe and allow threading context switches
                time.sleep(0.01)
                
            self.update_status(status="completed", progress=100.0)
            print("Training finished successfully.")
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.update_status(status="error", error_message=str(e))


def generate_music(model_path, vocab_path, seed_sequence=None, generate_length=100, temperature=1.0, hidden_dim=256, num_layers=2):
    """
    Generates a new sequence of notes/chords/rests using the trained PyTorch LSTM model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model weights not found at {model_path}")
        
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary file not found at {vocab_path}")
        
    with open(vocab_path, "r") as f:
        vocab = json.load(f)
        
    with open(vocab_path.replace("vocab.json", "reverse_vocab.json"), "r") as f:
        reverse_vocab = json.load(f)
        
    vocab_size = len(vocab)
    
    # Initialize model and load weights
    model = MusicLSTM(vocab_size=vocab_size, hidden_dim=hidden_dim, num_layers=num_layers)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    # Check if seed sequence is provided
    if seed_sequence is None or len(seed_sequence) == 0:
        # Create a random seed sequence from vocabulary indices
        vocab_indices = list(vocab.values())
        current_seq = [vocab_indices[torch.randint(0, len(vocab_indices), (1,)).item()] for _ in range(32)]
    else:
        # Map seed sequence strings to vocab indices
        # If seed contains unknown tokens, fall back to random indices
        current_seq = []
        for note in seed_sequence:
            if note in vocab:
                current_seq.append(vocab[note])
            else:
                current_seq.append(torch.randint(0, vocab_size, (1,)).item())
                
    generated_notes = []
    
    with torch.no_grad():
        for _ in range(generate_length):
            # Format inputs to model: shape (1, seq_length)
            # Use the last 32 notes (or whatever sequence length is needed)
            input_seq = current_seq[-32:] if len(current_seq) >= 32 else current_seq
            # Pad sequence if too short
            if len(input_seq) < 32:
                input_seq = [0] * (32 - len(input_seq)) + input_seq
                
            input_tensor = torch.tensor([input_seq], dtype=torch.long)
            
            # Predict
            logits, _ = model(input_tensor)
            
            # Apply temperature sampling
            logits = logits[0] / max(1e-5, temperature)
            probs = torch.softmax(logits, dim=-1)
            
            # Sample index from distribution
            next_idx = torch.multinomial(probs, 1).item()
            
            # Add to sequence and generated output
            current_seq.append(next_idx)
            
            # Map index back to note string
            note_str = reverse_vocab[str(next_idx)]
            generated_notes.append(note_str)
            
    return generated_notes
