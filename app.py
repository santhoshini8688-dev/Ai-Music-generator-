import os
import glob
import time
import uuid
import json
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

import preprocessor
import trainer
from trainer import TrainingManager

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024  # 5MB max upload size

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
GENERATED_DIR = os.path.join(BASE_DIR, "generated")

# Ensure directories exist
for folder in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, GENERATED_DIR]:
    os.makedirs(folder, exist_ok=True)

# Global Training Manager
training_manager = TrainingManager()

# Built-in Bach chorales that exist in the music21 corpus
BACH_CHORALES = [
    'bach/bwv66.6',
    'bach/bwv26.6',
    'bach/bwv65.2',
    'bach/bwv145.5',
    'bach/bwv248.9',
    'bach/bwv358',
    'bach/bwv438',
    'bach/bwv244.17'
]

@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')

@app.route('/api/dataset-info', methods=['GET'])
def dataset_info():
    """
    Returns counts of uploaded MIDI files, whether preprocessed data is ready, and training progress.
    """
    raw_files = glob.glob(os.path.join(RAW_DIR, "*.mid")) + glob.glob(os.path.join(RAW_DIR, "*.midi"))
    raw_file_names = [os.path.basename(f) for f in raw_files]
    
    dataset_path = os.path.join(PROCESSED_DIR, "dataset.pkl")
    dataset_exists = os.path.exists(dataset_path)
    vocab_exists = os.path.exists(os.path.join(PROCESSED_DIR, "vocab.json"))
    model_exists = os.path.exists(os.path.join(MODEL_DIR, "music_lstm.pth"))
    
    dataset_details = None
    if dataset_exists:
        try:
            import pickle
            with open(dataset_path, "rb") as f:
                data = pickle.load(f)
                dataset_details = {
                    "vocab_size": data.get("vocab_size", 0),
                    "total_notes": data.get("total_notes", 0),
                    "total_sequences": len(data.get("network_input", []))
                }
        except Exception as e:
            dataset_details = {"error": f"Failed to load dataset: {str(e)}"}
            
    return jsonify({
        "raw_files": raw_file_names,
        "dataset_ready": dataset_exists and vocab_exists,
        "model_trained": model_exists,
        "dataset_details": dataset_details,
        "training_status": training_manager.get_status()
    })

@app.route('/api/upload-midi', methods=['POST'])
def upload_midi():
    """
    Allows users to upload custom MIDI files.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
        
    if file:
        filename = secure_filename(file.filename)
        # Ensure it has a midi extension
        if not (filename.lower().endswith('.mid') or filename.lower().endswith('.midi')):
            return jsonify({"error": "Only .mid or .midi files are allowed"}), 400
            
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        return jsonify({"success": True, "filename": filename})

@app.route('/api/delete-raw-midi', methods=['POST'])
def delete_raw_midi():
    """
    Deletes an uploaded raw MIDI file.
    """
    data = request.json or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"error": "Filename not provided"}), 400
        
    file_path = os.path.join(RAW_DIR, secure_filename(filename))
    if os.path.exists(file_path):
        os.remove(file_path)
        return jsonify({"success": True})
    return jsonify({"error": "File not found"}), 404

@app.route('/api/preprocess', methods=['POST'])
def preprocess():
    """
    Triggers preprocessing of MIDI files.
    Source can be 'bach' (built-in corpus) or 'custom' (uploaded MIDI files).
    """
    data = request.json or {}
    source = data.get("source", "bach")
    seq_length = int(data.get("seq_length", 32))
    
    if source == "bach":
        midi_sources = BACH_CHORALES
    else:
        midi_sources = glob.glob(os.path.join(RAW_DIR, "*.mid")) + glob.glob(os.path.join(RAW_DIR, "*.midi"))
        if not midi_sources:
            return jsonify({"error": "No uploaded MIDI files found in data/raw. Upload some first or use the built-in Bach corpus."}), 400
            
    try:
        dataset_info = preprocessor.preprocess_dataset(midi_sources, seq_length=seq_length, output_dir=PROCESSED_DIR)
        return jsonify({
            "success": True,
            "vocab_size": dataset_info["vocab_size"],
            "total_notes": dataset_info["total_notes"],
            "total_sequences": len(dataset_info["network_input"])
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train():
    """
    Starts the training process in a background thread.
    """
    dataset_path = os.path.join(PROCESSED_DIR, "dataset.pkl")
    model_save_path = os.path.join(MODEL_DIR, "music_lstm.pth")
    vocab_path = os.path.join(PROCESSED_DIR, "vocab.json")
    
    if not (os.path.exists(dataset_path) and os.path.exists(vocab_path)):
        return jsonify({"error": "Dataset not preprocessed. Please run preprocessing first."}), 400
        
    data = request.json or {}
    epochs = int(data.get("epochs", 20))
    batch_size = int(data.get("batch_size", 64))
    lr = float(data.get("lr", 0.001))
    hidden_dim = int(data.get("hidden_dim", 256))
    num_layers = int(data.get("num_layers", 2))
    
    status = training_manager.get_status()["status"]
    if status == "training":
        return jsonify({"error": "Training is already in progress."}), 400
        
    training_manager.start_training(
        dataset_path=dataset_path,
        model_save_path=model_save_path,
        vocab_path=vocab_path,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        hidden_dim=hidden_dim,
        num_layers=num_layers
    )
    
    return jsonify({"success": True, "message": "Training started in background."})

@app.route('/api/train/status', methods=['GET'])
def train_status():
    """
    Queries current training progress.
    """
    return jsonify(training_manager.get_status())

@app.route('/api/train/stop', methods=['POST'])
def train_stop():
    """
    Stops the current training process.
    """
    training_manager.stop_training()
    return jsonify({"success": True, "message": "Training stopped."})

@app.route('/api/train/reset', methods=['POST'])
def train_reset():
    """
    Resets the training status to idle after a completion or error is acknowledged.
    """
    status = training_manager.get_status()["status"]
    if status in ["completed", "error"]:
        training_manager.update_status(status="idle", progress=0.0, current_epoch=0)
    return jsonify({"success": True})

@app.route('/api/generate', methods=['POST'])
def generate():
    """
    Generates a new music sequence, writes it to a MIDI file, and returns the metadata.
    """
    model_path = os.path.join(MODEL_DIR, "music_lstm.pth")
    vocab_path = os.path.join(PROCESSED_DIR, "vocab.json")
    
    if not os.path.exists(model_path):
        return jsonify({"error": "No trained model weights found. Please train the model first."}), 400
        
    data = request.json or {}
    length = int(data.get("length", 100))
    temperature = float(data.get("temperature", 1.0))
    note_duration = float(data.get("note_duration", 0.5))
    
    # Optional hyperparams if they were customized during training
    hidden_dim = int(data.get("hidden_dim", 256))
    num_layers = int(data.get("num_layers", 2))
    
    try:
        # Load dataset to grab a seed sequence
        seed_seq = None
        dataset_path = os.path.join(PROCESSED_DIR, "dataset.pkl")
        if os.path.exists(dataset_path):
            import pickle
            with open(dataset_path, "rb") as f:
                dataset_data = pickle.load(f)
                inputs = dataset_data["network_input"]
                if inputs:
                    # Choose a random sequence from input dataset
                    import random
                    with open(vocab_path.replace("vocab.json", "reverse_vocab.json"), "r") as f_rev:
                        reverse_vocab = json.load(f_rev)
                    random_input_indices = random.choice(inputs)
                    seed_seq = [reverse_vocab[str(idx)] for idx in random_input_indices]
                    
        # Generate sequence
        generated_notes = trainer.generate_music(
            model_path=model_path,
            vocab_path=vocab_path,
            seed_sequence=seed_seq,
            generate_length=length,
            temperature=temperature,
            hidden_dim=hidden_dim,
            num_layers=num_layers
        )
        
        # Save sequence as MIDI
        filename = f"gen_{int(time.time())}_{uuid.uuid4().hex[:6]}.mid"
        file_path = os.path.join(GENERATED_DIR, filename)
        preprocessor.sequence_to_midi(generated_notes, file_path, note_duration=note_duration)
        
        return jsonify({
            "success": True,
            "filename": filename,
            "notes": generated_notes,
            "note_count": len(generated_notes)
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/generated-files', methods=['GET'])
def get_generated_files():
    """
    Lists generated MIDI files.
    """
    midi_files = glob.glob(os.path.join(GENERATED_DIR, "*.mid"))
    file_info = []
    for f in midi_files:
        name = os.path.basename(f)
        stat = os.stat(f)
        file_info.append({
            "filename": name,
            "size_kb": round(stat.st_size / 1024, 2),
            "created_at": time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(stat.st_mtime))
        })
    # Sort by creation time descending
    file_info.sort(key=lambda x: x["created_at"], reverse=True)
    return jsonify(file_info)

@app.route('/generated/<filename>')
def serve_generated_file(filename):
    """
    Serves a generated MIDI file.
    """
    return send_from_directory(GENERATED_DIR, secure_filename(filename))

@app.route('/api/delete-generated', methods=['POST'])
def delete_generated():
    """
    Deletes a generated MIDI file.
    """
    data = request.json or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"error": "Filename not provided"}), 400
        
    file_path = os.path.join(GENERATED_DIR, secure_filename(filename))
    if os.path.exists(file_path):
        os.remove(file_path)
        return jsonify({"success": True})
    return jsonify({"error": "File not found"}), 404

if __name__ == '__main__':
    app.run(debug=True, port=5000)
