import music21
import os
import json
import pickle
import numpy as np

def parse_midi_file(file_path):
    """
    Parses a MIDI file (or a music21 corpus path) and extracts notes, chords, and rests.
    """
    try:
        if file_path.startswith('bach/'):
            # Load from built-in music21 corpus
            midi = music21.corpus.parse(file_path)
        else:
            # Load local MIDI file
            midi = music21.converter.parse(file_path)
            
        notes = []
        notes_to_parse = midi.flatten().notesAndRests
        
        for element in notes_to_parse:
            if isinstance(element, music21.note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, music21.chord.Chord):
                # Sort pitches by MIDI number to maintain consistent representation
                pitches_sorted = sorted(element.pitches, key=lambda p: p.midi)
                notes.append('.'.join(str(p) for p in pitches_sorted))
            elif isinstance(element, music21.note.Rest):
                notes.append("Rest")
                
        return notes
    except Exception as e:
        print(f"Error parsing file {file_path}: {e}")
        return []

def preprocess_dataset(midi_sources, seq_length=64, output_dir="data/processed"):
    """
    Loads MIDI files, builds vocabulary, generates training sequences, and saves everything.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_notes = []
    file_note_counts = {}
    
    for source in midi_sources:
        print(f"Processing source: {source}")
        notes = parse_midi_file(source)
        if notes:
            all_notes.extend(notes)
            file_note_counts[source] = len(notes)
            
    if not all_notes:
        raise ValueError("No notes could be extracted from the provided MIDI sources.")
        
    # Build vocabulary
    unique_notes = sorted(list(set(all_notes)))
    vocab = {note: i for i, note in enumerate(unique_notes)}
    reverse_vocab = {i: note for i, note in enumerate(unique_notes)}
    
    print(f"Dataset has {len(all_notes)} notes/chords/rests total.")
    print(f"Vocabulary size (unique tokens): {len(unique_notes)}")
    
    # Save vocabulary
    with open(os.path.join(output_dir, "vocab.json"), "w") as f:
        json.dump(vocab, f, indent=4)
        
    with open(os.path.join(output_dir, "reverse_vocab.json"), "w") as f:
        json.dump({str(k): v for k, v in reverse_vocab.items()}, f, indent=4)
        
    # Prepare training sequences
    network_input = []
    network_output = []
    
    for i in range(0, len(all_notes) - seq_length):
        sequence_in = all_notes[i : i + seq_length]
        sequence_out = all_notes[i + seq_length]
        
        network_input.append([vocab[char] for char in sequence_in])
        network_output.append(vocab[sequence_out])
        
    # Save prepared dataset
    dataset = {
        "network_input": network_input,
        "network_output": network_output,
        "vocab_size": len(vocab),
        "total_notes": len(all_notes),
        "file_note_counts": file_note_counts
    }
    
    with open(os.path.join(output_dir, "dataset.pkl"), "wb") as f:
        pickle.dump(dataset, f)
        
    return dataset

def sequence_to_midi(sequence, output_filepath, note_duration=0.5):
    """
    Converts a sequence of notes/chords/rests back into a MIDI file.
    """
    os.makedirs(os.path.dirname(output_filepath), exist_ok=True)
    midi_stream = music21.stream.Stream()
    
    # Add an piano instrument to the stream
    midi_stream.append(music21.instrument.Piano())
    
    for pattern in sequence:
        if pattern == "Rest":
            element = music21.note.Rest()
            element.duration.quarterLength = note_duration
            midi_stream.append(element)
        elif "." in pattern:
            # It's a chord
            notes_in_chord = pattern.split('.')
            chord_notes = []
            for n in notes_in_chord:
                new_note = music21.note.Note(n)
                chord_notes.append(new_note)
            element = music21.chord.Chord(chord_notes)
            element.duration.quarterLength = note_duration
            midi_stream.append(element)
        else:
            # It's a single note
            element = music21.note.Note(pattern)
            element.duration.quarterLength = note_duration
            midi_stream.append(element)
            
    # Write stream to file
    midi_stream.write('midi', fp=output_filepath)
    print(f"MIDI file saved to {output_filepath}")
