// STATE VARIABLES
let currentDatasetInfo = null;
let trainingPollInterval = null;
let lossChart = null;

// Audio Playback State
let currentMidiBuffer = null;
let currentMidiData = null;
let synth = null;
let recorder = null;
let isPlaying = false;
let isRecording = false;
let playbackTimeUpdateInterval = null;
let activeMidiFile = null;

// Canvas Visualizer State
const canvas = document.getElementById("visualizerCanvas");
const ctx = canvas.getContext("2d");
let animationFrameId = null;
let particles = [];
let notesToDraw = [];
let minMidiNote = 48; // default boundaries C3
let maxMidiNote = 84; // default boundaries C6
let pixelsPerSecond = 80;

// Initialize Web Audio Synths
function initSynth(preset) {
    if (synth) {
        synth.dispose();
    }
    
    // Create effects
    const reverb = new Tone.Reverb({ decay: 2.5, wet: 0.35 }).toDestination();
    const delay = new Tone.FeedbackDelay("8n", 0.25).toDestination();
    const chorus = new Tone.Chorus(4, 2.5, 0.5).start().toDestination();
    
    if (preset === "warm-piano") {
        // Polyphonic Rhodes-like Piano
        synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: "sine" },
            envelope: {
                attack: 0.02,
                decay: 0.1,
                sustain: 0.8,
                release: 1.2
            }
        }).connect(reverb);
    } else if (preset === "neon-lead") {
        // 80s Retrowave Saw Lead
        synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: "sawtooth" },
            envelope: {
                attack: 0.05,
                decay: 0.2,
                sustain: 0.5,
                release: 0.4
            }
        }).connect(delay).connect(reverb);
    } else if (preset === "ambient-pad") {
        // Soft slow-attack pad
        synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: "triangle" },
            envelope: {
                attack: 0.6,
                decay: 0.4,
                sustain: 0.9,
                release: 2.0
            }
        }).connect(chorus).connect(reverb);
    } else if (preset === "music-box") {
        // Crystal music box
        synth = new Tone.PolySynth(Tone.Synth, {
            oscillator: { type: "sine" },
            envelope: {
                attack: 0.005,
                decay: 0.05,
                sustain: 0.0,
                release: 0.8
            }
        }).connect(delay).connect(reverb);
    }
    
    // Connect to recorder if active
    if (recorder) {
        synth.connect(recorder);
    }
}

// SETUP CHART
function initLossChart() {
    const ctxChart = document.getElementById("lossChart").getContext("2d");
    if (lossChart) {
        lossChart.destroy();
    }
    lossChart = new Chart(ctxChart, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Training Loss',
                data: [],
                borderColor: '#00f0ff',
                backgroundColor: 'rgba(0, 240, 255, 0.1)',
                borderWidth: 2,
                fill: true,
                tension: 0.3,
                pointRadius: 1,
                pointHoverRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#8b899c', font: { size: 10 } },
                    title: { display: true, text: 'Epoch', color: '#8b899c', font: { size: 10 } }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.05)' },
                    ticks: { color: '#8b899c', font: { size: 10 } },
                    title: { display: true, text: 'Loss', color: '#8b899c', font: { size: 10 } }
                }
            }
        }
    });
}

// FORMAT TIME
function formatTime(seconds) {
    if (isNaN(seconds) || seconds === Infinity) return "00:00";
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
}

// UPDATE DATASET UI ELEMENTS
function updateDatasetUI(info) {
    currentDatasetInfo = info;
    const uploadedList = document.getElementById("uploaded-files-list");
    const uploadedCount = document.getElementById("uploaded-count");
    
    // Clear list
    uploadedList.innerHTML = "";
    
    if (info.raw_files && info.raw_files.length > 0) {
        uploadedCount.textContent = info.raw_files.length;
        info.raw_files.forEach(filename => {
            const li = document.createElement("li");
            li.innerHTML = `
                <span class="file-name">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:14px;height:14px;color:var(--text-secondary);">
                        <path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>
                    </svg>
                    ${filename}
                </span>
                <button class="delete-file-btn" onclick="deleteRawFile('${filename}')">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:14px;height:14px;">
                        <path d="M3 6h18M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>
                    </svg>
                </button>
            `;
            uploadedList.appendChild(li);
        });
    } else {
        uploadedCount.textContent = "0";
        uploadedList.innerHTML = `<li class="empty-list-msg">No MIDI files uploaded yet.</li>`;
    }
    
    // Update preprocessing stats
    const statsBox = document.getElementById("dataset-stats-box");
    const statVocab = document.getElementById("stat-vocab");
    const statSequences = document.getElementById("stat-sequences");
    const btnTrainStart = document.getElementById("btn-train-start");
    
    if (info.dataset_ready && info.dataset_details) {
        statsBox.classList.remove("hidden");
        statVocab.textContent = info.dataset_details.vocab_size;
        statSequences.textContent = info.dataset_details.total_sequences;
        btnTrainStart.disabled = false;
    } else {
        statsBox.classList.add("hidden");
        btnTrainStart.disabled = true;
    }
    
    // Update generation state
    const btnGenerate = document.getElementById("btn-generate");
    if (info.model_trained) {
        btnGenerate.disabled = false;
        document.getElementById("player-track-name").textContent = "Ready to Compose";
    } else {
        btnGenerate.disabled = true;
    }
    
    // Handle background training status
    handleTrainingStatus(info.training_status);
}

// LOAD DATASET INFO
async function fetchDatasetInfo() {
    try {
        const response = await fetch('/api/dataset-info');
        const data = await response.json();
        updateDatasetUI(data);
    } catch (err) {
        console.error("Error fetching dataset info:", err);
    }
}

// DELETE UPLOADED FILE
async function deleteRawFile(filename) {
    try {
        const response = await fetch('/api/delete-raw-midi', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename })
        });
        const res = await response.json();
        if (res.success) {
            fetchDatasetInfo();
        } else {
            alert("Error: " + res.error);
        }
    } catch (err) {
        console.error("Error deleting file:", err);
    }
}

// HANDLE TRAINING MONITOR UI
function handleTrainingStatus(statusInfo) {
    const monitorBox = document.getElementById("training-monitor-box");
    const btnTrainStart = document.getElementById("btn-train-start");
    const btnTrainStop = document.getElementById("btn-train-stop");
    
    if (statusInfo.status === "training") {
        monitorBox.classList.remove("hidden");
        btnTrainStart.classList.add("hidden");
        btnTrainStop.classList.remove("hidden");
        
        document.getElementById("monitor-epoch").textContent = `${statusInfo.current_epoch} / ${statusInfo.total_epochs}`;
        document.getElementById("monitor-loss").textContent = statusInfo.loss ? statusInfo.loss.toFixed(4) : "0.0000";
        document.getElementById("monitor-pct").textContent = `${statusInfo.progress}%`;
        document.getElementById("monitor-progress-bar").style.width = `${statusInfo.progress}%`;
        
        // Update Chart
        if (lossChart) {
            // Re-sync chart with epochs
            const currentLabelCount = lossChart.data.labels.length;
            if (statusInfo.current_epoch > currentLabelCount) {
                for (let e = currentLabelCount + 1; e <= statusInfo.current_epoch; e++) {
                    lossChart.data.labels.push(e);
                    // Standardize points. The final one has actual loss
                    if (e === statusInfo.current_epoch) {
                        lossChart.data.datasets[0].data.push(statusInfo.loss);
                    } else {
                        lossChart.data.datasets[0].data.push(null);
                    }
                }
                lossChart.update();
            } else if (statusInfo.current_epoch > 0) {
                // Update last loss
                lossChart.data.datasets[0].data[statusInfo.current_epoch - 1] = statusInfo.loss;
                lossChart.update();
            }
        }
        
        // Start polling if not already
        if (!trainingPollInterval) {
            trainingPollInterval = setInterval(pollTrainingStatus, 1500);
        }
    } else {
        btnTrainStart.classList.remove("hidden");
        btnTrainStop.classList.add("hidden");
        
        if (statusInfo.status === "completed") {
            document.getElementById("monitor-progress-bar").style.width = "100%";
            document.getElementById("monitor-pct").textContent = "100%";
            alert("LSTM model training completed successfully!");
            clearInterval(trainingPollInterval);
            trainingPollInterval = null;
            
            // Reset status on backend to idle to prevent alert loop
            fetch('/api/train/reset', { method: 'POST' })
                .then(() => fetchDatasetInfo())
                .catch(err => console.error("Error resetting training status:", err));
        } else if (statusInfo.status === "error") {
            alert("Training error: " + statusInfo.error_message);
            clearInterval(trainingPollInterval);
            trainingPollInterval = null;
            
            // Reset status on backend to idle
            fetch('/api/train/reset', { method: 'POST' })
                .then(() => fetchDatasetInfo())
                .catch(err => console.error("Error resetting training status:", err));
        } else {
            clearInterval(trainingPollInterval);
            trainingPollInterval = null;
        }
    }
}

// POLL TRAINING STATUS
async function pollTrainingStatus() {
    try {
        const response = await fetch('/api/train/status');
        const data = await response.json();
        handleTrainingStatus(data);
    } catch (err) {
        console.error("Error polling training status:", err);
    }
}

// CANVAS DRAW & SYNTHESIA ANIMATION ENGINE
function resizeCanvas() {
    const rect = canvas.parentElement.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;
}

// Spawn sparks when a note is active
function spawnParticles(x, y, color) {
    for (let i = 0; i < 6; i++) {
        particles.push({
            x: x,
            y: y,
            vx: (Math.random() - 0.5) * 6,
            vy: -Math.random() * 5 - 2,
            size: Math.random() * 4 + 2,
            alpha: 1.0,
            color: color
        });
    }
}

// Visualizer animation frame loop
function drawVisualizer() {
    animationFrameId = requestAnimationFrame(drawVisualizer);
    
    // Clear with slight trailing alpha for glowing trails
    ctx.fillStyle = "rgba(2, 1, 8, 0.25)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    const width = canvas.width;
    const height = canvas.height;
    const keyboardHeight = 40;
    const keyboardY = height - keyboardHeight;
    const currentSeconds = Tone.Transport.seconds;
    
    // Calculate key layout
    const keysCount = maxMidiNote - minMidiNote + 1;
    const keyWidth = width / keysCount;
    
    // Draw falling piano-roll notes
    if (notesToDraw.length > 0) {
        ctx.shadowBlur = 0;
        
        notesToDraw.forEach(note => {
            // Note X position based on MIDI pitch
            const keyIndex = note.midi - minMidiNote;
            if (keyIndex < 0 || keyIndex >= keysCount) return;
            
            const x = keyIndex * keyWidth;
            const noteColor = `hsl(${(note.midi * 8) % 360}, 100%, 65%)`;
            
            // Calculate time coordinates
            const timeSinceStart = currentSeconds - note.time;
            
            // Y position of note top and bottom
            // scrolling downwards: notes come from top (0) down to keyboard (keyboardY)
            const yBottom = keyboardY - (note.time - currentSeconds) * pixelsPerSecond;
            const yTop = yBottom - note.duration * pixelsPerSecond;
            
            // Render only if visible
            if (yBottom > 0 && yTop < keyboardY) {
                // Is the note currently playing?
                const isActive = (currentSeconds >= note.time && currentSeconds <= note.time + note.duration);
                
                ctx.fillStyle = noteColor;
                if (isActive) {
                    // Glow active notes
                    ctx.shadowColor = noteColor;
                    ctx.shadowBlur = 12;
                    ctx.fillStyle = "#ffffff";
                    
                    // Trigger sparks at keyboard junction
                    if (Math.random() < 0.3) {
                        spawnParticles(x + keyWidth / 2, keyboardY, noteColor);
                    }
                } else {
                    ctx.shadowBlur = 0;
                }
                
                // Draw rounded rectangle note
                const noteHeight = yBottom - yTop;
                ctx.beginPath();
                ctx.roundRect(x + 1, yTop, keyWidth - 2, noteHeight, 4);
                ctx.fill();
            }
        });
    }
    
    // Reset shadow blur
    ctx.shadowBlur = 0;
    
    // Draw virtual piano keyboard at the bottom
    for (let i = 0; i < keysCount; i++) {
        const midiNum = minMidiNote + i;
        const x = i * keyWidth;
        
        // Determine color based on whether it is active
        let isActive = false;
        let activeColor = "";
        
        notesToDraw.forEach(note => {
            if (note.midi === midiNum && currentSeconds >= note.time && currentSeconds <= note.time + note.duration) {
                isActive = true;
                activeColor = `hsl(${(note.midi * 8) % 360}, 100%, 65%)`;
            }
        });
        
        // Key colors (white/black keys representation)
        const noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
        const isBlackKey = noteNames[midiNum % 12].includes("#");
        
        if (isActive) {
            ctx.fillStyle = activeColor;
            ctx.shadowColor = activeColor;
            ctx.shadowBlur = 15;
        } else {
            ctx.fillStyle = isBlackKey ? "#151322" : "#2a273b";
        }
        
        ctx.fillRect(x + 1, keyboardY + 2, keyWidth - 2, keyboardHeight - 4);
        ctx.shadowBlur = 0;
    }
    
    // Draw & update sparks/particles
    particles.forEach((p, idx) => {
        p.x += p.vx;
        p.y += p.vy;
        p.vy += 0.15; // gravity
        p.alpha -= 0.02;
        p.size *= 0.98;
        
        if (p.alpha <= 0) {
            particles.splice(idx, 1);
            return;
        }
        
        ctx.fillStyle = p.color;
        ctx.globalAlpha = p.alpha;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
        ctx.fill();
    });
    ctx.globalAlpha = 1.0;
}

// SETUP PLAYBACK FROM BUFFER OR MIDI DATA
async function loadMidiForPlayback(filename) {
    try {
        activeMidiFile = filename;
        const response = await fetch(`/generated/${filename}`);
        const arrayBuffer = await response.arrayBuffer();
        
        // Parse the MIDI data
        currentMidiData = new Midi(arrayBuffer);
        
        // Set track title
        document.getElementById("player-track-name").textContent = filename;
        
        // Count total notes
        let noteCount = 0;
        currentMidiData.tracks.forEach(t => noteCount += t.notes.length);
        document.getElementById("player-track-notes").textContent = `${noteCount} notes parsed`;
        
        // Populate notes for canvas visualizer
        notesToDraw = [];
        let lowest = 127;
        let highest = 0;
        
        currentMidiData.tracks.forEach(track => {
            track.notes.forEach(note => {
                notesToDraw.push({
                    midi: note.midi,
                    name: note.name,
                    time: note.time,
                    duration: note.duration
                });
                
                if (note.midi < lowest) lowest = note.midi;
                if (note.midi > highest) highest = note.midi;
            });
        });
        
        // Adjust bounds
        minMidiNote = Math.max(24, lowest - 2);
        maxMidiNote = Math.min(108, highest + 2);
        
        // Set seekbar maximum to track duration
        const seekbar = document.getElementById("player-seekbar");
        seekbar.max = Math.ceil(currentMidiData.duration * 10) / 10;
        seekbar.value = 0;
        seekbar.disabled = false;
        
        // Reset player UI
        document.getElementById("player-time-display").textContent = `00:00 / ${formatTime(currentMidiData.duration)}`;
        document.getElementById("btn-play-pause").disabled = false;
        document.getElementById("btn-record-audio").disabled = false;
        
        // Stop currently playing
        stopPlayback();
        
    } catch (err) {
        console.error("Error loading MIDI:", err);
        alert("Failed to load MIDI file: " + err.message);
    }
}

// START PLAYBACK SYSTEM
async function startPlayback() {
    if (!currentMidiData) return;
    
    // Initialize synthesis engine
    const preset = document.getElementById("synth-preset").value;
    initSynth(preset);
    
    await Tone.start();
    
    // Clear previous schedules
    Tone.Transport.cancel();
    
    // Setup Tone.js transport events
    currentMidiData.tracks.forEach(track => {
        track.notes.forEach(note => {
            Tone.Transport.schedule(time => {
                synth.triggerAttackRelease(note.name, note.duration, time);
            }, note.time);
        });
    });
    
    // Start Transport
    Tone.Transport.start();
    isPlaying = true;
    
    // Play Button state
    const playBtn = document.getElementById("btn-play-pause");
    playBtn.querySelector(".play-icon").classList.add("hidden");
    playBtn.querySelector(".pause-icon").classList.remove("hidden");
    
    // Hide overlay message on visualizer
    document.getElementById("visualizer-overlay-msg").classList.add("hidden");
    
    // Start playback visualizer loop
    resizeCanvas();
    if (!animationFrameId) {
        drawVisualizer();
    }
    
    // Start time/seekbar updater
    playbackTimeUpdateInterval = setInterval(() => {
        const seconds = Tone.Transport.seconds;
        document.getElementById("player-seekbar").value = seconds;
        document.getElementById("player-time-display").textContent = `${formatTime(seconds)} / ${formatTime(currentMidiData.duration)}`;
        
        // Handle end of playback
        if (seconds >= currentMidiData.duration) {
            stopPlayback();
        }
    }, 100);
}

// STOP PLAYBACK SYSTEM
function stopPlayback() {
    Tone.Transport.stop();
    isPlaying = false;
    
    const playBtn = document.getElementById("btn-play-pause");
    if (playBtn) {
        playBtn.querySelector(".play-icon").classList.remove("hidden");
        playBtn.querySelector(".pause-icon").classList.add("hidden");
    }
    
    if (playbackTimeUpdateInterval) {
        clearInterval(playbackTimeUpdateInterval);
        playbackTimeUpdateInterval = null;
    }
    
    // Reset seekbar
    document.getElementById("player-seekbar").value = 0;
    
    // Trigger recording save if active
    if (isRecording) {
        triggerSaveRecording();
    }
}

// RECORD SYNTHESIZED PLAYBACK
async function startAudioRecording() {
    await Tone.start();
    
    // Create new recorder
    recorder = new Tone.Recorder();
    
    // Initialize synth with recorder connected
    const preset = document.getElementById("synth-preset").value;
    initSynth(preset);
    
    // Stop any active play
    stopPlayback();
    
    // Start recording state
    isRecording = true;
    const recBtn = document.getElementById("btn-record-audio");
    recBtn.classList.add("recording");
    recBtn.innerHTML = `<span class="record-indicator"></span> Recording Synth...`;
    
    // Start Recorder
    recorder.start();
    
    // Start playback
    startPlayback();
}

// FINISH AND SAVE RECORDING
async function triggerSaveRecording() {
    isRecording = false;
    const recBtn = document.getElementById("btn-record-audio");
    recBtn.classList.remove("recording");
    recBtn.innerHTML = `<span class="record-indicator"></span> Record Audio (WAV)`;
    
    if (!recorder) return;
    
    try {
        const blob = await recorder.stop();
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.download = `${activeMidiFile.replace('.mid', '')}.wav`;
        anchor.href = url;
        anchor.click();
    } catch (err) {
        console.error("Recording save error:", err);
    }
}

// FETCH SAVED ARCHIVE FILES
async function fetchArchiveFiles() {
    try {
        const response = await fetch('/api/generated-files');
        const files = await response.json();
        const tbody = document.getElementById("archive-table-body");
        
        tbody.innerHTML = "";
        
        if (files.length === 0) {
            tbody.innerHTML = `
                <tr class="empty-archive-row">
                    <td colspan="4">No compositions generated yet. Complete step 3 to start saving files.</td>
                </tr>
            `;
            return;
        }
        
        files.forEach(file => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>
                    <strong style="color:var(--neon-blue);">${file.filename.split('_')[1] || 'Track'}</strong>
                    <span style="font-size:11px;color:var(--text-muted);display:block;">${file.filename}</span>
                </td>
                <td>${file.created_at}</td>
                <td>${file.size_kb} KB</td>
                <td>
                    <div class="action-row-buttons">
                        <button class="btn btn-secondary" onclick="loadMidiForPlayback('${file.filename}')">Load Studio</button>
                        <a href="/generated/${file.filename}" class="btn btn-primary" download="${file.filename}">MIDI</a>
                        <button class="btn btn-danger" onclick="deleteGeneratedFile('${file.filename}')">Delete</button>
                    </div>
                </td>
            `;
            tbody.appendChild(tr);
        });
    } catch (err) {
        console.error("Error fetching archive:", err);
    }
}

// DELETE ARCHIVED FILE
async function deleteGeneratedFile(filename) {
    if (!confirm("Are you sure you want to delete this composition?")) return;
    try {
        const response = await fetch('/api/delete-generated', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename })
        });
        const res = await response.json();
        if (res.success) {
            fetchArchiveFiles();
            if (activeMidiFile === filename) {
                // Clear active play state
                stopPlayback();
                currentMidiData = null;
                notesToDraw = [];
                document.getElementById("player-track-name").textContent = "No track generated";
                document.getElementById("player-track-notes").textContent = "-";
                document.getElementById("btn-play-pause").disabled = true;
                document.getElementById("btn-record-audio").disabled = true;
            }
        }
    } catch (err) {
        console.error("Error deleting composition:", err);
    }
}

// BIND DOM EVENT LISTENERS
document.addEventListener("DOMContentLoaded", () => {
    // Resize visualizer canvas
    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();
    
    // Initialize Chart
    initLossChart();
    
    // Load state
    fetchDatasetInfo();
    fetchArchiveFiles();
    
    // Dataset Toggle buttons (Bach vs Custom)
    const toggleLabels = document.querySelectorAll(".radio-toggle .toggle-btn");
    const customSection = document.getElementById("custom-uploads-section");
    
    toggleLabels.forEach(label => {
        label.addEventListener("click", () => {
            toggleLabels.forEach(l => l.classList.remove("active"));
            label.classList.add("active");
            
            const radio = label.querySelector("input");
            radio.checked = true;
            
            if (radio.value === "custom") {
                customSection.classList.remove("hidden");
            } else {
                customSection.classList.add("hidden");
            }
        });
    });
    
    // Drag and drop events
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("midi-file-input");
    
    dropZone.addEventListener("click", () => fileInput.click());
    
    dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "var(--neon-blue)";
    });
    
    dropZone.addEventListener("dragleave", () => {
        dropZone.style.borderColor = "rgba(189, 94, 255, 0.2)";
    });
    
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.style.borderColor = "rgba(189, 94, 255, 0.2)";
        if (e.dataTransfer.files.length > 0) {
            uploadFiles(e.dataTransfer.files);
        }
    });
    
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) {
            uploadFiles(fileInput.files);
        }
    });
    
    // Helper to upload files
    async function uploadFiles(files) {
        for (let file of files) {
            const formData = new FormData();
            formData.append("file", file);
            
            try {
                const response = await fetch('/api/upload-midi', {
                    method: 'POST',
                    body: formData
                });
                const res = await response.json();
                if (res.error) {
                    alert(`Error uploading ${file.name}: ${res.error}`);
                }
            } catch (err) {
                console.error("Error uploading file:", err);
            }
        }
        fetchDatasetInfo();
    }
    
    // Preprocess button clicked
    document.getElementById("btn-preprocess").addEventListener("click", async () => {
        const sourceVal = document.querySelector("input[name='dataset_source']:checked").value;
        const seqLenVal = document.getElementById("seq-length-input").value;
        
        const btn = document.getElementById("btn-preprocess");
        btn.disabled = true;
        btn.textContent = "Parsing MIDI...";
        
        try {
            const response = await fetch('/api/preprocess', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ source: sourceVal, seq_length: seqLenVal })
            });
            const data = await response.json();
            
            if (data.success) {
                fetchDatasetInfo();
                alert(`MIDI files successfully parsed!\nUnique tokens: ${data.vocab_size}\nTraining samples: ${data.total_sequences}`);
            } else {
                alert("Error preprocessing: " + data.error);
            }
        } catch (err) {
            console.error("Error running preprocessor:", err);
            alert("Connection error occurred during preprocessing.");
        } finally {
            btn.disabled = false;
            btn.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="btn-icon">
                    <path d="M22 12h-4l-3 9L9 3l-3 9H2"/>
                </svg>
                Parse & Preprocess MIDI
            `;
        }
    });
    
    // Start Training clicked
    document.getElementById("btn-train-start").addEventListener("click", async () => {
        const epochs = document.getElementById("input-epochs").value;
        const batch_size = document.getElementById("input-batch").value;
        const lr = document.getElementById("input-lr").value;
        const hidden_dim = document.getElementById("input-hidden").value;
        
        try {
            const response = await fetch('/api/train', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ epochs, batch_size, lr, hidden_dim })
            });
            const res = await response.json();
            if (res.success) {
                initLossChart(); // restart graph
                fetchDatasetInfo();
            } else {
                alert("Error starting training: " + res.error);
            }
        } catch (err) {
            console.error("Error starting training:", err);
        }
    });
    
    // Stop Training clicked
    document.getElementById("btn-train-stop").addEventListener("click", async () => {
        try {
            const response = await fetch('/api/train/stop', { method: 'POST' });
            const res = await response.json();
            if (res.success) {
                fetchDatasetInfo();
            }
        } catch (err) {
            console.error("Error stopping training:", err);
        }
    });
    
    // Generate notes slider
    const tempSlider = document.getElementById("gen-temp");
    const tempValDisplay = document.getElementById("gen-temp-val");
    tempSlider.addEventListener("input", () => {
        tempValDisplay.textContent = tempSlider.value;
    });
    
    // Generate notes clicked
    document.getElementById("btn-generate").addEventListener("click", async () => {
        const length = document.getElementById("gen-length").value;
        const temperature = tempSlider.value;
        const note_duration = 60 / document.getElementById("gen-tempo").value / 2; // default eighth notes
        const hidden_dim = document.getElementById("input-hidden").value;
        
        const btn = document.getElementById("btn-generate");
        btn.disabled = true;
        btn.textContent = "AI is Composing...";
        
        try {
            const response = await fetch('/api/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ length, temperature, note_duration, hidden_dim })
            });
            const res = await response.json();
            if (res.success) {
                fetchArchiveFiles();
                await loadMidiForPlayback(res.filename);
                // Auto play
                startPlayback();
            } else {
                alert("Generation failed: " + res.error);
            }
        } catch (err) {
            console.error("Error generating melody:", err);
        } finally {
            btn.disabled = false;
            btn.innerHTML = `
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" class="btn-icon">
                    <path d="m12 3-1.912 5.886L4.2 9.088l4.9 3.56L7.188 18.5 12 15l4.813 3.5-1.912-5.85 4.9-3.56-5.888-.202L12 3z"/>
                </svg>
                Generate New Melodies
            `;
        }
    });
    
    // Play / Pause button clicked
    document.getElementById("btn-play-pause").addEventListener("click", () => {
        if (isPlaying) {
            stopPlayback();
        } else {
            startPlayback();
        }
    });
    
    // Preset voice change updates currently playing synth
    document.getElementById("synth-preset").addEventListener("change", () => {
        if (isPlaying) {
            const preset = document.getElementById("synth-preset").value;
            initSynth(preset);
        }
    });
    
    // Seekbar manual seek
    const seekbar = document.getElementById("player-seekbar");
    seekbar.addEventListener("input", () => {
        if (currentMidiData) {
            const sec = parseFloat(seekbar.value);
            Tone.Transport.seconds = sec;
            document.getElementById("player-time-display").textContent = `${formatTime(sec)} / ${formatTime(currentMidiData.duration)}`;
        }
    });
    
    // Record Button clicked
    document.getElementById("btn-record-audio").addEventListener("click", () => {
        if (isRecording) {
            stopPlayback();
        } else {
            startAudioRecording();
        }
    });
});
