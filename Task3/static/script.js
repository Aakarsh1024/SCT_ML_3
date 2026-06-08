// SVM Vision Lab - Simplified Single-Card Script
const ringCircumference = 2 * Math.PI * 42; // r=42 -> ~263.89

document.addEventListener('DOMContentLoaded', () => {
    initDragAndDrop();
    
    // Bind reset button
    document.getElementById('btn-reset').addEventListener('click', resetClassifier);
});

// Drag & drop file upload initialization
function initDragAndDrop() {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    
    dropzone.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });
    
    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });
    
    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });
    
    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });
}

// Handle the uploaded file
function handleFile(file) {
    // 1. Show preview instantly
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('vis-original').src = e.target.result;
    };
    reader.readAsDataURL(file);
    
    // 2. Prepare visual panels (hide upload, show loading)
    document.getElementById('upload-panel').classList.add('hidden');
    document.getElementById('loading-panel').classList.remove('hidden');
    document.getElementById('result-panel').classList.add('hidden');
    
    // 3. Post to prediction API
    const formData = new FormData();
    formData.append('file', file);
    
    predictImage(formData);
}

// Perform API prediction call
async function predictImage(formData) {
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (response.status !== 200) {
            alert(data.error || 'Inference failed.');
            resetClassifier();
            return;
        }
        
        // Show results & update UI
        displayResults(data);
        
    } catch (err) {
        alert('Network error occurred during classification.');
        resetClassifier();
        console.error("Prediction error:", err);
    }
}

// Display results in the UI
function displayResults(data) {
    const classBadge = document.getElementById('pred-class-badge');
    const confidenceText = document.getElementById('pred-confidence-text');
    const ringConfidence = document.getElementById('ring-confidence');
    
    // 1. Update text fields
    classBadge.textContent = data.predicted_class;
    classBadge.className = `pred-badge ${data.predicted_class}`;
    confidenceText.textContent = `${(data.confidence * 100).toFixed(1)}%`;
    
    // 2. Update circular progress indicator
    const offset = ringCircumference - (data.confidence * ringCircumference);
    ringConfidence.style.strokeDashoffset = offset;
    
    // Color code the circle border
    if (data.predicted_class === 'cat') {
        ringConfidence.style.stroke = 'var(--color-cat)';
    } else {
        ringConfidence.style.stroke = 'var(--color-dog)';
    }
    
    // 3. Switch panels (hide loading, show result)
    document.getElementById('loading-panel').classList.add('hidden');
    document.getElementById('result-panel').classList.remove('hidden');
}

// Reset classification state
function resetClassifier() {
    // Clear inputs
    document.getElementById('file-input').value = '';
    document.getElementById('vis-original').src = '';
    
    // Reset ring
    const ringConfidence = document.getElementById('ring-confidence');
    ringConfidence.style.strokeDashoffset = ringCircumference;
    
    // Show upload, hide panels
    document.getElementById('upload-panel').classList.remove('hidden');
    document.getElementById('loading-panel').classList.add('hidden');
    document.getElementById('result-panel').classList.add('hidden');
}
