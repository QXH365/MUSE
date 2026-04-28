
# MUSE: Molecular Structure Elucidation from Mixture Infrared Spectra

> MUSE is a deep learning model for simultaneous functional group prediction, concentration estimation, and pure spectra disentanglement from mixture infrared (IR) spectra.

## ✨ Features

* **Physics-Informed Disentanglement**: Leverages the Beer-Lambert law ($x̂ = \sum c_k \cdot s_k \approx x$) for blind spectral unmixing.
* **Permutation-Equivariant Prediction**: Utilizes a DETR-style `TransformerDecoder` with K-slots and Hungarian Matching to handle unordered multi-component outputs.
* **Representation Disentanglement**: Splits slot features to separately predict molecular structure (functional groups) and spectral reconstruction, enforced by a covariance penalty.
* **OT-CFM Module**: Integrates Optimal Transport - Conditional Flow Matching for high-fidelity pure spectra generation.
* **Curriculum Learning**: Supports multi-stage training based on concentration variance.

## ⚙️ Installation

**Requirements:** Python 3.10+ and a CUDA-enabled GPU.

1. Clone the repository and create a virtual environment:
   ```bash
   conda create -n fg_env python=3.10 -y
   conda activate fg_env
   ```

2. Install PyTorch with CUDA support (Example for CUDA 11.8):
   ```bash
   pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
   ```

3. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🗄️ Dataset

Download the required `.parquet` dataset from:  
`https://zenodo.org/records/14770232`

Extract and place the dataset files in the `./data/` directory relative to your project root, or update the `data_path` in `config_fg.yaml`.

## 🚀 Usage

### 1. Data Preprocessing
Extract functional group labels from SMILES using RDKit:
```bash
python src/pre_data.py
```
*(Note: Ensure `INPUT_DATA_DIR` and `OUTPUT_DATA_DIR` in the script point to your actual data paths).*

### 2. Training
Run the training pipeline with your configuration:
```bash
python src/main_fg.py --config config_fg.yaml
```

### 3. Evaluation & Visualization
Perform inference and visualize the unmixed pure spectra:
```bash
python src/spec_checker.py
```
*(Note: Remember to update `ckpt_path` in `spec_checker.py` to point to your trained model checkpoint before running).*

## 📁 Project Structure

```text
.
├── config_fg.yaml        # Global configuration (hyperparameters, paths, loss weights)
├── requirements.txt      # Python dependencies
└── src/
    ├── pre_data.py       # SMILES parsing and functional group extraction
    ├── data_fg.py        # Parquet data loading and dynamic mixture synthesis
    ├── model_fg.py       # Core architecture (CNN Stem, Transformer, OT-CFM)
    ├── trainer_fg.py     # PyTorch Lightning trainer (Losses & Hungarian matching)
    ├── main_fg.py        # Training entry point
    ├── logger_fg.py      # Custom logging and metrics aggregation
    ├── spec_checker.py   # Evaluation and spectra disentanglement visualization
    └── utils.py          # Helper functions (chemistry parsing, SID calculation)
```
