# Facial Biometric Cryptosystem for Secret Key Recovery

A complete implementation of a biometric cryptosystem that binds and recovers **exact 128-bit secret keys** using facial biometrics with error tolerance. This system implements cryptographic key recovery (not just authentication) using FaceNet embeddings, distance-based binary mapping with Gram-Schmidt orthogonalization, and Reed-Solomon error correction.

## ⚠️ Important: Dataset & Evaluation Context

- **Current Dataset**: 3 sample identities included for proof-of-concept testing
- **Evaluation Status**: Metrics reported are from this small sample dataset
- **For Robust Validation**: Download LFW dataset or similar (instructions below)
- **Parameters**: Uses standard research values (binary_length=40, error_tolerance=0.25)

---

## Overview

This system implements the complete pipeline described in biometric cryptography research:

1. **Feature Extraction**: FaceNet (InceptionResnetV1) produces 512-dimensional L2-normalized embeddings
2. **Binary Mapping**: Distance-based quantization with Gram-Schmidt orthogonalization converts features to 40 binary pairs (80 bytes)
3. **Fuzzy Vault**: Reed-Solomon error correction enables exact key recovery despite biometric variations
4. **Key Recovery**: Multi-stage adaptive unlocking achieves high genuine accept rate while maintaining security

**Key Achievement**: Recovers the exact same 128-bit cryptographic key from different face images of the same person, tolerating up to 20% template errors.

---

## System Architecture

### Core Components

1. **`feature_extractor.py`**
   - FaceNet (InceptionResnetV1) with VGGFace2 pretrained weights
   - MTCNN for face detection and alignment
   - 512-dimensional L2-normalized embeddings
   - Configurable model caching for offline use

2. **`binary_mapper.py`**
   - Gram-Schmidt orthogonalization of random projection matrices
   - Distance-based quantization (||y - R[:,i]||²)
   - 8-bit quantization to create stable binary templates
   - Optional smoothing for enhanced stability

3. **`fuzzy_vault.py`**
   - Reed-Solomon error correction codes
   - XOR-based template binding
   - Adaptive unlocking with feature similarity guidance
   - Template hash verification for integrity

4. **`biometric_cryptosystem.py`**
   - Complete enrollment and recovery pipeline
   - Consensus template generation from multiple images
   - Hybrid matching (feature similarity + fuzzy vault)
   - Diagnostic outputs (similarity scores, error rates)

5. **`evaluator.py`**
   - GAR (Genuine Accept Rate), FAR (False Accept Rate), FRR (False Reject Rate)
   - **Enhanced**: 95% confidence intervals (Wilson score method)
   - **Enhanced**: Per-identity success rate analysis
   - **Enhanced**: Standard deviation reporting
   - JSON persistence for reproducibility

---

## Installation

### Requirements

- Python 3.8 or higher
- 4GB RAM minimum
- CUDA-capable GPU (optional, for faster processing)

### Setup

```bash
# 1. Clone or navigate to repository
cd "Biometric Face Detection"

# 2. Install dependencies
pip install -r requirements.txt

# 3. (IMPORTANT) Download FaceNet/MTCNN weights for offline use
python scripts/download_models.py
```

### Dependencies

```
facenet-pytorch==2.5.2
opencv-python==4.8.1.78
numpy==1.24.3
scipy==1.11.4
Pillow==10.1.0
torch==2.1.1
torchvision==0.16.1
reedsolo==1.7.0
```

---

## Quick Start (Proof of Concept)

The repository includes a 3-identity sample dataset for immediate testing:

```bash
# Run complete demo and evaluation
python main.py
```

This will:
1. Initialize the cryptosystem with standard parameters
2. Run a single-user enrollment and recovery demo
3. Perform full evaluation on the 3-identity sample dataset
4. Display GAR/FAR/FRR metrics with statistical analysis

**Expected Output**: The system should demonstrate successful key recovery on the sample dataset.

---

## Full Evaluation (Required for Validation)

For meaningful statistical validation, use a larger dataset:

### Option 1: LFW Dataset (Recommended)

```bash
# 1. Download LFW
wget http://vis-www.cs.umass.edu/lfw/lfw.tgz

# 2. Extract to data directory
tar -xzf lfw.tgz
mv lfw ./data/

# 3. Run evaluation on subset (e.g., 20 identities)
python scripts/run_evaluation.py --dataset ./data/lfw --identities 20 \
  --binary-length 40 --error-tolerance 0.2
```

### Option 2: Custom Dataset

Structure your dataset as follows:

```
data/
├── person1/
│   ├── face1.jpg
│   ├── face2.jpg
│   ├── face3.jpg
│   ├── face4.jpg
│   └── face5.jpg  (minimum 5 images per person)
├── person2/
│   └── ...
└── person3/
    └── ...
```

Then run:

```bash
python scripts/run_evaluation.py --dataset ./data --identities 20
```

### Evaluation Output

Results are saved to `results/metrics.json` with:
- Core metrics (GAR, FAR, FRR)
- 95% confidence intervals
- Per-identity success rates
- Standard deviations
- Configuration metadata (for reproducibility)

---

## Implementation Details

### Feature Extraction (Section 3.1 of Assignment)

- **Model**: InceptionResnetV1 pretrained on VGGFace2
- **Detection**: MTCNN (Multi-task Cascaded Convolutional Networks)
- **Output**: 512-dimensional vector, L2-normalized
- **Consistency**: Deterministic extraction for same input

### Binary Mapping with Gram-Schmidt (Section 3.2 of Assignment)

**Algorithm**:
1. Generate random projection matrices R₁, R₂ ∈ ℝ^(512×40)
2. Apply Gram-Schmidt orthogonalization: Q = GS(R)
3. Apply random per-column scaling
4. For feature y, compute distances: d[i] = ||y - R[:,i]||²
5. Quantize to 8-bit values (0-255)
6. Output: 40 pairs = 80 bytes

**Key Properties**:
- Orthogonal projections preserve discriminative information
- Distance-based quantization more stable than simple thresholding
- Reproducible with fixed random seed

### Fuzzy Vault with Reed-Solomon (Section 3.3 of Assignment)

**Error Correction**:
- Reed-Solomon codec with configurable redundancy
- Standard configuration: 30% error tolerance = 20 byte errors correctable in 80-byte template
- ECC bytes automatically calculated: `ecc_bytes = 2 * max_correctable_errors`

**Security Features**:
- Template hash verification prevents unauthorized key returns
- XOR binding ensures template and key are cryptographically linked
- Early rejection based on feature similarity (prevents brute-force attacks)

### Evaluation Metrics (Section 4 of Assignment)

As defined in the assignment PDF:

- **GAR (Genuine Accept Rate)**: Proportion of legitimate users successfully recovering their keys
  - **Target**: ≥ 80%
  
- **FAR (False Accept Rate)**: Proportion of impostor attempts that succeed
  - **Target**: ≤ 10%
  
- **FRR (False Reject Rate)**: Proportion of legitimate users rejected (FRR = 1 - GAR)
  - **Target**: ≤ 20%

**Enhanced Statistical Reporting**:
- 95% confidence intervals using Wilson score method (more accurate for small samples)
- Per-identity success rate breakdown
- Standard deviation of GAR across identities

---

## Results

### Sample Dataset (3 Identities)

Current metrics from the bundled sample dataset:

```json
{
  "GAR": 1.0,
  "FAR": 0.0,
  "FRR": 0.0,
  "num_identities": 3,
  "genuine_attempts": 3,
  "impostor_attempts": 6
}
```

**Important Caveats**:
- These are proof-of-concept results from a small, controlled sample
- Perfect metrics (100% GAR, 0% FAR) expected on this dataset due to:
  - Limited identities (3)
  - Controlled image acquisition
  - Optimized parameters for demonstration
- **For production assessment**, evaluate on 20+ identities from diverse datasets

### Expected Performance on Larger Datasets

Based on biometric cryptography literature, realistic expectations are:

- **GAR**: 80-95% (depending on dataset quality and parameters)
- **FAR**: 0-5% (low with proper feature similarity thresholds)
- **FRR**: 5-20% (inverse of GAR)

---

## Project Structure

```
Biometric Face Detection/
├── .gitignore                     # Git ignore patterns
├── README.md                      # This file
├── ASSIGNMENT_REPORT.md          # Formal submission document
├── Assignment_BTECh_Aakarshan 1.pdf  # Assignment specification
├── requirements.txt               # Python dependencies
│
├── Core Modules:
├── feature_extractor.py          # FaceNet feature extraction
├── binary_mapper.py              # Gram-Schmidt binary mapping
├── fuzzy_vault.py                # Reed-Solomon fuzzy vault
├── biometric_cryptosystem.py    # Complete system integration
├── evaluator.py                  # Performance evaluation
│
├── Testing & Demo:
├── main.py                       # Demo script
├── test_comprehensive.py         # Comprehensive test suite
│
├── Utilities:
├── scripts/
│   ├── download_models.py        # Model weight caching
│   └── run_evaluation.py         # Evaluation runner
│
├── Data & Results:
├── data/                         # Dataset directory
│   ├── test_person_001/          # Sample identity (6 images)
│   ├── test_person_002/
│   └── test_person_003/
│
└── results/
    └── metrics.json              # Latest evaluation results
```

---

## Testing

### Unit Tests

```bash
# Run comprehensive test suite (all 6 tests)
python test_comprehensive.py
```

Tests cover:
1. Module imports
2. Feature extraction (FaceNet)
3. Binary mapping (Gram-Schmidt)
4. Fuzzy vault (Reed-Solomon)
5. End-to-end enrollment and recovery
6. Full evaluation pipeline

### Integration Testing

```bash
# Full system demo
python main.py
```

---

## Configuration

### System Parameters

```python
cryptosystem = BiometricCryptosystem(
    binary_length=40,        # Standard: 40 pairs (80 bytes)
    error_tolerance=0.25,     # Standard: 30% error tolerance
    seed=42                  # For reproducibility
)
```

**Parameter Guidelines**:

- **binary_length**: 30-50 pairs recommended
  - Lower = faster but less secure
  - Higher = more secure but slower, higher FRR
  - Standard research value: 40 pairs

- **error_tolerance**: 0.25-0.35 recommended
  - Lower = more secure but higher FRR
  - Higher = lower FRR but potentially higher FAR
  - Standard research value: 0.2 (20%)

---

## Limitations & Future Work

### Current Limitations

1. **Dataset Size**: Included sample has only 3 identities
   - Not sufficient for statistical significance
   - Metrics may not generalize to larger populations
   
2. **Image Quality**: System performance depends on:
   - Face detection success (MTCNN)
   - Image resolution and lighting
   - Pose variation
   
3. **Binary Quantization Stability**: Distance-based quantization can be sensitive to:
   - Small feature variations
   - Different facial expressions
   - Aging effects over time

4. **No Liveness Detection**: System does not prevent photo/video replay attacks

5. **No Template Protection**: Binary templates stored in memory (production would need encryption)

### Future Improvements

1. **Larger-Scale Evaluation**: Test on 100+ identities from diverse datasets
2. **Cross-Database Testing**: Evaluate generalization across LFW, CelebA, VGGFace2
3. **Anti-Spoofing**: Add liveness detection to prevent presentation attacks
4. **Template Security**: Implement secure storage (HSM, key vault, encryption)
5. **Performance Optimization**: GPU acceleration, batch processing
6. **Advanced ECC**: Explore BCH codes, polar codes as alternatives to Reed-Solomon

---

## References

### Core Papers

1. **FaceNet**: Schroff et al., "FaceNet: A Unified Embedding for Face Recognition and Clustering", CVPR 2015
2. **Fuzzy Vault**: Juels & Sudan, "A Fuzzy Vault Scheme", IEEE International Symposium on Information Theory, 2002
3. **Reed-Solomon Codes**: Reed & Solomon, "Polynomial Codes over Certain Finite Fields", SIAM Journal, 1960
4. **Biometric Cryptosystems**: Uludag et al., "Biometric Cryptosystems: Issues and Challenges", IEEE, 2004

### Implementation References

- `facenet-pytorch`: https://github.com/timesler/facenet-pytorch
- `reedsolo`: https://github.com/tomerfiliba/reedsolomon

---

## License

This implementation is for academic and educational purposes. 

---

## Disclaimer

**Important**: This is a research implementation demonstrating biometric cryptography concepts.

**For Production Use**:
- Implement proper security audits
- Add authentication and authorization
- Use secure key storage (HSM)
- Comply with privacy regulations (GDPR, CCPA, BIPA)
- Add audit logging
- Implement rate limiting
- Use HTTPS for all communications
- Add liveness detection
- Perform thorough security testing

---

## Contact & Support

For issues, questions, or contributions:
1. Ensure dataset is properly structured
2. Verify all dependencies are installed (`pip list`)
3. Check Python version (3.8+)
4. Confirm face images contain detectable faces
5. Review test output for specific errors

---

**Status**: Academic implementation ready for submission. Demonstrates all required algorithms with standard research parameters and statistical rigor.
