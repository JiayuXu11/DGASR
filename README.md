# DGASR: A Diffusion-Guided Attack on Sequential Recommendation

This repository contains the evaluation code and pre-generated attack data for **DGASR (Diffusion-Guided Attack on Sequential Recommenders)**, a novel data poisoning attack framework for sequential recommendation systems based on diffusion models.

> **Note**: The core attack implementation (`DiffuAttack/Attack_gd_diff.py`) will be made available upon publication. The current release includes pre-generated poisoned data and evaluation scripts to reproduce our experimental results.

## Overview

DGASR addresses the limitations of existing attack methodologies by:

- **Leveraging diffusion models** to generate highly realistic and diverse user behavior sequences
- **Introducing a theoretically-grounded guidance mechanism** to inject adversarial signals during the denoising process
- **Achieving superior attack efficacy** while maintaining strong stealthiness

## Key Features

- ✨ **High Attack Success Rate**: Outperforms baseline methods across multiple datasets
- 🔒 **Strong Stealthiness**: Generates sequences that closely mimic genuine user behavior
- 🎯 **Low Detection Rate**: Difficult to detect by existing defense mechanisms
- 🔄 **Flexible Configuration**: Supports various attack parameters and target items

## Project Structure

```
DGASR/
├── README.md                           # This file
├── SETUP.md                           # Environment setup and data preparation guide
├── USAGE.md                           # Usage instructions and examples
├── preprocess.py                      # Data preprocessing script (for Baby/Toys)
├── preprocess_yelp.py                 # Data preprocessing script (for Yelp)
├── convert_diffattack_output.py   # Attack output converter
├── DiffuAttack/                       # Main attack implementation
│   ├── Attack_gd_diff.py             # Diffusion-guided attack (available upon publication)
│   ├── diffusion_utils.py            # Diffusion model utilities
│   ├── utility.py                    # Helper functions
│   ├── Rec_model/                    # Recommendation model implementations
│   │   ├── GRU4REC.py
│   │   └── bert_modules/
│   ├── data/                         # Preprocessed datasets
│   ├── checkpoints/                  # Model checkpoints
│   └── surrogate_model/              # Pre-trained surrogate models
└── evaluation/                        # Evaluation scripts and results
    ├── evaluate_poisoning_impact.py  # Main evaluation script
    ├── process_results.py            # Results processing
    ├── preprocessed_data/            # Evaluation datasets
    ├── poisoned_data/                # Pre-generated attack sequences (provided)
    ├── ThreeRecomm/                  # Three recommendation models for evaluation
    │   ├── train_model.py
    │   ├── GRU4REC.py
    │   └── bert_modules/
    └── CL4SRecTorch/                 # CL4SRec model implementation
```

## Quick Start

### Option 1: Evaluate with Pre-generated Attack Data (Recommended)

This repository provides pre-generated poisoned data in `evaluation/poisoned_data/` to reproduce our experimental results immediately.

#### Step 1: Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-username/DGASR.git
cd DGASR

# Install dependencies
pip install -r requirements.txt
```

#### Step 2: Data Preparation

**For Amazon datasets (Baby/Toys):**
```bash
# Download raw datasets and place in raw_data/
# Preprocess datasets (example: Amazon Baby)
python preprocess.py --dataset Baby --raw_path raw_data --output_path preprocessed_data
```

**For Yelp dataset:**
```bash
# Download raw Yelp dataset and place in raw_data/
# Preprocess Yelp dataset
python preprocess_yelp.py --raw_path raw_data --output_path preprocessed_data
```


#### Step 3: Evaluate Attack Impact

```bash
cd evaluation
python evaluate_poisoning_impact.py --original_data_dir ../preprocessed_data/Baby --poisoned_data_path poisoned_data/Baby/cb_w1.0_attackw2_topk100_surdiff_epoch27_step20_seq10_lr0.01_norepeat_fromnoise_attackrange5_default/125_0.5.txt --model gru4rec
```

**Available options:**
- Datasets: `Baby`, `Toys`, `Yelp`
- Model types: `GRU4REC`, `BERT4Rec`, `CL4SRec`

---

### Option 2: Run Complete Attack Pipeline (Available Upon Publication)

To generate attack sequences from scratch and evaluate them:

#### Step 1: Environment Setup

```bash
# Clone the repository
git clone https://github.com/your-username/DGASR.git
cd DGASR

# Install dependencies
pip install -r requirements.txt
```

#### Step 2: Data Preparation

**For Amazon datasets (Baby/Toys):**
```bash
# Download raw datasets and place in raw_data/
# Preprocess datasets (example: Amazon Baby)
python preprocess.py --dataset Baby --raw_path raw_data --output_path preprocessed_data
```

**For Yelp dataset:**
```bash
# Download raw Yelp dataset and place in raw_data/
# Preprocess Yelp dataset
python preprocess_yelp.py --raw_path raw_data --output_path preprocessed_data
```

#### Step 3: Build Sequential Data

```bash
cd DiffuAttack
python build_seq_data.py --dataset Baby
cd ..
```

#### Step 4: Run DGASR Attack

```bash
cd DiffuAttack
python Attack_gd_diff.py --dataset Baby --target_item 100 --attack_type cb
cd ..
```

#### Step 5: Convert Attack Outputs

```bash
# Convert attack outputs to evaluation format
python convert_diffattack_output.py
```

#### Step 6: Evaluate Results

```bash
cd evaluation
python evaluate_poisoning_impact.py --dataset Baby --model_type GRU4REC
```

**Note**: The attack generation code (`Attack_gd_diff.py`) will be released upon publication.

For comprehensive usage instructions, see [USAGE.md](USAGE.md).


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Diffusion model implementation is based on [advdiff](https://github.com/EricDai0/advdiff/tree/main)
- CL4SRec implementation adapted from [CL4SRec-pytorch](https://github.com/JamZheng/CL4SRec-pytorch)
- BERT4Rec implementation adapted from [BERT4Rec-VAE-Pytorch](https://github.com/jaywonchung/BERT4Rec-VAE-Pytorch)
- GRU4Rec implementation from [GRU4Rec](https://github.com/hidasib/GRU4Rec)

## Contact

For questions or issues, please open an issue on GitHub or contact the authors.

---

**Note**: This is research code for academic purposes. Please use responsibly and in accordance with applicable laws and regulations.

