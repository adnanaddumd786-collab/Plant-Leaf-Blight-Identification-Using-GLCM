# Dataset Directory

Place your labeled leaf images inside this directory using either of the two supported layouts:

## Option 1: Pre-split Dataset (Recommended for strict specimen separation)

```text
dataset/
├── train/
│   ├── Healthy/
│   └── Leaf_Blight/
├── validation/
│   ├── Healthy/
│   └── Leaf_Blight/
└── test/
    ├── Healthy/
    └── Leaf_Blight/
```

## Option 2: Single Folder (Automatic 70% / 15% / 15% Group-Aware Stratified Split)

```text
dataset/
├── Healthy/
└── Leaf_Blight/
```

Notes:
- Supported formats: `.jpg`, `.jpeg`, `.png`
- Minimum dimensions: `64 × 64` pixels (recommended `256 × 256` or larger)
- To avoid data leakage when using Option 2, name augmented variants of the same leaf consistently (e.g., `leaf042_orig.jpg`, `leaf042_aug1.jpg`) so the dataset loader keeps them in the same split.
- Additional disease class folders (e.g., `Early_Blight/`, `Late_Blight/`) are automatically supported in multiclass mode.
