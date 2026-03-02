import os
from pathlib import Path

# ============================================================================
# DATASET CONFIGURATION
# ============================================================================
DATASET_CONFIG = {
    'dataset_dir': 'cityscapes/Cityspaces',
    'num_classes': 19,
    'ignore_index': 255,
    'class_names': [
        'road', 'sidewalk', 'building', 'wall', 'fence',
        'pole', 'traffic light', 'traffic sign', 'vegetation', 'terrain',
        'sky', 'person', 'rider', 'car', 'truck',
        'bus', 'train', 'motorcycle', 'bicycle'
    ],
    'img_size': (512, 512),  # (height, width)
    'augmentation': True,
}

# ============================================================================
# AUGMENTATION CONFIGURATION
# ============================================================================
AUGMENTATION_CONFIG = {
    'train': {
        'horizontal_flip': 0.5,
        'vertical_flip': 0.1,
        'random_brightness': 0.2,
        'random_contrast': 0.2,
        'gaussian_noise': 0.1,
        'rotation': 10,  # degrees
        'scale': (0.9, 1.1),
        'elastic_transform': False,
    },
    'val': {
        'horizontal_flip': False,
        'vertical_flip': False,
    },
    'test': {
        'horizontal_flip': False,
        'vertical_flip': False,
    },
}

# ============================================================================
# INFERENCE CONFIGURATION
# ============================================================================
INFERENCE_CONFIG = {
    'batch_size': 16,
    'num_workers': 8,
    'post_processing': {
        'use_crf': False,
    },
    'tta': False,
}

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================
VISUALIZATION_CONFIG = {
    'palette': 'cityscapes',
    'save_predictions': True,
    'save_overlays': True,
    'overlay_alpha': 0.5,
    'class_labels': True,
}

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================
TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 16,
    'num_workers': 8,
    'learning_rate': 1e-3,
    'optimizer': 'adam',
    'loss_type': 'cityscapes',
    'scheduler_type': 'cosine',
    'warmup_epochs': 5,
    'checkpoint_dir': './checkpoints',
}

# ============================================================================
# LOSS CONFIGURATION
# ============================================================================
LOSS_CONFIG = {
    'loss_type': 'cityscapes',
    'ce': {
        'weight': None,
        'ignore_index': 255,
    },
    'dice': {
        'smooth': 1.0,
        'ignore_index': 255,
    },
    'focal': {
        'alpha': None,
        'gamma': 2.0,
        'ignore_index': 255,
    },
    'combo': {
        'ce_weight': 0.5,
        'dice_weight': 0.5,
        'ignore_index': 255,
    },
    'ohem': {
        'thresh': 0.6,
        'keep_ratio': 0.7,
        'ignore_index': 255,
    },
    'cityscapes': {
        'ohem_thresh': 0.7,
        'ohem_keep': 0.7,
        'dice_smooth': 1.0,
        'ohem_weight': 0.7,
        'dice_weight': 0.3,
        'ignore_index': 255,
    },
}

# ============================================================================
# HARDWARE CONFIGURATION
# ============================================================================
HARDWARE_CONFIG = {
    'device': 'cuda',
    'cuda_device_id': 0,
    'mixed_precision': True,
    'num_gpus': 1,
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================
LOGGING_CONFIG = {
    'log_dir': './logs',
    'log_interval': 1,
    'tensorboard': True,
    'save_json_log': True,
    'verbose': True,
}

# ============================================================================
# PATHS CONFIGURATION
# ============================================================================
PATHS_CONFIG = {
    'root_dir': Path(__file__).parent.parent,
    'dataset_dir': DATASET_CONFIG['dataset_dir'],
    'checkpoint_dir': './checkpoints',
    'log_dir': './logs',
    'output_dir': './outputs',
}
