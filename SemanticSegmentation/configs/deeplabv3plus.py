# DeepLabV3+ Specific Configuration
MODEL_CONFIG = {
    'num_classes': 19,
    'output_stride': 16,
    'multi_grid': (1, 2, 4),
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'optimizer': 'adam',
    'loss_type': 'cityscapes',
}

PRESETS = {
    'deeplabv3plus_best': {
        'batch_size': 12,
        'epochs': 200,
        'learning_rate': 1e-3,
        'loss_type': 'cityscapes',
        'optimizer': 'adam',
    }
}
