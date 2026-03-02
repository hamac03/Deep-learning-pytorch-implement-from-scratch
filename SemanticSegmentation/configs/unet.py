# UNET Specific Configuration
MODEL_CONFIG = {
    'in_channels': 3,
    'out_channels': 19,
    'features': [64, 128, 256, 512],
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'optimizer': 'adam',
    'loss_type': 'cityscapes',
}
