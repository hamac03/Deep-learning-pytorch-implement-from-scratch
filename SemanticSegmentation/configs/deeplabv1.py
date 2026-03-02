# DeepLabV1 Specific Configuration
MODEL_CONFIG = {
    'num_classes': 19,
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'optimizer': 'adam',
    'loss_type': 'cityscapes',
}
