# SegFormer Specific Configuration
MODEL_CONFIG = {
    'backbone_name': 'nvidia/mit-b1',
    'num_classes': 19,
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 6e-5,
    'optimizer': 'adamw',
    'loss_type': 'cityscapes',
}
