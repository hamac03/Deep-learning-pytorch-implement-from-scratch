# PSPNet Specific Configuration
MODEL_CONFIG = {
    'num_classes': 19,
    'output_stride': 16,
    'use_aux': True,
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 64,
    'learning_rate': 1e-3,
    'optimizer': 'adam',
    'loss_type': 'cityscapes',
    'warmup_epochs': 5,
    'scheduler_type': 'cosine',
}

PRESETS = {
    'pspnet_standard': {
        'training': {
            'batch_size': 16,
            'learning_rate': 1e-3,
        }
    },
    'pspnet_high_res': {
        'dataset': {
            'img_size': (768, 768),
        },
        'training': {
            'batch_size': 8,
        }
    }
}
