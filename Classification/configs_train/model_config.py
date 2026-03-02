"""
Configuration for training different models
"""

MODELS_CONFIG = {
    'resnet': {
        'model_name': 'ResNet50',
        'module': 'Classification.models.resnet',
        'class_name': 'ResNet50',
        'epochs': 90,
        'batch_size': 256,
        'learning_rate': 0.1,  # SGD: higher LR
        'weight_decay': 1e-4,
    },
    'densenet': {
        'model_name': 'DenseNet',
        'module': 'Classification.models.densenet',
        'class_name': 'DenseNet',
        'epochs': 90,
        'batch_size': 256,
        'learning_rate': 0.1,  # SGD: higher LR
        'weight_decay': 1e-4,
    },
    'vgg': {
        'model_name': 'VGG',
        'module': 'Classification.models.vgg',
        'class_name': 'VGG',
        'epochs': 90,
        'batch_size': 256,
        'learning_rate': 0.01,  # VGG is deeper, needs lower LR
        'weight_decay': 5e-4,
    },
    'mobilenet': {
        'model_name': 'MobileNet',
        'module': 'Classification.models.mobilenet',
        'class_name': 'MobileNetv1',
        'epochs': 200,
        'batch_size': 256,
        'learning_rate': 0.045,  # Lightweight model, lower LR
        'weight_decay': 4e-5,
    },
    'mobilenetv2': {
        'model_name': 'MobileNetV2',
        'module': 'Classification.models.mobilenetv2',
        'class_name': 'MobileNetV2',
        'epochs': 200,
        'batch_size': 256,
        'learning_rate': 0.045,  # Lightweight model, lower LR
        'weight_decay': 4e-5,
    },
    'inception': {
        'model_name': 'GoogleNet',
        'module': 'Classification.models.inception',
        'class_name': 'GoogleNet',
        'epochs': 120,
        'batch_size': 256,
        'learning_rate': 0.1,  # SGD: higher LR
        'weight_decay': 1e-4,
    },
    'lenet': {
        'model_name': 'LeNet',
        'module': 'Classification.models.Lenet',
        'class_name': 'LeNet',
        'epochs': 100,
        'batch_size': 128,
        'learning_rate': 0.01,
        'weight_decay': 1e-5,
    },
    'visiontransformer': {
        'model_name': 'VisionTransformer',
        'module': 'Classification.models.visiontransformer',
        'class_name': 'VisionTransformer',
        'epochs': 300,
        'batch_size': 128,
        'learning_rate': 0.001,
        'weight_decay': 0.05,
        'optimizer': 'adamw',
    },
    'efficientnet': {
        'model_name': 'EfficientNet',
        'module': 'Classification.models.efficientnet',
        'class_name': 'EfficientNet',
        'version': 'b0',  # EfficientNet version: b0-b7
        'epochs': 200,  # Trained for 120 epochs (sufficient)
        'batch_size': 512,  # Smaller batch size for better gradient flow & generalization
        'learning_rate': 0.256,  # Match ResNet50 LR (0.045 was too low)
        'weight_decay': 1e-5,  # Good regularization
    },
}
