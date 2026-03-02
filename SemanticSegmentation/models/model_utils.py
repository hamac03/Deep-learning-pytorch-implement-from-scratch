import os
import sys
from pathlib import Path

# Add project root to sys.path if not already there
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Import models
from models.unet.model import UNET
from models.deeplabv1.model import VGG16_LargeFOV
from models.deeplabv3_v3plus.deeplabv3 import DeepLabV3
from models.deeplabv3_v3plus.deeplabv3plus import DeepLabV3Plus
from models.segformer.segformer import SegFormer
from models.PSPNet.pspnet import PSPNet

MODELS_CONFIG = {
    'unet': {
        'model_name': 'unet',
        'class': UNET,
        'params': {'in_channels': 3, 'out_channels': 19, 'features': [64, 128, 256, 512]}
    },
    'deeplabv1': {
        'model_name': 'deeplabv1',
        'class': VGG16_LargeFOV,
        'params': {'num_classes': 19}
    },
    'deeplabv3': {
        'model_name': 'deeplabv3',
        'class': DeepLabV3,
        'params': {'num_classes': 19, 'os': 16}
    },
    'deeplabv3plus': {
        'model_name': 'deeplabv3plus',
        'class': DeepLabV3Plus,
        'params': {'num_classes': 19, 'os': 16}
    },
    'segformer': {
        'model_name': 'segformer',
        'class': SegFormer,
        'params': {'backbone_name': 'nvidia/mit-b1', 'num_classes': 19}
    },
    'pspnet': {
        'model_name': 'pspnet',
        'class': PSPNet,
        'params': {'num_classes': 19, 'os': 16, 'use_aux': True}
    }
}

def get_model(model_name, num_classes=19):
    """Get segmentation model by name"""
    model_name = model_name.lower()
    if model_name not in MODELS_CONFIG:
        raise ValueError(f"Unknown model: {model_name}. Supported models: {list(MODELS_CONFIG.keys())}")
    
    config = MODELS_CONFIG[model_name]
    model_class = config['class']
    params = config['params'].copy()
    
    # Allow overriding num_classes if it's in the params
    if 'num_classes' in params:
        params['num_classes'] = num_classes
    elif 'out_channels' in params:
        params['out_channels'] = num_classes
        
    return model_class(**params)
