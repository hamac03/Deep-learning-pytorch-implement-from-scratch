import importlib
import os
import json
from pathlib import Path
from configs.base import (
    DATASET_CONFIG,
    TRAINING_CONFIG,
    LOSS_CONFIG,
    AUGMENTATION_CONFIG, 
    INFERENCE_CONFIG,
    VISUALIZATION_CONFIG,
    HARDWARE_CONFIG,
    LOGGING_CONFIG,
    PATHS_CONFIG
)

def get_config(preset=None, model_name='unet', **kwargs):
    """
    Get configuration by merging base config with model-specific config and optional preset.
    
    Args:
        preset (str): Name of a preset in the model-specific config
        model_name (str): Name of the model architecture (unet, deeplabv3plus, etc.)
        **kwargs: Manual overrides for any configuration parameter
    """
    # 1. Start with base configurations
    config = {
        'dataset': DATASET_CONFIG.copy(),
        'training': TRAINING_CONFIG.copy(),
        'loss': LOSS_CONFIG.copy(),
        'augmentation': AUGMENTATION_CONFIG.copy(),
        'inference': INFERENCE_CONFIG.copy(),
        'visualization': VISUALIZATION_CONFIG.copy(),
        'hardware': HARDWARE_CONFIG.copy(),
        'logging': LOGGING_CONFIG.copy(),
        'paths': PATHS_CONFIG.copy(),
    }
    
    # 2. Add model field
    config['model'] = {'model_name': model_name.lower()}
    
    # 3. Load model-specific configuration
    try:
        # Import the model-specific config module
        model_module = importlib.import_module(f"configs.{model_name.lower()}")
        
        # Merge model-specific model config
        model_config = getattr(model_module, 'MODEL_CONFIG', {})
        config['model'].update(model_config)
        
        # Merge model-specific training config (overrides base)
        model_training = getattr(model_module, 'TRAINING_CONFIG', {})
        config['training'].update(model_training)
        
        # 4. Apply preset if specified
        if preset:
            presets = getattr(model_module, 'PRESETS', {})
            if preset in presets:
                preset_config = presets[preset]
                # Presets can modify any section
                for section, settings in preset_config.items():
                    if section in config:
                        config[section].update(settings)
                    else:
                        config[section] = settings
                print(f"Applied preset: {preset}")
            else:
                print(f"Warning: Preset '{preset}' not found in {model_name} config.")
                
    except ImportError:
        print(f"Warning: Configuration for model '{model_name}' not found. Using defaults.")
    except Exception as e:
        print(f"Error loading model config: {e}")

    # 5. Apply manual overrides from kwargs
    # Hierarchy: kwargs > preset > model-specific > base
    for key, value in kwargs.items():
        # Check if key belongs to a specific section
        applied = False
        for section in config:
            if isinstance(config[section], dict) and key in config[section]:
                config[section][key] = value
                applied = True
        
        # If not in any section, add to training as a common override area
        if not applied:
            config['training'][key] = value

    return config

def print_config(config):
    """Pretty print the configuration"""
    print(f"\n{'='*60}")
    print(f"CONFIGURATION: {config['model'].get('model_name', 'UNKNOWN').upper()}")
    print(f"{'='*60}")
    
    for section, settings in config.items():
        print(f"\n{section.upper()}:")
        # Use simple string representation for Path objects
        processed_settings = {}
        for k, v in settings.items():
            if isinstance(v, Path):
                processed_settings[k] = str(v)
            else:
                processed_settings[k] = v
        print(json.dumps(processed_settings, indent=2))
    print(f"\n{'='*60}\n")

if __name__ == "__main__":
    # Test
    conf = get_config(model_name='unet')
    print_config(conf)
