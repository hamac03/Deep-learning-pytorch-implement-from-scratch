import os
from dotenv import load_dotenv
from huggingface_hub import login
from datasets import load_dataset

# Tải các biến môi trường từ file .env
load_dotenv()

# Lấy token từ biến môi trường
hf_token = os.getenv("HF_TOKEN")

if hf_token:
    # Đăng nhập vào Hugging Face
    login(token=hf_token)
    
    # Tải ImageNet-1k sử dụng token đã nạp
    dataset = load_dataset(
        "ILSVRC/imagenet-1k", 
        cache_dir="Dataset", 
        token=hf_token,
        trust_remote_code=True
    )
    print("Dataset đã sẵn sàng!")
else:
    print("Lỗi: Không tìm thấy HF_TOKEN trong file .env")