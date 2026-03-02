import os

# Bước quan trọng nhất: Chỉ định folder cache ngay tại thư mục hiện tại
# trước khi import kagglehub
current_dir = os.getcwd()
os.environ["KAGGLEHUB_CACHE"] = os.path.join(current_dir, ".cache")

import kagglehub
import shutil

def download_and_move():
    # 1. Tải dataset (lúc này nó sẽ tải vào folder .cache bạn vừa set)
    print("Đang tải dataset...")
    downloaded_path = kagglehub.dataset_download("xiaose/cityscapes")
    
    # 2. Folder đích cuối cùng
    dest_path = os.path.join(current_dir, "cityscapes")
    
    # 3. Chuyển dữ liệu
    if not os.path.exists(dest_path):
        print(f"Đang di chuyển dữ liệu từ {downloaded_path} về {dest_path}...")
        shutil.copytree(downloaded_path, dest_path, dirs_exist_ok=True)
        print(f"✅ Thành công! Dataset nằm tại: {dest_path}")
        
        # (Tùy chọn) Xóa folder .cache sau khi đã copy xong để giải phóng bộ nhớ
        # shutil.rmtree(os.path.join(current_dir, ".cache"))
    else:
        print(f"Thư mục {dest_path} đã tồn tại!")

if __name__ == "__main__":
    download_and_move()