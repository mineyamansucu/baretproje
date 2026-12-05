from ultralytics import YOLO

if __name__ == "__main__":
    # 1. Önceden eğitilmiş (Pre-trained) en hafif YOLO11 modelini yükle
    model = YOLO("yolo11n.pt")

    # 2. Transfer Learning ile yeni 392 fotoğraflık Roboflow baret veri seti üzerinde eğit
    model.train(
        data="roboflow_data/data.yaml",  # Yeni veri seti haritamız
        epochs=20,                       # 20 tam tur eğitim
        imgsz=416,                       # CPU hız / detay dengesi
        batch=8,                         # Tek adımda 8 fotoğraf
        cache=True,                      # Fotoğrafları RAM'de tutup disk okumasını hızlandırır
        device="cpu",                    # İşlemci (CPU) üzerinde çalıştır
        workers=0,                       # Windows'ta çoklu işlem (multiprocessing) sorununu önler
        name="train_roboflow",           # Sonuçlar runs/detect/train_roboflow klasörüne kaydedilsin
    )