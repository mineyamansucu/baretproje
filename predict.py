from ultralytics import YOLO

# 1. Yeni eğittiğimiz "train_roboflow" modelinin en iyi ağırlıklarını yükle
model = YOLO("runs/detect/train_roboflow/weights/best.pt")

# 2. Modelin eğitim boyunca hiç görmediği 42 test fotoğrafında tahmin (inference) yap
results = model.predict(
    source="roboflow_data/test/images",  # Sınav fotoğrafları (test seti)
    conf=0.50,                           # En az %50 emin olduğu baretleri çiz
    imgsz=416,                           # Eğitimle aynı görüntü boyutu
    save=True,                           # Sonuçları kaydet
    name="predict_test",                 # runs/detect/predict_test klasörüne kaydolsun
)