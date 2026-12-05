# Baret Tespit Modeli (YOLO11)

Bu proje, inşaat ve şantiye ortamlarındaki görüntülerde baret (`helmet`) tespiti yapmak amacıyla **Ultralytics YOLO11** kullanılarak geliştirilmiş bir nesne tespiti (**Object Detection**) çalışmasıdır.

## Süreç Özeti

1. **İlk Mini Deneme (`dataset/`):**
   - Süreci ve etiketleme mantığını kavramak için 16 görsel `makesense.ai` üzerinden elle etiketlendi (13 eğitim, 3 doğrulama).
   - 15 epoch sonunda `mAP50 = 0.044` elde edildi; az veriyle modelin genelleme yapamadığı gözlemlendi.
2. **Ana Eğitim (`roboflow_data/` - 392 Görsel):**
   - Roboflow Universe üzerinden alınan 392 görsellik `helmet` veri seti (`284 train`, `66 valid`, `42 test`) kullanıldı: [Veri Seti Kaynağı (Roboflow - CC BY 4.0)](https://universe.roboflow.com/aivleschool-ygpbn/helmet-jc2zj/dataset/1)
   - Önceden eğitilmiş `yolo11n.pt` (Nano) modeli üzerinde **Transfer Learning** uygulanarak CPU'da 20 epoch (`imgsz=416`, `batch=8`) eğitildi.

## Eğitim Sonuçları (20. Epoch)

| Metrik | Değer |
| :--- | :--- |
| **mAP50** | **%94.4** (`0.944`) |
| **mAP50-95** | **%80.8** (`0.808`) |
| **Precision (Kesinlik)** | **%97.1** (`0.971`) |
| **Recall (Duyarlılık)** | **%88.4** (`0.884`) |

- Eğitilmiş en iyi model ağırlığı: `runs/detect/train_roboflow/weights/best.pt`
- Test görselleri çıktıları: `runs/detect/predict_test/`

## Proje Yapısı

- `check_dataset.py` — Veri seti klasörlerini, etiket formatını ve `train`/`val` çakışmasını kontrol eder.
- `train.py` — `yolo11n.pt` modelini `roboflow_data/data.yaml` üzerinde eğitir.
- `predict.py` — Eğitilmiş `best.pt` modelini `test` görselleri üzerinde çalıştırır.
- `requirements.txt` — Gerekli Python paketleri.

## Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python predict.py
```
