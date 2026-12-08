# B6 — Benzer meyve türleri arasındaki hatalar

Durum (2026-12-08): analiz güncel koşularla yeniden üretildi. İlk sürüm, eski checkpoint kuralıyla seçilen ve nihai karşılaştırmadan çıkarılan `e1_*` ve `e4_*` koşularına dayanıyordu; o sürüm git geçmişinde duruyor. Bütün sonuçlar validation sonuçlarıdır (1.599 görüntü). Resmî test setindeki sınıf bazlı hatalar ayrı olarak [resmî test sonuçlarında](test_results.md) raporlanır.

## Kaynak ve yöntem

- **Veri kaynağı:** yalnızca kayıtlı validation tahminleri (`results/runs/<koşu>/eval/val/predictions.csv`) kullanıldı. Hiçbir model yeniden çalıştırılmadı, eğitim yapılmadı ve test setine erişilmedi. Validation görüntüleri yalnızca Şekil 14'teki örnekleri çizmek için açıldı.
- **Tutarlılık denetimi:** `python -m fruitcls.error_analysis` her koşu için şunları kontrol eder ve uyuşmazlıkta durur:
  - değerlendirme kendi koşulunda bir validation değerlendirmesi (`split`, `tag`, `cross_condition`) ve renk modu beklenen modla aynı;
  - checkpoint epoch'u, val macro-F1 ve accuracy eğitimdeki en iyi değerlerle aynı ve `results/experiment_log.csv` satırıyla eşleşiyor;
  - hedefler validation split sırasıyla aynı;
  - accuracy ve macro-F1 tahminlerden yeniden üretiliyor;
  - `confusion_matrix.csv` tahminlerle aynı.
- **Koşular (15):**

| Grup | Koşular | Değerlendirme |
|---|---|---|
| Sıfırdan RGB referansları | `e1sel_{baseline,residual}_rgb_ce_s{0,1,2}` (6) | RGB val |
| Sıfırdan gri modeller (E2a) | `e2_{baseline,residual}_gray_ce_s{0,1,2}` (6) | gri val |
| Pretrained gri modeller (E2a) | `e2_{mobilenet_v2,efficientnet_b0,resnet50}_gray_ce_s0` (3) | gri val |

- **Kapsam dışı kalanlar:**
  - **Pretrained RGB referansları** (`e2_*_rgb_ce_s0`): kayıtlı temiz validation tahmin dosyaları yok. Deney günlüğüne göre üçünün de val accuracy'si 1.000000, yani 0 hata.
  - **ColorJitter koşuları** (`e4sel_*`): kayıtlı temiz validation tahminleri yok; yalnızca renk kaydırılmış validation değerlendirmeleri (`eval/val_colorshift`) kayıtlı. Eski sürümdeki ColorJitter örnekleri (Pear Red → Pear Williams vb.) eski kural koşusundan (`e4_residual_rgb_jitter_ce_s0`) geliyordu ve yeni şekillere taşınmadı. ColorJitter sonuçları: [deney günlüğü](experiment_log.md), "E4 — ColorJitter, yeni checkpoint kuralıyla".
  - **E2b** (RGB checkpoint'leri gri val üzerinde): [deney günlüğü](experiment_log.md), "E2b". Bu analiz, aynı renk modunda eğitilip değerlendirilen modelleri karşılaştırır.

## Validation hata sayıları

| Model | Renk | Seed 0 | Seed 1 | Seed 2 | Toplam |
|---|---|---:|---:|---:|---:|
| Baseline CNN | RGB | 0 | 0 | 0 | 0 |
| Baseline CNN | gri | 29 | 17 | 50 | 96 |
| Compact Residual CNN | RGB | 0 | 0 | 0 | 0 |
| Compact Residual CNN | gri | 7 | 37 | 0 | 44 |
| MobileNetV2 | gri | 25 | – | – | 25 |
| EfficientNetB0 | gri | 13 | – | – | 13 |
| ResNet50 | gri | 0 | – | – | 0 |

**RGB referanslarının altı koşusunun hiçbirinde validation hatası yok** (her koşuda 0 / 1.599, accuracy 1.000000). Bu yüzden RGB ile gri modeller arasındaki hata farkı, gri modellerin hatalarından ibaret. Pretrained gri modeller tek seed'e dayanıyor.

## RGB ve gri modellerin hata farkları

Koşu bazında bütün hata yönleri (`reports/error_analysis/validation_confusions.csv`):

| Koşu | Hata | Gerçek → tahmin (görüntü sayısı) |
|---|---:|---|
| `e2_baseline_gray_ce_s0` | 29 | Avocado 1 → Nectarine 1 (22), Mango 1 → Nectarine 1 (5), Lemon 1 → Pear Williams 1 (2) |
| `e2_baseline_gray_ce_s1` | 17 | Mango 1 → Nectarine 1 (17) |
| `e2_baseline_gray_ce_s2` | 50 | Pear Williams 1 → Apple Golden 1 (30), Nectarine 1 → Apple Golden 1 (19), Nectarine 1 → Peach 1 (1) |
| `e2_residual_gray_ce_s0` | 7 | Cherry Rainier 1 → Lemon 1 (5), Lemon 1 → Apple Golden 1 (2) |
| `e2_residual_gray_ce_s1` | 37 | Pear Williams 1 → Apple Golden 1 (37) |
| `e2_residual_gray_ce_s2` | 0 | – |
| `e2_mobilenet_v2_gray_ce_s0` | 25 | Nectarine 1 → Peach 1 (11), Nectarine 1 → Pear Red 1 (9), Lemon 1 → Pear Williams 1 (2), Avocado 1 → Kiwi 1 (1), Cherry Rainier 1 → Grape White 1 (1), Mango 1 → Nectarine 1 (1) |
| `e2_efficientnet_b0_gray_ce_s0` | 13 | Nectarine 1 → Peach 1 (12), Pear Williams 1 → Apple Golden 1 (1) |
| `e2_resnet50_gray_ce_s0` | 0 | – |

- **Yoğunlaşma:** gri modellerdeki hatalar az sayıda yönde toplanıyor. Sıfırdan modellerin 140 hatasının 67'si Pear Williams 1 → Apple Golden 1 yönünde ve bu hataların tamamı iki koşudan geliyor (baseline seed 2: 30, residual seed 1: 37); diğer dört sıfırdan gri koşuda bu yönde hata yok.
- **Seed'e bağlılık:** aynı modelin seed'leri arasında hata yönleri ve sayıları belirgin biçimde değişiyor (ör. residual seed 1'de 37, seed 2'de 0 hata). Avocado 1 ve Mango 1 → Nectarine 1 hataları (44) yalnızca baseline seed 0 ve 1'de görülüyor.
- **Peach 1 ve Nectarine 1:** sıfırdan gri modellerde bu çift neredeyse hiç karışmadı (altı koşu toplamı 1 görüntü, baseline seed 2). MobileNetV2 ve EfficientNetB0'da ise en sık hata Nectarine 1 → Peach 1 (11 ve 12). Pretrained modeller tek seed'e dayandığı için bu farkın genel bir eğilim olduğu söylenemez.
- **Yorum sınırı:** bu gözlemler bu veri seti, bu eğitim reçeteleri ve bu seed'ler içindir. Hataların nedeni ayrıca test edilmedi; istatistiksel anlamlılık testi yapılmadı.

## EDA'da belirlenen zor çiftler

Sayılar "A → B / B → A" biçimindedir. Sıfırdan modellerde üç seed toplamı, pretrained modellerde tek koşudur ([koşu bazında sayılar ve sınıf destekleri](../reports/error_analysis/hard_pairs.csv)).

| A | B | RGB referansları (6 koşu) | Baseline gri | Residual gri | MobileNetV2 gri | EfficientNetB0 gri | ResNet50 gri |
|---|---|---:|---:|---:|---:|---:|---:|
| Peach 1 | Nectarine 1 | 0 / 0 | 0 / 1 | 0 / 0 | 0 / 11 | 0 / 12 | 0 / 0 |
| Lemon 1 | Lemon Meyer 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Apple Golden 1 | Apple Granny Smith 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Apple Golden 1 | Pear Williams 1 | 0 / 0 | 0 / 30 | 0 / 37 | 0 / 0 | 0 / 1 | 0 / 0 |
| Cherry 1 | Plum 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Grape Blue 1 | Plum 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

- EDA'nın gri görüntüler için öngördüğü Golden–Granny Smith, Lemon–Lemon Meyer ve Cherry 1–Plum çiftleri hiçbir koşuda, iki yönde de birbirine karışmadı ([EDA görsel incelemesi](eda_report.md#2-visual-inspection)).
- Golden–Pear Williams çiftinde hatalar tek yönlü: Pear Williams 1 görüntüleri Apple Golden 1 olarak tahmin edildi, tersi görülmedi.

## Şekiller

- [Şekil 12](../reports/figures/12_b6_rgb_reference_family_confusion.png): RGB referansları, aile bazında confusion matrix (altı koşunun tahminleri toplanmış, 6 × 1.599 = 9.594 tahmin). Hata olmadığı için yalnızca köşegen dolu.
- [Şekil 13](../reports/figures/13_b6_gray_family_confusion.png): sıfırdan gri modeller (E2a), aynı biçimde altı koşunun toplamı, 140 hata. Avocado 1 ve Mango 1 altı ailenin hiçbirinde olmadığı için bu sınıflardan gelen 44 hata panellerde görünmez; tablolarda ve CSV dosyalarında yer alır.
- [Şekil 14](../reports/figures/14_b6_validation_errors.png): sıfırdan gri modellerin en sık sekiz hata yönünden birer örnek. Her panelde hata yönünün altı koşudaki toplamı, örneğin alındığı koşu ve dosya adı yazar. Görüntüler modelin gördüğü gibi gri gösterilir. Validation her videodan bitişik bir açı aralığı aldığı için farklı panellerdeki ardışık kareler birbirine çok benzeyebilir (ör. `r_0_100.jpg` ve `r_1_100.jpg`).

Şekil 12 ve 13 elma, armut, kiraz, limon, üzüm ve şeftali/nektarin ailelerini kapsar. Satırlar gerçek sınıfı gösterir; `Other` sütunu aile dışındaki sınıflara yapılan tahminleri toplar. Hücrelerde adet, renk ölçeğinde satır içi oran gösterilir.

## Genelleme

Fruits-360 görüntüleri kontrollü arka plan ve çekim koşullarına sahip. Her sınıf tek bir fiziksel meyveden oluşuyor; validation split'i yakın açıları tamponla ayırsa da aynı meyvenin farklı açılardan görüntülerini içeriyor (`docs/dataset_decisions.md`, D5 ve D7). Bu nedenle buradaki hata sayıları, modellerin farklı fiziksel meyvelerde, doğal arka planlarda veya farklı ışık altında nasıl davranacağını ölçmez.

## Yeniden üretim

```bash
python -m fruitcls.error_analysis
```

Çıktılar:
- `reports/error_analysis/validation_summary.csv`: koşu başına hata sayısı, accuracy ve macro-F1;
- `reports/error_analysis/validation_confusions.csv`: koşu başına sıfırdan farklı bütün hata yönleri;
- `reports/error_analysis/validation_errors.csv`: hatalı her görüntünün dosya yolu, gerçek ve tahmin edilen sınıfı;
- `reports/error_analysis/hard_pairs.csv`: EDA çiftleri için koşu bazında sayılar ve sınıf destekleri;
- `reports/figures/12_b6_rgb_reference_family_confusion.png`, `13_b6_gray_family_confusion.png` ve `14_b6_validation_errors.png`.
