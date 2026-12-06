# B6 — Benzer meyve türleri arasındaki hatalar

## RGB validation sonuçları

Baseline ve Compact Residual CNN’in RGB, standart CE ve ColorJitter kapalı B4 koşularındaki üçer checkpoint yeniden değerlendirildi. Her koşu aynı 1.599 validation görüntüsünü kullandı ve altı koşuda da 0 hata görüldü. Aile grafiğinde sayılar altı koşudan gelen tahminleri toplar. Bu nedenle 9.594 tahmin, 1.599 farklı görüntünün altışar değerlendirmesidir.

| İnceleme | Validation görüntüsü | Hata | Accuracy |
|---|---:|---:|---:|
| B4 RGB referans, her bir seed ve model | 1.599 | 0 | %100,00 |
| B5 RGB ColorJitter Residual CNN, seed 0 | 1.599 | 46 | %97,12 |

B4 checkpoint’lerinde hata örneği bulunmadığından yanlış sınıflandırma ızgarası B5’in ColorJitter açık Residual CNN seed 0 koşusundan hazırlandı. Bu tek koşudaki 46 hatanın 41’i **Pear Red → Pear Williams**, 3’ü **Pear Red → Apple Golden**, 2’si **Peach → Nectarine** yönündeydi. Hata ızgarası üç hata yönünden de örnek içerir. Bu sayılar tek bir checkpoint’in davranışını gösterir.

- [B4 referans modelleri için aile bazında confusion matrix](../reports/figures/12_b6_rgb_reference_family_confusion.png)
- [B5 RGB Residual seed 0 için aile bazında confusion matrix](../reports/figures/13_b6_rgb_jitter_family_confusion.png)
- [Yanlış sınıflandırılan görüntüler](../reports/figures/14_b6_validation_errors.png) ve [46 hatanın dosya listesi](../reports/error_analysis/rgb_jitter_errors.csv)

Şekiller elma, armut, kiraz, limon, üzüm ve şeftali/nektarin ailelerini kapsar. Satırlar gerçek sınıfı gösterir. `Other` sütunu başka bir aileye ait tahminleri toplar. Hücrelerde adet, renk ölçeğinde satır içi oran gösterilir.

## EDA’da belirlenen zor çiftler

B4’ün altı RGB koşusunda aşağıdaki çiftlerin her iki yönünde de hata sayısı sıfırdı. B5 örnek koşusunun sonuçları:

| A | B | A → B | B → A |
|---|---|---:|---:|
| Peach 1 | Nectarine 1 | 2 | 0 |
| Lemon 1 | Lemon Meyer 1 | 0 | 0 |
| Apple Golden 1 | Apple Granny Smith 1 | 0 | 0 |
| Apple Golden 1 | Pear Williams 1 | 0 | 0 |
| Cherry 1 | Plum 1 | 0 | 0 |
| Grape Blue 1 | Plum 1 | 0 | 0 |

[Koşu bazında sayılar ve sınıf destekleri](../reports/error_analysis/hard_pairs.csv) · [EDA görsel incelemesi](eda_report.md#2-visual-inspection)

## Genelleme ve E2 bağımlılığı

Fruits-360 görüntüleri kontrollü arka plan ve çekim koşullarına sahip. Validation split’i yakın açıları tamponla ayırsa da aynı meyvenin farklı açılardan görüntülerini içerebiliyor. Bu yüksek validation skorlarının farklı fiziksel örnekler, doğal arka planlar ve farklı ışık altında nasıl değişeceği bu analizden ölçülemez.

Kişi A, E2 grayscale deneyini çalıştırıp aynı validation split’ine ait örnek bazlı tahminleri paylaşır. Tahminler yerine uygun checkpoint ve yapılandırma da paylaşılabilir. Kişi B, bu çıktıları RGB tahminleriyle eşleştirip sınıf çiftlerindeki hata farklarını bu rapora ekler. Resmî test değerlendirmesi proje protokolündeki son aşamada yapılacak.

## Yeniden üretim

```bash
python -m fruitcls.error_analysis \
  --runs results/runs/e1_baseline_rgb_ce_s{0,1,2} results/runs/e1_residual_rgb_ce_s{0,1,2} \
  --example-run results/runs/e4_residual_rgb_jitter_ce_s0
```
