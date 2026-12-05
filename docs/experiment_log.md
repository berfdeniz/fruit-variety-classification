# Deney günlüğü

## B4 / E1 — Sıfırdan CNN’ler

Duman testi 20 sınıftan dörder örnekle yapıldı. Girdi `(20, 3, 100, 100)`, çıktı `(20, 20)` ve etiketler split dosyasıyla doğrulandı. Altı epoch sonunda eğitim loss’u 2,7347’den 0,9954’e düştü.

Tam koşular 7.609 train ve 1.599 val görüntüsü kullandı. Referans koşul RGB, 100×100, train mean/std, geometrik augmentation açık ve ColorJitter kapalı. Tüm koşuları B yürüttü. Ağırlıklar sıfırdan başlatıldı. AdamW, learning rate 0,001, weight decay 0,0001, batch size 64, cosine scheduler ve en fazla 30 epoch kullanıldı. Val macro-F1 beş epoch boyunca artmadığında eğitim durdu. Resmî test split’i B4’te kullanılmadı.

### Loss seçimi

| Baseline, seed 0 | En iyi val macro-F1 | Val accuracy | En iyi epoch |
|---|---:|---:|---:|
| Standart CE | 1.000000 | 1.000000 | 3 |
| Class-weighted CE | 1.000000 | 1.000000 | 3 |

İki loss aynı en iyi val macro-F1 değerini verdi. Eşitlikte standart CE seçildi. Class-weighted CE ağırlıkları yalnızca train sınıf sayıları üzerinden `N / (20 × n_c)` ile hesaplandı. Weighted sampler kullanılmadı. Seçilen loss ile yapılan seed 0 baseline koşusu E1 tablosuna dahil edildi.

### E1 sonuçları

| Model | Seed | Loss | En iyi val macro-F1 | Val accuracy | En iyi / toplam epoch | Süre (s) | Cihaz | Eğriler |
|---|---:|---|---:|---:|---:|---:|---|---|
| Baseline CNN | 0 | `ce` | 1.000000 | 1.000000 | 3 / 8 | 93.7 | mps | [Eğriler](../results/runs/e1_baseline_rgb_ce_s0/curves.png) |
| Baseline CNN | 0 | `weighted_ce` | 1.000000 | 1.000000 | 3 / 8 | 99.4 | mps | [Eğriler](../results/runs/e1_baseline_rgb_weighted_ce_s0/curves.png) |
| Baseline CNN | 1 | `ce` | 1.000000 | 1.000000 | 1 / 6 | 75.6 | mps | [Eğriler](../results/runs/e1_baseline_rgb_ce_s1/curves.png) |
| Baseline CNN | 2 | `ce` | 1.000000 | 1.000000 | 3 / 8 | 100.1 | mps | [Eğriler](../results/runs/e1_baseline_rgb_ce_s2/curves.png) |
| Compact Residual CNN | 0 | `ce` | 1.000000 | 1.000000 | 4 / 9 | 224.0 | mps | [Eğriler](../results/runs/e1_residual_rgb_ce_s0/curves.png) |
| Compact Residual CNN | 1 | `ce` | 1.000000 | 1.000000 | 3 / 8 | 202.8 | mps | [Eğriler](../results/runs/e1_residual_rgb_ce_s1/curves.png) |
| Compact Residual CNN | 2 | `ce` | 1.000000 | 1.000000 | 7 / 12 | 308.0 | mps | [Eğriler](../results/runs/e1_residual_rgb_ce_s2/curves.png) |

| Model, seçilen loss | Val macro-F1 ortalama ± örnek std | Val accuracy ortalama ± örnek std |
|---|---:|---:|
| baseline | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| residual | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |

Çalıştırma yapılandırmaları, epoch geçmişleri, metrik JSON dosyaları ve eğriler `results/runs/` altında. [Makine tarafından üretilen deney kaydı](../results/experiment_log.csv) bütün koşuların ayarlarını içerir. `best.pt` dosyaları proje kuralı gereği yerelde tutulur.

Yeniden koşmak için ilgili koşunun kayıtlı yapılandırmasını kullanın:

```bash
python -m fruitcls.train --config results/runs/e1_baseline_rgb_ce_s0/config.yaml
```

## B5 / E4 — ColorJitter validation koşuları

B4 referans ayarlarıyla aynı seed, mimari, optimizer, learning rate, batch size, epoch sınırı, early stopping ve CE kullanıldı. Altı yeni koşu B tarafından MPS üzerinde sıfırdan eğitildi. Açık ve kapalı koşu yapılandırmaları seed bazında karşılaştırıldı. Yalnız koşu adı ve `data.color_jitter` değişti.

| Model | Seed | Kapalı val macro-F1 | Açık val macro-F1 | Kapalı val accuracy | Açık val accuracy | Açık en iyi / toplam epoch | Açık süre (s) | Eğriler |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline CNN | 0 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 2 / 7 | 98.5 | [Eğriler](../results/runs/e4_baseline_rgb_jitter_ce_s0/curves.png) |
| Baseline CNN | 1 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 8 / 13 | 176.0 | [Eğriler](../results/runs/e4_baseline_rgb_jitter_ce_s1/curves.png) |
| Baseline CNN | 2 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 7 / 12 | 160.2 | [Eğriler](../results/runs/e4_baseline_rgb_jitter_ce_s2/curves.png) |
| Compact Residual CNN | 0 | 1.000000 | 0.973045 | 1.000000 | 0.971232 | 7 / 12 | 333.7 | [Eğriler](../results/runs/e4_residual_rgb_jitter_ce_s0/curves.png) |
| Compact Residual CNN | 1 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 9 / 14 | 391.6 | [Eğriler](../results/runs/e4_residual_rgb_jitter_ce_s1/curves.png) |
| Compact Residual CNN | 2 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 12 / 17 | 481.7 | [Eğriler](../results/runs/e4_residual_rgb_jitter_ce_s2/curves.png) |

| Model | Kapalı val macro-F1 | Açık val macro-F1 | Kapalı val accuracy | Açık val accuracy |
|---|---:|---:|---:|---:|
| Baseline CNN | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 |
| Compact Residual CNN | 1.000000 ± 0.000000 | 0.991015 ± 0.015562 | 1.000000 ± 0.000000 | 0.990411 ± 0.016609 |

Tablo üç seed için ortalama ve örnek standart sapmasını gösterir. Bunlar temiz validation sonuçlarıdır. EfficientNetB0 koşuları ve nihai test değerlendirmesi için [E4 protokolü ve durum](e4_color_augmentation.md).
