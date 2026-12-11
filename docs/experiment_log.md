# Deney günlüğü

## B4 / E1 — Sıfırdan CNN’ler

> **Eski checkpoint kuralı — nihai karşılaştırmalarda kullanılmaz.** Bu bölümdeki koşular (`e1_*`) eski kuralla seçildi (val macro-F1'in en yüksek olduğu ilk epoch; NLL yok, `history.csv` NLL içermez). Yerlerini yeni kuralla eğitilen `e1sel_*` koşuları aldı: baseline için "E1 loss seçimi — yeni checkpoint kuralıyla tekrar", residual için "E2/E3 RGB referansı" bölümü. Koşu dosyaları kayıt için korunur.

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

> **Eski checkpoint kuralı — nihai karşılaştırmalarda kullanılmaz.** Bu bölümdeki açık (`e4_*`) ve kapalı (`e1_*`) koşular eski kuralla seçildi. E4, yeni kuralla yeniden koşuldu; nihai sonuçlar "E4 — ColorJitter, yeni checkpoint kuralıyla" bölümündedir. Koşu dosyaları kayıt için korunur.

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

## E1 loss seçimi — yeni checkpoint kuralıyla tekrar

Amaç: CE / class-weighted CE kararını onaylanan seçim kuralıyla, üç seed üzerinden yeniden vermek. Koşuları A yürüttü. Baseline CNN, ağırlıklar sıfırdan, AdamW, learning rate 0,001, weight decay 0,0001, batch size 64, cosine scheduler, en fazla 30 epoch, RGB 100×100, train mean/std, geometrik augmentation açık, ColorJitter kapalı. Aynı seed'deki iki koşu arasında yalnızca `train.loss` değişti. Checkpoint: val macro-F1, 0,001 altı farkta sınıf dengeli val NLL, sonra erken epoch. Durdurma: patience 5, `nll_min_delta` 0,001. Resmî test kullanılmadı. Önceki B4 koşuları korunmuştur.

| Seed | Loss | Seçilen / toplam epoch | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Süre (s) | Cihaz | Eğriler |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 0 | `ce` | 10 / 15 | 1.000000 | 1.000000 | 0.004115 | 192.5 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_ce_s0/curves.png) |
| 0 | `weighted_ce` | 10 / 15 | 1.000000 | 1.000000 | 0.004283 | 188.4 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_weighted_ce_s0/curves.png) |
| 1 | `ce` | 17 / 19 | 1.000000 | 1.000000 | 0.002700 | 237.5 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_ce_s1/curves.png) |
| 1 | `weighted_ce` | 13 / 13 | 1.000000 | 1.000000 | 0.005475 | 175.1 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_weighted_ce_s1/curves.png) |
| 2 | `ce` | 12 / 14 | 1.000000 | 1.000000 | 0.004871 | 196.7 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_ce_s2/curves.png) |
| 2 | `weighted_ce` | 19 / 20 | 1.000000 | 1.000000 | 0.002561 | 268.6 | mps | [Eğriler](../results/runs/e1sel_baseline_rgb_weighted_ce_s2/curves.png) |

| Loss | Val macro-F1 ortalama ± örnek std | Sınıf dengeli val NLL ortalama ± örnek std |
|---|---:|---:|
| `ce` | 1.000000 ± 0.000000 | 0.003896 ± 0.001102 |
| `weighted_ce` | 1.000000 ± 0.000000 | 0.004106 ± 0.001465 |

Kural sonucu `ce`. Seed bazında NLL farkı (weighted − CE) +0,000168, +0,002775, −0,002310; fark seed oynamasının içinde kalıyor. İki yöntem mevcut validation setinde ayırt edilebilir bir üstünlük göstermiyor; CE'nin istatistiksel veya pratik olarak üstün olduğu iddia edilmez. CE, önceden belirlenen kural gereği seçildi. Karar ve sınırlılık: `dataset_decisions.md` D3.


## E2/E3 RGB referansı — Compact Residual CNN, yeni checkpoint kuralı

Plan: `docs/e2_e3_plan.md` §2. Koşuları A yürüttü. Compact Residual CNN, ağırlıklar sıfırdan, AdamW, learning rate 0,001, weight decay 0,0001, batch size 64, cosine scheduler, en fazla 30 epoch, standart CE, RGB 100×100, train mean/std, geometrik augmentation açık, ColorJitter kapalı. Checkpoint: val macro-F1, 0,001 altı farkta sınıf dengeli val NLL, sonra erken epoch. Durdurma: patience 5, `nll_min_delta` 0,001. Üç koşunun config'leri yalnızca ad ve seed bakımından farklı. Resmî test kullanılmadı.

| Seed | Seçilen / toplam epoch | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Belirleyici ölçüt | Süre (s) | Cihaz | Eğriler |
|---:|---:|---:|---:|---:|---|---:|---|---|
| 0 | 13 / 13 | 1.000000 | 1.000000 | 0.009846 | NLL (F1 eşit) | 346.9 | mps | [Eğriler](../results/runs/e1sel_residual_rgb_ce_s0/curves.png) |
| 1 | 17 / 19 | 1.000000 | 1.000000 | 0.001813 | NLL (F1 eşit) | 583.0 | mps | [Eğriler](../results/runs/e1sel_residual_rgb_ce_s1/curves.png) |
| 2 | 15 / 20 | 1.000000 | 1.000000 | 0.001991 | NLL (F1 eşit) | 614.4 | mps | [Eğriler](../results/runs/e1sel_residual_rgb_ce_s2/curves.png) |

| Model | Val macro-F1 ortalama ± örnek std | Val accuracy ortalama ± örnek std | Sınıf dengeli val NLL ortalama ± örnek std |
|---|---:|---:|---:|
| Compact Residual CNN | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004550 ± 0.004587 |

Seed 0'da epoch 13 yeni en iyi checkpoint oldu ancak son anlamlı iyileşmeye (epoch 8) göre NLL kazancı 0,000614 ile `nll_min_delta` altında kaldı; patience 5'e ulaştığı için eğitim bu epoch'ta durdu. Bu, onaylanan durdurma kuralının beklenen davranışıdır. Seed 0'ın val eğrisinde epoch 4–5 ve 12'de geçici düşüşler var; bu koşunun NLL'i diğer iki seed'in yaklaşık beş katıdır.

## E2 — Grayscale (sıfırdan modeller)

Plan: `docs/e2_e3_plan.md` §3. Koşuları ve değerlendirmeleri A yürüttü. Ayarlar RGB referanslarıyla aynı (§2); tek fark `data.color`. Resmî test kullanılmadı; bütün sonuçlar validation sonuçlarıdır (1.599 görüntü).

### E2a — Gri eğitim, gri validation

Gri görüntü tek kanala çevrilip üç kanala kopyalandı; normalizasyon gri train görüntülerinden hesaplandı. Her koşu gri val üzerinde seçildi. Config'ler RGB referanslarıyla ad ve `data.color` dışında aynı (baseline RGB referanslarında `stats_condition` anahtarı yok; bu alan sonradan eklendi ve `null` değeri aynı davranışı verir).

| Model | Seed | Seçilen / toplam epoch | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | ΔF1 (gri − RGB) | ΔNLL (gri − RGB) | Süre (s) | Cihaz | Eğriler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Baseline CNN | 0 | 9 / 14 | 0.979001 | 0.981864 | 0.053880 | −0.020999 | +0.049765 | 178.1 | mps | [Eğriler](../results/runs/e2_baseline_gray_ce_s0/curves.png) |
| Baseline CNN | 1 | 11 / 16 | 0.988360 | 0.989368 | 0.042212 | −0.011640 | +0.039511 | 283.4 | mps | [Eğriler](../results/runs/e2_baseline_gray_ce_s1/curves.png) |
| Baseline CNN | 2 | 16 / 21 | 0.966576 | 0.968730 | 0.087658 | −0.033424 | +0.082788 | 353.2 | mps | [Eğriler](../results/runs/e2_baseline_gray_ce_s2/curves.png) |
| Compact Residual CNN | 0 | 16 / 21 | 0.995854 | 0.995622 | 0.027871 | −0.004146 | +0.018025 | 639.9 | mps | [Eğriler](../results/runs/e2_residual_gray_ce_s0/curves.png) |
| Compact Residual CNN | 1 | 12 / 17 | 0.973224 | 0.976861 | 0.061999 | −0.026776 | +0.060185 | 701.8 | mps | [Eğriler](../results/runs/e2_residual_gray_ce_s1/curves.png) |
| Compact Residual CNN | 2 | 15 / 20 | 1.000000 | 1.000000 | 0.023965 | 0.000000 | +0.021973 | 692.6 | mps | [Eğriler](../results/runs/e2_residual_gray_ce_s2/curves.png) |

Farklar aynı model ve aynı seed'in RGB referansına (`e1sel_<model>_rgb_ce_s<seed>`) göredir.

| Model | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Eşleştirilmiş ΔF1 | Eşleştirilmiş ΔNLL |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.977979 ± 0.010928 | 0.979987 ± 0.010446 | 0.061250 ± 0.023603 | −0.022021 ± 0.010928 | +0.057355 ± 0.022614 |
| Compact Residual CNN | 0.989693 ± 0.014412 | 0.990828 ± 0.012292 | 0.037945 ± 0.020923 | −0.010307 ± 0.014412 | +0.033394 ± 0.023286 |

Değerler üç seed ortalaması ± örnek standart sapmadır. Rengin kaldırılması küçük ama ölçülebilir bir kayba yol açtı: F1 baseline'da üç seed'in üçünde, residual'da üçünün ikisinde düştü; NLL altı koşunun hepsinde yükseldi (yaklaşık on kat). Gri koşulda validation ilk kez 1,0'a doymadı.

### E2b — RGB checkpoint'leri gri validation üzerinde

Altı RGB referans checkpoint'i (`e1sel_<model>_rgb_ce_s<seed>`) yeniden eğitilmeden gri val üzerinde değerlendirildi. Normalizasyon modelin eğitim koşuluna sabitlendi (`stats_condition`: RGB, 100 px); değerlendirme metadata'sında `training_condition` RGB, `evaluated_condition` gray, `cross_condition` true. Bu değerlendirmeler eğitim koşusu olmadığı için `results/experiment_log.csv` dosyasına yazılmaz; çıktıları `results/runs/e1sel_*/eval/val_gray/` altındadır. RGB karşılaştırma değeri aynı checkpoint'in `eval/val/` sonucudur (eğitimdeki değerlerle aynı).

| Model | Seed | Checkpoint epoch | Macro-F1 RGB → gri | Accuracy RGB → gri | NLL RGB → gri | ΔF1 | ΔNLL |
|---|---:|---:|---|---|---|---:|---:|
| Baseline CNN | 0 | 10 | 1.000000 → 0.199035 | 1.000000 → 0.314572 | 0.004115 → 3.292320 | −0.800965 | +3.288205 |
| Baseline CNN | 1 | 17 | 1.000000 → 0.178466 | 1.000000 → 0.290807 | 0.002700 → 3.412102 | −0.821534 | +3.409402 |
| Baseline CNN | 2 | 12 | 1.000000 → 0.221155 | 1.000000 → 0.332083 | 0.004871 → 3.575102 | −0.778845 | +3.570231 |
| Compact Residual CNN | 0 | 13 | 1.000000 → 0.143967 | 1.000000 → 0.282051 | 0.009846 → 4.378655 | −0.856033 | +4.368809 |
| Compact Residual CNN | 1 | 17 | 1.000000 → 0.159273 | 1.000000 → 0.273296 | 0.001813 → 4.498414 | −0.840727 | +4.496601 |
| Compact Residual CNN | 2 | 15 | 1.000000 → 0.194199 | 1.000000 → 0.293308 | 0.001991 → 4.233486 | −0.805801 | +4.231495 |

| Model | Gri val macro-F1 | Gri val accuracy | Gri val NLL | ΔF1 | ΔNLL |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.199552 ± 0.021349 | 0.312487 ± 0.020717 | 3.426508 ± 0.141940 | −0.800448 ± 0.021349 | +3.422613 ± 0.141477 |
| Compact Residual CNN | 0.165813 ± 0.025747 | 0.282885 ± 0.010032 | 4.370185 ± 0.132667 | −0.834187 ± 0.025747 | +4.365635 ± 0.132581 |

RGB modeller gri girdide çöktü: macro-F1 0,17–0,20 (rastgele tahmin 0,05). NLL, eşit olasılıklı tahminin değerinden (ln 20 ≈ 3,0) yüksek; modeller yanlış sınıflara yüksek olasılık veriyor. Hatalar birkaç sınıfta toplanıyor: baseline'da Cherry 1, Peach 1, Nectarine 1 ve Mango 1 val görüntülerinin tamamı her seed'de Grape Blue 1 olarak tahmin edildi; residual'da Pear Red 1 görüntülerinin büyük bölümü (üç seed toplamı 306 görüntüden 238'i) Pear Williams 1 olarak tahmin edildi.

**Yorum sınırı:** E2b'deki düşüş yalnızca renk bağımlılığı olarak yorumlanmamalıdır. Bu koşulda iki şey birlikte değişir: (1) görüntüdeki renk bilgisi kaybolur; (2) üç eşit kanallı gri görüntü, kanal başına farklı RGB train mean/std ile normalize edilir. Örneğin ortalama gri piksel (yaklaşık 0,57) normalizasyondan sonra R kanalında yaklaşık −0,22, B kanalında yaklaşık +0,24 değerine kayar; yani model eğitimde hiç görmediği, kanallar arasında sistematik farkı olan bir girdi alır. Protokol kararı gereği normalizasyon modelin eğitim koşulunda tutuldu. Normalizasyon seçiminin etkisini görmek için aşağıdaki tanısal değerlendirme yapıldı; bu değerlendirme renk kaybının etkisini tek başına izole etmez.

### E2b tanısal değerlendirme — gri val, gri train istatistikleriyle

Aynı altı RGB checkpoint'i gri val üzerinde bir kez daha, bu sefer gri train istatistikleriyle (mean 0,568041, std 0,344096; üç kanalda eşit) normalize edilerek değerlendirildi. Bu, `evaluate.py --stats-source evaluated` ile açıkça seçilen tanısal moddur; varsayılan değerlendirme eğitim istatistiklerini kullanmaya devam eder. Metadata: `training_condition` RGB, `evaluated_condition` gray, `cross_condition` true, `normalization.stats_source` evaluated, `normalization.diagnostic` true, `normalization.mean/std` gri istatistikler. Çıktılar `results/runs/e1sel_*/eval/val_gray_graystats/` altında. Eğitim, checkpoint değişikliği ve seçim yapılmadı.

| Model | Seed | Macro-F1 RGB ist. → gri ist. | Accuracy RGB ist. → gri ist. | NLL RGB ist. → gri ist. | ΔF1 | ΔAccuracy | ΔNLL |
|---|---:|---|---|---|---:|---:|---:|
| Baseline CNN | 0 | 0.199035 → 0.114178 | 0.314572 → 0.205128 | 3.292320 → 5.999673 | −0.084858 | −0.109443 | +2.707352 |
| Baseline CNN | 1 | 0.178466 → 0.145253 | 0.290807 → 0.254534 | 3.412102 → 5.944194 | −0.033213 | −0.036273 | +2.532092 |
| Baseline CNN | 2 | 0.221155 → 0.054934 | 0.332083 → 0.139462 | 3.575102 → 6.544022 | −0.166221 | −0.192620 | +2.968919 |
| Compact Residual CNN | 0 | 0.143967 → 0.060415 | 0.282051 → 0.150719 | 4.378655 → 7.349446 | −0.083552 | −0.131332 | +2.970790 |
| Compact Residual CNN | 1 | 0.159273 → 0.122506 | 0.273296 → 0.216385 | 4.498414 → 7.008962 | −0.036767 | −0.056911 | +2.510549 |
| Compact Residual CNN | 2 | 0.194199 → 0.117062 | 0.293308 → 0.220763 | 4.233486 → 7.623601 | −0.077137 | −0.072545 | +3.390115 |

| Model | Gri ist. macro-F1 | Gri ist. accuracy | Gri ist. NLL | ΔF1 | ΔAccuracy | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.104788 ± 0.045886 | 0.199708 ± 0.057727 | 6.162629 ± 0.331458 | −0.094764 ± 0.067055 | −0.112779 ± 0.078227 | +2.736121 ± 0.219830 |
| Compact Residual CNN | 0.099994 ± 0.034385 | 0.195956 ± 0.039237 | 7.327336 ± 0.307915 | −0.065819 ± 0.025363 | −0.086929 ± 0.039240 | +2.957151 ± 0.439942 |

Δ = gri istatistik − RGB istatistik (aynı checkpoint). Değerler üç seed ortalaması ± örnek standart sapmadır.

Yorum (yalnızca normalizasyon seçiminin gri değerlendirmedeki etkisi):

- Normalizasyon seçimi gri değerlendirmenin sonucunu belirgin biçimde değiştiriyor: gri istatistiklerle macro-F1 altı checkpoint'in altısında düştü, NLL altısında yükseldi.
- Gri girdiyi gri istatistiklerle normalize etmek RGB modellerin performansını düzeltmedi. Yani E2b'deki çöküş, RGB istatistiklerinin gri girdiye uygulanmasıyla açıklanamıyor; iki normalizasyonda da macro-F1 0,22'nin altında kalıyor.
- Tahminlerin toplandığı sınıflar normalizasyona göre değişiyor: RGB istatistikleriyle çoğunlukla Grape Blue 1, gri istatistiklerle çoğunlukla Cherry 1, Cherry Rainier 1 ve Kiwi 1 (ör. Grape Blue 1 → Cherry 1, üç seed toplamı baseline 296, residual 438 görüntü). EDA çiftlerinde de durum aynı: Golden, Granny Smith, Lemon, Lemon Meyer ve Plum F1 0; Cherry 1 baseline 0,13, residual 0,40.
- Bu değerlendirme renk kaybının etkisini izole etmez. İki varyantta da RGB modele eğitimde görmediği üç eşit kanallı girdi verilir; hangi normalizasyonun "doğru" olduğu sorusunun tek bir cevabı yoktur. Sonuç yalnızca şunu gösterir: E2b'nin büyüklüğü normalizasyon seçimine duyarlıdır, ancak çöküşün kendisi iki seçimde de vardır.

### Baseline ve Residual karşılaştırması

- E2a'da residual'ın ortalaması daha yüksek (F1 0,990 ve 0,978; NLL 0,038 ve 0,061), ancak seed aralıkları çakışıyor ve yalnızca üç seed var. Residual'ın baseline'dan daha iyi olduğu sonucu çıkarılmaz.
- E2b'de residual ortalama olarak daha fazla düştü (F1 0,166 ve 0,200; NLL 4,37 ve 3,43). Bu fark seed standart sapmalarına göre daha belirgin olsa da yukarıdaki yorum sınırı her iki model için geçerlidir.

### EDA'da öngörülen sınıf çiftleri

EDA gri görüntülerde Golden–Granny Smith, Lemon–Lemon Meyer ve Cherry 1–Plum çiftlerinin karışmasını öngörmüştü. Validation'da bu çiftler hiçbir koşulda birbirine karışmadı (her iki yönde de üç seed toplamı 0).

| Çift | Koşul | Baseline F1 (A / B) | Residual F1 (A / B) |
|---|---|---|---|
| Golden / Granny Smith | RGB → RGB | 1,00 / 1,00 | 1,00 / 1,00 |
| | RGB → gri (E2b) | 0,00 / 0,00 | 0,00 / 0,00 |
| | gri → gri (E2a) | 0,92 / 1,00 | 0,93 / 1,00 |
| Lemon / Lemon Meyer | RGB → RGB | 1,00 / 1,00 | 1,00 / 1,00 |
| | RGB → gri (E2b) | 0,00 / 0,00 | 0,00 / 0,00 |
| | gri → gri (E2a) | 0,995 / 1,00 | 0,985 / 1,00 |
| Cherry 1 / Plum | RGB → RGB | 1,00 / 1,00 | 1,00 / 1,00 |
| | RGB → gri (E2b) | 0,00 / 0,00 | 0,49 / 0,00 |
| | gri → gri (E2a) | 1,00 / 1,00 | 1,00 / 1,00 |

Değerler üç seed ortalamasıdır. E2b'de bu sınıflar sıfıra düşüyor ancak başka sınıflara kaçarak (ör. Lemon Meyer 1 → Grape White 1, Cherry 1 ve Plum 1 → Grape Blue 1). E2a'da Golden'ın F1 düşüşü Granny Smith'ten değil, Pear Williams 1 görüntülerinin Golden olarak tahmin edilmesinden geliyor (üç seed toplamı baseline 30, residual 37 görüntü; Golden'ın precision'ı düşüyor). E2a'daki diğer hatalar: Avocado 1 ve Mango 1 → Nectarine 1, Nectarine 1 → Apple Golden 1 (baseline), Cherry Rainier 1 → Lemon 1 (residual). Örnek bazlı ayrıntı `eval/*/confusion_matrix.csv` ve `predictions.csv` dosyalarındadır (`predictions.csv` satırları `splits/split.csv` içindeki val sırasını izler).

### Seed değişkenliği ve sınırlılıklar

- Üç seed küçük bir örneklemdir; ortalama farklar seed standart sapmasıyla birlikte okunmalıdır. Residual RGB seed 0 referansı erken durdu ve NLL'i diğer seed'lerin yaklaşık beş katıdır (yukarıdaki referans bölümü); bu, residual'ın eşleştirilmiş farklarını etkiler.
- E2a'da seed'ler arası fark belirgin: baseline F1 0,967–0,988, residual 0,973–1,000.
- Checkpoint seçimi ve durdurma gri val üzerinde yapıldı; E2b sonuçları hiçbir seçimde kullanılmadı.
- Her sınıf tek fiziksel meyveden oluşuyor ve arka plan kontrollü; sonuçlar gerçek dünyaya genelleme iddiası taşımaz (D5). Resmî test sonuçları son aşamada bir kez üretilecektir.
- E2b yorumu için yukarıdaki normalizasyon sınırı geçerlidir. Tanısal değerlendirme normalizasyon seçiminin etkisini gösterir; renk kaybını izole etmez.

## E3 — Düşük çözünürlük (sıfırdan modeller)

Plan: `docs/e2_e3_plan.md` §4. Koşuları ve değerlendirmeleri A yürüttü. Ayarlar RGB referanslarıyla aynı (§2); tek fark `data.resolution`. Görüntü PIL `BOX` ile 64 veya 32 px'e küçültülüp bilinear ile 100 px model girişine büyütüldü; mimari ve giriş boyutu değişmedi. Resmî test kullanılmadı; bütün sonuçlar validation sonuçlarıdır (1.599 görüntü). Karşılaştırmalar aynı model ve aynı seed'in RGB 100 px referansıyla (`e1sel_<model>_rgb_ce_s<seed>`, `eval/val/`) eşleştirilir.

Normalizasyon için train istatistikleri ham train görüntülerine yalnızca deterministik küçültme/büyütme uygulanarak, augmentation'dan önce hesaplandı (7.609 görüntü):

| Çözünürlük | Mean (R, G, B) | Std (R, G, B) |
|---|---|---|
| 100 px | 0.639580, 0.549652, 0.474989 | 0.324946, 0.360747, 0.385605 |
| 64 px | 0.639842, 0.549817, 0.475067 | 0.320265, 0.355727, 0.380315 |
| 32 px | 0.641108, 0.551390, 0.476828 | 0.312845, 0.347964, 0.372352 |

Düşük çözünürlükte kanal ortalamaları neredeyse değişmiyor; std 64 px'te yaklaşık %1,4, 32 px'te yaklaşık %3,6 azalıyor.

Değerlendirme klasörleri birbirinden ayrıdır: E3a `e3_*/eval/val/`, E3b ana `e1sel_*/eval/val_res{64,32}/`, E3b tanısal `e1sel_*/eval/val_res{64,32}_resstats/`. Çapraz koşul ve tanısal değerlendirmeler eğitim koşusu olmadığı için `results/experiment_log.csv` dosyasına yazılmadı. Bütün değerlendirmeler her koşunun eğitimde seçilen `best.pt` checkpoint'iyle yapıldı (checkpoint epoch'ları aşağıdaki tablolarda). Tablolar ve figürler `python -m fruitcls.resolution_report` ile mevcut değerlendirme çıktılarından üretildi: `reports/error_analysis/e3_*.csv`, [Şekil 15](../reports/figures/15_e3_resolution_metrics.png), [Şekil 16](../reports/figures/16_e3_per_class_f1_32px.png).

### E3a — Düşük çözünürlükte eğitim ve validation

Her koşu kendi çözünürlüğündeki val üzerinde seçildi ve kendi çözünürlüğünün train istatistikleriyle normalize edildi. Config'ler RGB referanslarıyla ad ve `data.resolution` dışında aynı. Bütün koşularda birden fazla epoch val macro-F1 = 1,0'a ulaştı; seçimi sınıf dengeli val NLL belirledi.

| Model | Çözünürlük | Seed | Seçilen / toplam epoch | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | ΔNLL (E3a − 100 px) | Süre (s) | Cihaz | Eğriler |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Baseline CNN | 64 | 0 | 17 / 22 | 1.000000 | 1.000000 | 0.003713 | −0.000402 | 296.2 | mps | [Eğriler](../results/runs/e3_baseline_res64_ce_s0/curves.png) |
| Baseline CNN | 64 | 1 | 24 / 24 | 1.000000 | 1.000000 | 0.002829 | +0.000128 | 346.4 | mps | [Eğriler](../results/runs/e3_baseline_res64_ce_s1/curves.png) |
| Baseline CNN | 64 | 2 | 17 / 20 | 1.000000 | 1.000000 | 0.002305 | −0.002566 | 307.6 | mps | [Eğriler](../results/runs/e3_baseline_res64_ce_s2/curves.png) |
| Baseline CNN | 32 | 0 | 10 / 15 | 1.000000 | 1.000000 | 0.009610 | +0.005495 | 194.7 | mps | [Eğriler](../results/runs/e3_baseline_res32_ce_s0/curves.png) |
| Baseline CNN | 32 | 1 | 17 / 19 | 1.000000 | 1.000000 | 0.005848 | +0.003148 | 507.0 | mps | [Eğriler](../results/runs/e3_baseline_res32_ce_s1/curves.png) |
| Baseline CNN | 32 | 2 | 17 / 20 | 1.000000 | 1.000000 | 0.003970 | −0.000901 | 306.6 | mps | [Eğriler](../results/runs/e3_baseline_res32_ce_s2/curves.png) |
| Compact Residual CNN | 64 | 0 | 10 / 14 | 1.000000 | 1.000000 | 0.020172 | +0.010326 | 405.1 | mps | [Eğriler](../results/runs/e3_residual_res64_ce_s0/curves.png) |
| Compact Residual CNN | 64 | 1 | 17 / 22 | 1.000000 | 1.000000 | 0.002691 | +0.000878 | 673.8 | mps | [Eğriler](../results/runs/e3_residual_res64_ce_s1/curves.png) |
| Compact Residual CNN | 64 | 2 | 3 / 8 | 1.000000 | 1.000000 | 0.032366 | +0.030375 | 282.9 | mps | [Eğriler](../results/runs/e3_residual_res64_ce_s2/curves.png) |
| Compact Residual CNN | 32 | 0 | 26 / 26 | 1.000000 | 1.000000 | 0.008908 | −0.000938 | 800.4 | mps | [Eğriler](../results/runs/e3_residual_res32_ce_s0/curves.png) |
| Compact Residual CNN | 32 | 1 | 17 / 19 | 1.000000 | 1.000000 | 0.002718 | +0.000905 | 637.5 | mps | [Eğriler](../results/runs/e3_residual_res32_ce_s1/curves.png) |
| Compact Residual CNN | 32 | 2 | 15 / 20 | 1.000000 | 1.000000 | 0.003131 | +0.001140 | 706.2 | mps | [Eğriler](../results/runs/e3_residual_res32_ce_s2/curves.png) |

| Model | Çözünürlük | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Eşleştirilmiş ΔNLL (E3a − 100 px) |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 100 (referans) | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003896 ± 0.001102 | — |
| Baseline CNN | 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.002949 ± 0.000712 | −0.000947 ± 0.001427 |
| Baseline CNN | 32 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.006476 ± 0.002872 | +0.002580 ± 0.003236 |
| Compact Residual CNN | 100 (referans) | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004550 ± 0.004587 | — |
| Compact Residual CNN | 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.018410 ± 0.014916 | +0.013860 ± 0.015063 |
| Compact Residual CNN | 32 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004919 ± 0.003461 | +0.000369 ± 0.001138 |

Değerler üç seed ortalaması ± örnek standart sapmadır. Düşük çözünürlükte eğitilip aynı çözünürlükte değerlendirilen bütün modeller validation'da doygun (F1 ve accuracy 1,0). NLL farkları binde birler düzeyinde ve seed değişkenliğiyle aynı büyüklükte; bu koşulda çözünürlüğün etkisi validation'da ölçülemiyor.

**`e3_residual_res64_ce_s2` erken durması.** Koşu 8 epoch sonra durdu ve epoch 3'ü seçti (val NLL 0,032366). Epoch 6'da val macro-F1 geçici olarak 0,851'e düştü (val NLL 0,823); epoch 3'ten sonra NLL `nll_min_delta` (0,001) kadar iyileşmediği için patience 5 doldu. Koşu onaylanan kurala uygundur ve sonuca bakılarak yeniden koşulmadı. Etkisi: residual 64 px NLL ortalaması 0,018410'dur; bu koşu çıkarılsa diğer iki seed'in ortalaması 0,011432 olurdu (seed 0 da 0,020172 ile yüksek). Residual 64 px'in eşleştirilmiş ΔNLL'si (+0,013860) büyük ölçüde bu koşudan (+0,030375) gelir. Bu nedenle residual E3a 64 px NLL ortalaması çözünürlük etkisi olarak yorumlanmamalıdır.

Durma ve seçim kuralı ayrıca şunu gösterir: `e3_baseline_res64_ce_s1` (24 / 24) ve `e3_residual_res32_ce_s0` (26 / 26) son epoch'u seçti, ancak 30 epoch'tan önce durdu. Son epoch'lar NLL'yi biraz düşürdü (yeni en iyi checkpoint), fakat iyileşme `nll_min_delta` altında kaldığı için patience sayacı sıfırlanmadı.

### E3b — 100 px modeller düşük çözünürlüklü validation'da (ana değerlendirme)

Altı RGB referans checkpoint'i yeniden eğitilmeden 64 ve 32 px val üzerinde değerlendirildi. Normalizasyon modelin eğitim koşuluna sabitlendi (100 px RGB train istatistikleri, `stats_source` training). Metadata: `training_condition` 100 px, `evaluated_condition` 64 / 32 px, `cross_condition` true. 100 px karşılaştırma değeri aynı checkpoint'in `eval/val/` sonucudur (macro-F1 ve accuracy her seed'de 1,0; NLL yukarıdaki referans satırları).

| Model | Seed | Checkpoint epoch | Macro-F1 64 / 32 | Accuracy 64 / 32 | NLL 64 / 32 |
|---|---:|---:|---|---|---|
| Baseline CNN | 0 | 10 | 1.000000 / 0.925914 | 1.000000 / 0.946216 | 0.013409 / 0.185005 |
| Baseline CNN | 1 | 17 | 1.000000 / 0.928606 | 1.000000 / 0.951220 | 0.014151 / 0.176205 |
| Baseline CNN | 2 | 12 | 1.000000 / 0.887157 | 1.000000 / 0.919325 | 0.014901 / 0.236441 |
| Compact Residual CNN | 0 | 13 | 0.987723 / 0.950975 | 0.987492 / 0.955597 | 0.034093 / 0.129962 |
| Compact Residual CNN | 1 | 17 | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 0.004762 / 0.022460 |
| Compact Residual CNN | 2 | 15 | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 0.003340 / 0.012428 |

| Model | Çözünürlük | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | ΔF1 (E3b − 100 px) | ΔAccuracy | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.014154 ± 0.000746 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.010258 ± 0.001097 |
| Baseline CNN | 32 | 0.913893 ± 0.023192 | 0.938920 ± 0.017154 | 0.199217 ± 0.032536 | −0.086107 ± 0.023192 | −0.061080 ± 0.017154 | +0.195321 ± 0.031609 |
| Compact Residual CNN | 64 | 0.995908 ± 0.007088 | 0.995831 ± 0.007221 | 0.014065 ± 0.017360 | −0.004092 ± 0.007088 | −0.004169 ± 0.007221 | +0.009515 ± 0.012784 |
| Compact Residual CNN | 32 | 0.983658 ± 0.028305 | 0.985199 ± 0.025636 | 0.054950 ± 0.065156 | −0.016342 ± 0.028305 | −0.014801 ± 0.025636 | +0.050400 ± 0.060592 |

Değerler üç seed ortalaması ± örnek standart sapmadır; farklar aynı checkpoint'in 100 px sonucuna göre seed bazında hesaplandı.

- **64 px:** 100 px'te eğitilen modeller 64 px val'de F1'i büyük ölçüde korudu. Tek düşüş residual seed 0'da (0,988); baseline'da üç seed'de de F1 1,0. NLL altı checkpoint'in altısında yükseldi.
- **32 px:** baseline'da F1 üç seed'in üçünde düştü (0,887–0,929). Residual'da yalnızca seed 0 düştü (0,951); seed 1 ve 2 F1 1,0'da kaldı. NLL altı checkpoint'in altısında yükseldi.
- Residual'ın ortalama düşüşü daha küçük, ancak bu fark tek bir seed'den geliyor ve seed standart sapması ortalama farktan büyük. Residual'ın düşük çözünürlüğe daha dayanıklı olduğu sonucu çıkarılmaz (aşağıdaki sınıf bazlı analiz ve sınırlılıklar).

### E3b tanısal değerlendirme — 64/32 px train istatistikleriyle

Aynı altı checkpoint 64 ve 32 px val üzerinde bir kez daha, bu sefer değerlendirilen çözünürlüğün train istatistikleriyle normalize edilerek değerlendirildi (`evaluate.py --stats-source evaluated`, tanısal mod). Metadata: `normalization.stats_source` evaluated, `normalization.diagnostic` true, `normalization.mean/std` 64 / 32 px istatistikleri. Çıktılar `results/runs/e1sel_*/eval/val_res{64,32}_resstats/` altında. Bu sonuçlar E3b ana sonuçlarının yerine geçmez ve hiçbir seçimde kullanılmadı.

| Model | Seed | Checkpoint epoch | Macro-F1 64 / 32 | Accuracy 64 / 32 | NLL 64 / 32 |
|---|---:|---:|---|---|---|
| Baseline CNN | 0 | 10 | 1.000000 / 0.983712 | 1.000000 / 0.984991 | 0.010774 / 0.122878 |
| Baseline CNN | 1 | 17 | 1.000000 / 0.943413 | 1.000000 / 0.958724 | 0.010609 / 0.123381 |
| Baseline CNN | 2 | 12 | 1.000000 / 0.971757 | 1.000000 / 0.976861 | 0.012296 / 0.172591 |
| Compact Residual CNN | 0 | 13 | 0.982999 / 0.956416 | 0.983114 / 0.959975 | 0.031324 / 0.094631 |
| Compact Residual CNN | 1 | 17 | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 0.003304 / 0.008952 |
| Compact Residual CNN | 2 | 15 | 1.000000 / 1.000000 | 1.000000 / 1.000000 | 0.002724 / 0.006052 |

| Model | Çözünürlük | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | ΔF1 (tanısal − E3b) | ΔAccuracy | ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.011226 ± 0.000930 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.002927 ± 0.000532 |
| Baseline CNN | 32 | 0.966294 ± 0.020697 | 0.973525 ± 0.013447 | 0.139617 ± 0.028558 | +0.052402 ± 0.035208 | +0.034605 ± 0.025275 | −0.059600 ± 0.005932 |
| Compact Residual CNN | 64 | 0.994333 ± 0.009816 | 0.994371 ± 0.009749 | 0.012451 ± 0.016347 | −0.001575 ± 0.002728 | −0.001459 ± 0.002527 | −0.001614 ± 0.001085 |
| Compact Residual CNN | 32 | 0.985472 ± 0.025163 | 0.986658 ± 0.023108 | 0.036545 ± 0.050325 | +0.001814 ± 0.003142 | +0.001459 ± 0.002527 | −0.018405 ± 0.015086 |

Δ = tanısal − E3b ana (aynı checkpoint). Değerler üç seed ortalaması ± örnek standart sapmadır.

- Düşük çözünürlüğün train istatistiklerine geçmek NLL'yi altı checkpoint'in altısında, her iki çözünürlükte düşürdü.
- Baseline 32 px'te F1 üç seed'in üçünde arttı (+0,058, +0,015, +0,085), ancak hiçbir seed'de 1,0'a dönmedi.
- Residual'da F1 değişimi küçük: 64 px seed 0'da düştü (0,988 → 0,983), 32 px seed 0'da arttı (0,951 → 0,956); seed 1 ve 2 değişmedi.
- E2b tanısal değerlendirmenin aksine burada normalizasyon değişikliği performansı düzeltme yönünde etkiliyor; E3b'nin büyüklüğü normalizasyon seçimine duyarlıdır.

### E3a ile E3b karşılaştırması

| Model | Çözünürlük | ΔF1 (E3a − E3b) | ΔNLL (E3a − E3b) | ΔF1 (E3a − E3b tanısal) | ΔNLL (E3a − E3b tanısal) |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 64 | 0.000000 ± 0.000000 | −0.011205 ± 0.001454 | 0.000000 ± 0.000000 | −0.008277 ± 0.001527 |
| Baseline CNN | 32 | +0.086107 ± 0.023192 | −0.192741 ± 0.034499 | +0.033706 ± 0.020697 | −0.133141 ± 0.030801 |
| Compact Residual CNN | 64 | +0.004092 ± 0.007088 | +0.004345 ± 0.022181 | +0.005667 ± 0.009816 | +0.005959 ± 0.021176 |
| Compact Residual CNN | 32 | +0.016342 ± 0.028305 | −0.050031 ± 0.061729 | +0.014528 ± 0.025163 | −0.031626 ± 0.046879 |

Farklar aynı model ve aynı seed çiftleri üzerinden hesaplandı (`e3_<model>_res<r>_ce_s<k>` ↔ `e1sel_<model>_rgb_ce_s<k>`). Accuracy farkları `reports/error_analysis/e3_paired_summary.csv` dosyasındadır.

**Yorum sınırı:** E3a − E3b karşılaştırması aynı çözünürlükte yapılsa da iki taraf farklı normalizasyon kullanır: E3a kendi çözünürlüğünün train istatistiklerini, E3b ana değerlendirmesi 100 px train istatistiklerini. Bu nedenle E3a − E3b farkı tek başına eğitim çözünürlüğünün etkisini göstermez. E3a − E3b tanısal karşılaştırması iki tarafta da aynı çözünürlüğün train istatistiklerini kullanır ve normalizasyon farkını kaldırır; ancak modeller farklı koşullarda eğitildiği için bu da tamamlayıcı, betimsel bir analizdir.

- Baseline 32 px'te E3a − E3b F1 farkının (+0,086) bir bölümü normalizasyondan geliyor: aynı normalizasyon altında fark +0,034'e iniyor. Kalan fark üç seed'in üçünde pozitif (+0,016, +0,057, +0,028).
- Residual'da iki karşılaştırma birbirine yakın (32 px: +0,016 ve +0,015); fark yalnızca seed 0'dan geliyor.
- 64 px'te F1 farkları sıfır veya seed 0'a bağlı; NLL farkları baseline'da E3a lehine, residual'da `e3_residual_res64_ce_s2` erken durması nedeniyle E3b lehine.

### Sınıf bazlı analiz

Validation'da her sınıfın desteği 65–148 görüntüdür (Strawberry 1, Pineapple 1 ve Nectarine 1 için 74). Sayılar `reports/error_analysis/e3_confusions.csv` ve `e3_per_class.csv` dosyalarından, seed 0 / 1 / 2 sırasıyla verilmiştir. E3a koşularında hiçbir sınıfta hata yok. E3b ve tanısal değerlendirmede 64 px'te baseline'da hata yok; residual'da yalnızca seed 0'da Nectarine 1 → Pear Red 1 (E3b 20, tanısal 27) görülüyor.

**Baseline 32 px, E3b ana** ([Şekil 16](../reports/figures/16_e3_per_class_f1_32px.png)):

| Gerçek → tahmin | Seed 0 / 1 / 2 | Görüldüğü seed |
|---|---|---|
| Strawberry 1 → Pear Red 1 | 10 / 36 / 37 | üçü (tutarlı) |
| Strawberry 1 → Banana 1 | 5 / 25 / 16 | üçü (tutarlı) |
| Strawberry 1 → Pear Williams 1 | 8 / 7 / 11 | üçü (tutarlı) |
| Strawberry 1 → Kiwi 1 | 27 / 6 / 0 | iki seed |
| Pineapple 1 → Kiwi 1 | 9 / 0 / 12 | iki seed |
| Pineapple 1 → Banana 1 | 0 / 4 / 6 | iki seed |
| Pineapple 1 → Apple Red Delicious 1 | 0 / 0 / 21 | tek seed |
| Pineapple 1 → Lemon 1 | 0 / 0 / 21 | tek seed |
| Strawberry 1 → Peach 1 | 19 / 0 / 0 | tek seed |
| Strawberry 1 → Cherry Rainier 1 | 0 / 0 / 5 | tek seed |
| Nectarine 1 → Pear Red 1 | 5 / 0 / 0 | tek seed |
| Nectarine 1 → Peach 1 | 3 / 0 / 0 | tek seed |

- **Tutarlı kayıp: Strawberry 1.** Recall 0,068 / 0,000 / 0,068, F1 0,127 / 0,000 / 0,127. Görüntülerin büyük bölümü üç seed'de de Pear Red 1, Banana 1 ve Pear Williams 1 olarak tahmin ediliyor.
- **Seed'e bağlı kayıp: Pineapple 1.** Recall 0,878 / 0,946 / 0,189. Seed 2'deki büyük düşüş (Apple Red Delicious 1 ve Lemon 1'e 21'er görüntü) diğer seed'lerde yok.
- **Tek seed: Nectarine 1** (seed 0, recall 0,892).
- Hatalar yalnızca bu üç sınıfın görüntülerinden geliyor; diğer sınıfların recall'u 1,0. Pear Red 1, Banana 1, Kiwi 1, Pear Williams 1, Peach 1, Apple Red Delicious 1, Lemon 1 ve Cherry Rainier 1'deki F1 düşüşleri, bu sınıflara yanlış atanan görüntülerden (precision kaybı) kaynaklanıyor.
- EDA'da öngörülen benzer çeşit çiftleri (Golden–Granny Smith, Lemon–Lemon Meyer, Cherry 1–Plum, Peach–Nectarine) 32 px'te neredeyse hiç karışmadı; tek istisna seed 0'da Nectarine 1 → Peach 1 (3 görüntü). Hatalar ağırlıklı olarak farklı aileler arasında (Strawberry → armut, muz, kivi).

**Tanısal normalizasyonun etkisi (baseline 32 px):**

- Strawberry 1 F1: 0,127 → 0,870 (seed 0), 0,000 → 0,217 (seed 1), 0,127 → 1,000 (seed 2). Seed 1'de Strawberry 1 → Pear Red 1 (32) ve → Banana 1 (23) hataları sürüyor; iyileşme seed'e bağlı.
- Pineapple 1 F1: seed 2'de 0,318 → 0,667. Apple Red Delicious 1'e giden hatalar 21 → 4'e, Lemon 1'e giden hatalar 21 → 0'a indi; ancak Banana 1'e giden hatalar 6 → 18'e, Kiwi 1'e gidenler 12 → 15'e çıktı.
- Nectarine 1 seed 0'da tamamen düzeldi (8 → 0 hata).
- Tanısal normalizasyon tek bir sınıfta tutarlı bir iyileşme sağlamadı; hatalar azaldı ama bazı karışıklıklar başka sınıflara kaydı.

**Residual 32 px:** Seed 1 ve 2'de hiçbir sınıfta hata yok. Seed 0'da Nectarine 1 → Pear Red 1 (E3b 37, tanısal 37) ve Strawberry 1 → Kiwi 1 (E3b 34, tanısal 27). Residual'daki bütün E3b hataları seed 0'dan geliyor. Bu checkpoint, RGB referanslar içinde erken duran ve NLL'i diğer residual seed'lerin yaklaşık beş katı olan koşudur (yukarıdaki referans bölümü). Üç seed ile mimari etkisi seed etkisinden ayrılamaz; residual'ın daha dayanıklı olduğu sonucu çıkarılmaz.

### Seed değişkenliği ve sınırlılıklar

- Üç seed istatistiksel anlamlılık iddiası için yeterli değildir; ortalama farklar seed standart sapmasıyla birlikte, betimsel olarak okunmalıdır. MPS'te aynı seed bit düzeyinde aynı sonucu garanti etmez.
- E3a validation'da doygun (F1 ve accuracy 1,0). Farklar yalnızca NLL'de ve çapraz koşul değerlendirmelerinde görülebiliyor.
- `e3_residual_res64_ce_s2` erken durdu (epoch 3 seçildi) ve residual E3a 64 px NLL ortalamasını yükseltiyor (yukarıda). Residual RGB seed 0 referansı da erken durmuştu; residual'ın E3b sonuçlarındaki bütün kayıplar bu checkpoint'ten geliyor.
- E3a − E3b farkı normalizasyon farkı nedeniyle tek başına çözünürlük etkisini göstermez; E3a − E3b tanısal karşılaştırması tamamlayıcı ve betimseldir.
- Validation seti, her sınıf için train'deki aynı fiziksel meyvenin (Lemon 1'de iki limon) başka açılardan çekilmiş görüntülerinden oluşur (D5, D6). Sonuçlar yeni meyvelere veya gerçek dünya görüntülerine genelleme iddiası taşımaz; arka plan ve ışık kontrollüdür.
- Düşük çözünürlük yapay olarak (BOX küçültme, bilinear büyütme) üretildi; gerçek düşük çözünürlüklü kameraların bozulmalarını (gürültü, sıkıştırma, bulanıklık) temsil etmez. Geometrik augmentation büyütülmüş 100 px görüntüye uygulandığı için düşük çözünürlüklü koşullar ek bir interpolasyon yumuşatması alır.
- Resmî test setinde değerlendirme yapılmadı. Test sonuçları bütün modeller sabitlendikten sonra her checkpoint için bir kez üretilecektir.

## E4 — ColorJitter, yeni checkpoint kuralıyla

Protokol: `docs/e4_color_augmentation.md`. Eski E4 koşuları eski kuralla seçildiği ve yeni kurala göre yeniden seçilemediği için (`history.csv` NLL içermiyor, yalnızca seçilen checkpoint saklanmış) ColorJitter açık koşular yeni kuralla yeniden eğitildi. Koşuları B adına (`run_by: B`) A yürüttü. Kapalı koşul, yeni kuralla eğitilmiş mevcut RGB referanslarıdır (`e1sel_<model>_rgb_ce_s<seed>`). Açık koşular (`e4sel_<model>_rgb_jitter_ce_s<seed>`) referanslarla ad, `run_by` ve `data.color_jitter: true` dışında aynı config'i kullanır: Baseline CNN ve Compact Residual CNN, ağırlıklar sıfırdan, AdamW, learning rate 0,001, weight decay 0,0001, batch size 64, cosine scheduler, en fazla 30 epoch, standart CE, RGB 100×100, 100 px RGB train mean/std, geometrik augmentation açık. ColorJitter (parlaklık, kontrast, doygunluk 0,3; hue 0,05) yalnızca train'de uygulanır. Checkpoint: val macro-F1, 0,001 altı farkta sınıf dengeli val NLL, sonra erken epoch. Durdurma: patience 5, `nll_min_delta` 0,001. Resmî test kullanılmadı; bütün sonuçlar validation sonuçlarıdır (1.599 görüntü).

Renk kaydırılmış validation: 12 checkpoint (6 açık, 6 kapalı) yeniden eğitilmeden `--set data.color_shift=e4 --tag colorshift` ile değerlendirildi (`eval/val_colorshift/`). Kaydırma her görüntüye aynı parametrelerle, normalizasyondan önce uygulanır: parlaklık × 0,803125, doygunluk × 0,703752, hue +0,113751 tur. Normalizasyon iki koşulda da aynı 100 px RGB train istatistikleriyle yapılır (ColorJitter ve renk kaydırma istatistik hesabına girmez); bu yüzden E2b/E3b'deki normalizasyon karışıklığı burada yoktur ve tanısal değerlendirme yapılmadı. Bu değerlendirmeler seçimde kullanılmadı ve eğitim koşusu olmadıkları için `results/experiment_log.csv` dosyasına yazılmadı. Temiz val değerleri seçilen checkpoint'in eğitimdeki validation sonucudur (kapalı koşulda aynı checkpoint'in `eval/val/` sonucuyla aynı). Tablolar ve figürler `python -m fruitcls.color_shift_report` ile üretildi: `reports/error_analysis/e4_*.csv`, [Şekil 17](../reports/figures/17_e4_colorshift_metrics.png), [Şekil 18](../reports/figures/18_e4_per_class_f1_colorshift.png).

### ColorJitter açık koşular (eğitim)

| Model | Seed | Seçilen / toplam epoch | Temiz val macro-F1 | Temiz val accuracy | Sınıf dengeli val NLL | Süre (s) | Cihaz | Eğriler |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Baseline CNN | 0 | 14 / 18 | 1.000000 | 1.000000 | 0.006776 | 259.3 | mps | [Eğriler](../results/runs/e4sel_baseline_rgb_jitter_ce_s0/curves.png) |
| Baseline CNN | 1 | 18 / 20 | 1.000000 | 1.000000 | 0.009272 | 312.3 | mps | [Eğriler](../results/runs/e4sel_baseline_rgb_jitter_ce_s1/curves.png) |
| Baseline CNN | 2 | 21 / 21 | 1.000000 | 1.000000 | 0.004513 | 325.7 | mps | [Eğriler](../results/runs/e4sel_baseline_rgb_jitter_ce_s2/curves.png) |
| Compact Residual CNN | 0 | 4 / 9 | 0.982846 | 0.981238 | 0.123400 | 274.0 | mps | [Eğriler](../results/runs/e4sel_residual_rgb_jitter_ce_s0/curves.png) |
| Compact Residual CNN | 1 | 25 / 27 | 1.000000 | 1.000000 | 0.004873 | 915.5 | mps | [Eğriler](../results/runs/e4sel_residual_rgb_jitter_ce_s1/curves.png) |
| Compact Residual CNN | 2 | 25 / 30 | 1.000000 | 1.000000 | 0.003426 | 1007.2 | mps | [Eğriler](../results/runs/e4sel_residual_rgb_jitter_ce_s2/curves.png) |

- `e4sel_residual_rgb_jitter_ce_s0` 9 epoch sonra durdu ve temiz val'de 1,0'a ulaşmadı. Epoch 4 (F1 0,982846) seçildi; epoch 7'nin NLL'i daha düşüktü (0,086634), ancak F1'i 0,00127 daha düşük olduğu için (eşitlik toleransı 0,001) iyileşme sayılmadı ve patience 5 doldu. Bu seed'de validation dalgalı seyretti (epoch 1–9 arasında F1 0,851–0,983). Koşu kurala uygundur ve sonuca bakılarak yeniden koşulmadı. Eski kuralla eğitilen `e4_residual_rgb_jitter_ce_s0` da 1,0'a ulaşmayan tek koşuydu (0,973).
- `e4sel_baseline_rgb_jitter_ce_s2` son epoch'u seçti (21 / 21): son epoch'lar NLL'yi biraz düşürdü, fakat `nll_min_delta` altında kaldığı için patience sayacı sıfırlanmadı. `e4sel_residual_rgb_jitter_ce_s2` 30 epoch sınırına kadar koştu.

### Temiz ve renk kaydırılmış validation

| Model | Seed | ColorJitter | Checkpoint epoch | Macro-F1 temiz → kaydırılmış | Accuracy temiz → kaydırılmış | NLL temiz → kaydırılmış |
|---|---:|---|---:|---|---|---|
| Baseline CNN | 0 | kapalı | 10 | 1.000000 → 0.284782 | 1.000000 → 0.358349 | 0.004115 → 4.893804 |
| Baseline CNN | 0 | açık | 14 | 1.000000 → 0.632965 | 1.000000 → 0.657286 | 0.006776 → 0.973866 |
| Baseline CNN | 1 | kapalı | 17 | 1.000000 → 0.221200 | 1.000000 → 0.296435 | 0.002700 → 6.099111 |
| Baseline CNN | 1 | açık | 18 | 1.000000 → 0.649050 | 1.000000 → 0.675422 | 0.009272 → 0.850318 |
| Baseline CNN | 2 | kapalı | 12 | 1.000000 → 0.270802 | 1.000000 → 0.342089 | 0.004871 → 4.942867 |
| Baseline CNN | 2 | açık | 21 | 1.000000 → 0.482653 | 1.000000 → 0.533458 | 0.004513 → 1.285684 |
| Compact Residual CNN | 0 | kapalı | 13 | 1.000000 → 0.133198 | 1.000000 → 0.227017 | 0.009846 → 8.062156 |
| Compact Residual CNN | 0 | açık | 4 | 0.982846 → 0.280482 | 0.981238 → 0.359600 | 0.123400 → 3.290127 |
| Compact Residual CNN | 1 | kapalı | 17 | 1.000000 → 0.080829 | 1.000000 → 0.186992 | 0.001813 → 9.682381 |
| Compact Residual CNN | 1 | açık | 25 | 1.000000 → 0.427340 | 1.000000 → 0.458412 | 0.004873 → 1.721359 |
| Compact Residual CNN | 2 | kapalı | 15 | 1.000000 → 0.113066 | 1.000000 → 0.218261 | 0.001991 → 7.826195 |
| Compact Residual CNN | 2 | açık | 25 | 1.000000 → 0.390582 | 1.000000 → 0.454034 | 0.003426 → 2.182563 |

| Model | ColorJitter | Temiz macro-F1 | Kaydırılmış macro-F1 | Temiz accuracy | Kaydırılmış accuracy | Temiz NLL | Kaydırılmış NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | kapalı | 1.000000 ± 0.000000 | 0.258928 ± 0.033413 | 1.000000 ± 0.000000 | 0.332291 ± 0.032099 | 0.003896 ± 0.001102 | 5.311927 ± 0.682162 |
| Baseline CNN | açık | 1.000000 ± 0.000000 | 0.588223 ± 0.091779 | 1.000000 ± 0.000000 | 0.622055 ± 0.077261 | 0.006853 ± 0.002380 | 1.036623 ± 0.224365 |
| Compact Residual CNN | kapalı | 1.000000 ± 0.000000 | 0.109031 ± 0.026416 | 1.000000 ± 0.000000 | 0.210757 ± 0.021041 | 0.004550 ± 0.004587 | 8.523577 ± 1.010465 |
| Compact Residual CNN | açık | 0.994282 ± 0.009904 | 0.366134 ± 0.076420 | 0.993746 ± 0.010832 | 0.424015 ± 0.055828 | 0.043900 ± 0.068853 | 2.398016 ± 0.806271 |

Eşleştirilmiş farklar (aynı model, aynı seed; ortalama ± örnek std):

| Model | Karşılaştırma | ΔF1 | ΔAccuracy | ΔNLL |
|---|---|---:|---:|---:|
| Baseline CNN | açık − kapalı, temiz val | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.002958 ± 0.003474 |
| Baseline CNN | açık − kapalı, kaydırılmış val | +0.329295 ± 0.109231 | +0.289764 ± 0.094144 | −4.275304 ± 0.853241 |
| Baseline CNN | kaydırılmış − temiz, kapalı | −0.741072 ± 0.033413 | −0.667709 ± 0.032099 | +5.308032 ± 0.683183 |
| Baseline CNN | kaydırılmış − temiz, açık | −0.411777 ± 0.091779 | −0.377945 ± 0.077261 | +1.029769 ± 0.226658 |
| Compact Residual CNN | açık − kapalı, temiz val | −0.005718 ± 0.009904 | −0.006254 ± 0.010832 | +0.039349 ± 0.064268 |
| Compact Residual CNN | açık − kapalı, kaydırılmış val | +0.257103 ± 0.101170 | +0.213258 ± 0.072105 | −6.125561 ± 1.648214 |
| Compact Residual CNN | kaydırılmış − temiz, kapalı | −0.890969 ± 0.026416 | −0.789243 ± 0.021041 | +8.519027 ± 1.012369 |
| Compact Residual CNN | kaydırılmış − temiz, açık | −0.628148 ± 0.066850 | −0.569731 ± 0.045006 | +2.354117 ± 0.740785 |

- **Temiz val:** ColorJitter temiz validation'ı değiştirmedi (baseline'da üç seed'de, residual'da seed 1 ve 2'de F1 1,0). Residual'daki küçük düşüş ve NLL artışı yalnızca erken duran seed 0'dan geliyor.
- **Kaydırılmış val, ColorJitter kapalı:** iki model de çöktü (baseline F1 0,221–0,285, residual 0,081–0,133; rastgele tahmin 0,05). NLL, eşit olasılıklı tahminin değerinin (ln 20 ≈ 3,0) çok üstünde; modeller yanlış sınıflara yüksek olasılık veriyor.
- **Kaydırılmış val, ColorJitter açık:** F1 altı seed çiftinin altısında arttı (baseline +0,212 ile +0,428, residual +0,147 ile +0,347 arası) ve NLL altısında düştü. Ancak hiçbir model temiz performansa yaklaşmadı (baseline F1 0,483–0,649, residual 0,280–0,427).
- **Kaydırmanın augmentation aralığına göre konumu:** kaydırmanın parlaklık (× 0,803) ve doygunluk (× 0,704) çarpanları ColorJitter'ın eğitimde örneklediği aralıkta (0,7–1,3) kalıyor; doygunluk aralığın alt ucunda. Hue kaydırması (+0,114 tur) ise ColorJitter'ın hue aralığının (±0,05 tur) dışında. Kalan kaybın bir bölümü bu hue farkıyla ilişkili olabilir; bu deney bunu ayrıca test etmez.
- **Baseline ve residual:** bu üç seed'de baseline kaydırılmış val'de her iki koşulda daha yüksek F1 verdi ve seed aralıkları çakışmıyor (açık: 0,483–0,649 ve 0,280–0,427). Yalnızca üç seed ve tek bir sabit kaydırma olduğu için baseline'ın renk değişimine genel olarak daha dayanıklı olduğu iddia edilmez.

### Sınıf bazlı analiz (kaydırılmış val)

Sayılar `reports/error_analysis/e4_confusions.csv` ve `e4_per_class.csv` dosyalarından, seed 0 / 1 / 2 sırasıyla verilmiştir ([Şekil 18](../reports/figures/18_e4_per_class_f1_colorshift.png)).

- **ColorJitter kapalı — sistematik yeniden etiketleme:** birçok sınıfın val görüntülerinin tamamı veya neredeyse tamamı her iki modelde ve üç seed'de tek bir sınıfa gidiyor: Apple Granny Smith 1 → Mango 1 (74 / 74 / 74), Lemon Meyer 1 → Apple Granny Smith 1 (74 / 74 / 74), Grape White 1 → Mango 1 (74 / 74 / 74), Peach 1 → Apple Granny Smith 1 (74 / 74 / 74), Apple Golden 1 → Mango 1 (73 / 73 / 73), Kiwi 1 → Mango 1 (70 / 70 / 70). Baseline'da ayrıca Cherry Rainier 1 → Grape White 1 (74 / 74 / 72) ve Pear Red 1 → Apple Granny Smith 1 (102 / 35 / 96). Kaydırma, sınıfları renk bakımından başka bir sınıfa benzetiyor; modeller bu sınıfları büyük ölçüde renkle ayırıyor.
- **ColorJitter açık — en çok kazanan sınıflar:** baseline'da Plum 1 (ortalama F1 0,02 → 0,93), Banana 1 (0,21 → 1,00), Pear Red 1 ve Peach 1 (0,00 → 0,65); residual'da Banana 1 (0,00 → 0,87), Pineapple 1 (0,19 → 0,97), Apple Red Delicious 1 (0,00 → 0,74), Plum 1 (0,00 → 0,72).
- **ColorJitter açıkken de süren tutarlı hatalar:** Apple Granny Smith 1 → Mango 1 iki modelde ve üç seed'de değişmedi (74 / 74 / 74; F1 0). Lemon Meyer 1'in F1'i iki modelde de 0 kaldı (baseline'da çoğunlukla Apple Golden 1'e: 40 / 47 / 35). Baseline'da Cherry Rainier 1 → Grape White 1 (71 / 62 / 55) ve Nectarine 1 → Apple Golden 1 (37 / 37 / 37); residual'da Lemon 1 → Apple Granny Smith 1 (72 / 72 / 72), Pear Red 1 → Pear Williams 1 (67 / 62 / 68) ve Peach 1 → Apple Granny Smith 1 (57 / 57 / 74).
- **ColorJitter her sınıfta yardımcı olmadı:** residual'da Pear Williams 1'in ortalama F1'i 0,20'den 0,02'ye düştü; Nectarine 1 (0) ve Cherry 1 (0,27) değişmedi, Apple Golden 1 0'dan 0,004'e çıktı (yalnızca seed 1'de 0,013). Baseline'da Apple Granny Smith 1 ve Lemon Meyer 1 iki koşulda da 0.
- EDA'da öngörülen benzer çeşit çiftleri (Golden–Granny Smith, Lemon–Lemon Meyer, Peach–Nectarine) kaydırılmış val'de etkileniyor, ancak hatalar çoğunlukla çift içinde değil, başka ailelere (ör. Mango 1, Grape White 1) gidiyor.

### Seed değişkenliği ve sınırlılıklar

- Üç seed istatistiksel anlamlılık iddiası için yeterli değildir; farklar seed standart sapmasıyla birlikte, betimsel olarak okunmalıdır. MPS'te aynı seed bit düzeyinde aynı sonucu garanti etmez.
- Temiz val doygun (F1 1,0); ColorJitter'ın etkisi yalnızca kaydırılmış val'de görülebiliyor.
- Renk kaydırma tek ve sabit bir dönüşümdür (her görüntüye aynı parametreler). Sonuçlar bu kaydırmaya karşı dayanıklılığı ölçer; başka ışık, kamera veya renk değişimlerine genellenemez. Hue kaydırması ColorJitter'ın eğitim aralığının dışındadır.
- `e4sel_residual_rgb_jitter_ce_s0` erken durdu (epoch 4) ve residual açık koşulunun temiz val ortalamasını düşürüyor, NLL ortalamasını yükseltiyor. Residual RGB seed 0 referansı da erken durmuştu.
- Validation seti, her sınıf için train'deki aynı fiziksel meyvenin (Lemon 1'de iki limon) başka açılardan çekilmiş görüntülerinden oluşur (D5, D6); arka plan ve ışık kontrollüdür. Sonuçlar gerçek dünya görüntülerine genelleme iddiası taşımaz.
- Eski kuralla seçilen `e1_*` ve `e4_*` koşuları bu karşılaştırmaya girmez; dosyaları kayıt için korunur.
- Resmî test setinde değerlendirme yapılmadı. Temiz ve renk kaydırılmış test sonuçları bütün modeller sabitlendikten sonra her checkpoint için bir kez üretilecektir.

## Pretrained modeller — ImageNet transfer öğrenme (E1–E4, seed 0)

Protokol: `docs/pretrained_models.md`. Koşuları ve değerlendirmeleri A yürüttü (`run_by: A`). Üç mimari: MobileNetV2, EfficientNetB0 ve ResNet50, torchvision `IMAGENET1K_V1` ağırlıklarıyla; yalnızca son `Linear` katman 20 sınıflı yeni bir katmanla değiştirildi. İki fazlı eğitim: faz 1 (`frozen`) 3 epoch, yalnızca baş eğitilir, omurga `eval` modunda, AdamW, learning rate 0,001 sabit; faz 2 (`full`) en fazla 15 epoch, bütün model, yeni AdamW, learning rate 0,0001, cosine (`T_max` 15). Ortak ayarlar: weight decay 0,0001, batch size 32, standart CE, seed 0, 224 px giriş (100 px görüntü bilinear ile büyütülür, merkez kırpma yok), ImageNet mean/std, geometrik augmentation açık. Checkpoint: val macro-F1, 0,001 altı farkta sınıf dengeli val NLL, sonra erken epoch; kural iki fazın bütün epoch'larına uygulanır. Durdurma yalnızca faz 2'de: patience 5, `nll_min_delta` 0,001; bir koşu en fazla 18 epoch sürer. Her koşunun config'i aynı mimarinin RGB referansından (`e2_<model>_rgb_ce_s0`) yalnızca ad ve tek bir ayarla ayrılır (`data.color`, `data.resolution` veya `data.color_jitter`); üç RGB referansı yalnızca ad ve `model.builder` bakımından farklıdır. Resmî test kullanılmadı; bütün sonuçlar validation sonuçlarıdır (1.599 görüntü).

Validation değerlendirmeleri (10): E2b için üç RGB referansı gri val üzerinde (`eval/val_gray/`); E3b için `e2_efficientnet_b0_rgb_ce_s0` 64 ve 32 px val üzerinde (`eval/val_res64/`, `eval/val_res32/`); E4 için `e2_efficientnet_b0_rgb_ce_s0` ve `e4sel_efficientnet_b0_rgb_jitter_ce_s0` renk kaydırılmış val üzerinde (`eval/val_colorshift/`, kaydırma E4 bölümündekiyle aynı); üç gri koşunun kendi gri val değerlendirmesi (`eval/val/`; eğitimdeki F1 ve NLL değerlerini üretti). Bütün değerlendirmeler eğitimde seçilen `best.pt` ile ve ImageNet normalizasyonuyla yapıldı. ImageNet normalizasyonu görüntü koşuluna bağlı olmadığı için sıfırdan modellerin E2b/E3b'sindeki normalizasyon karışıklığı burada yoktur ve tanısal değerlendirme yapılmadı. Çapraz koşul değerlendirmeleri seçimde kullanılmadı ve eğitim koşusu olmadıkları için `results/experiment_log.csv` dosyasına yazılmadı. RGB referanslarının, E3a koşularının ve ColorJitter açık koşunun temiz val değerleri eğitimdeki validation sonucudur; bu altı koşuda val macro-F1 ve accuracy tam 1,0 olduğu için sınıf bazlı F1 her sınıfta 1,0'dır ve ayrı bir `eval/val/` değerlendirmesi yapılmadı.

Sıfırdan modellerin değerleri bu günlüğün önceki bölümlerindeki üç seed sonuçlarıdır; aynı kaynak dosyalarından yeniden hesaplandı ve değerler aynı çıktı. Tablolar ve figürler `python -m fruitcls.pretrained_report` ile mevcut çıktılardan üretildi: `reports/error_analysis/pretrained_*.csv`, [Şekil 19](../reports/figures/19_pretrained_e2_grayscale.png), [Şekil 20](../reports/figures/20_pretrained_e3_resolution.png), [Şekil 21](../reports/figures/21_pretrained_e4_colorshift.png), [Şekil 22](../reports/figures/22_pretrained_per_class_f1.png). Script her değerin kaynağını kontrol eder: koşunun eğitim koşulu, değerlendirmenin checkpoint epoch'unun seçilen epoch'a eşitliği, n = 1.599 ve split, değerlendirilen koşul, ImageNet normalizasyonu ve `cross_condition` bayrağı; gri koşuların `eval/val/` sonucu eğitimdeki F1 ve NLL'i üretmeli, `confusion_matrix.csv` de `predictions.csv` ile aynı olmalıdır.

### Eğitim koşuları

| Model | Koşul | Seçilen / toplam epoch | Faz 1 sonu val macro-F1 | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Belirleyici ölçüt | Süre (s) | Medyan epoch süresi, faz 1 / faz 2 (s) | Cihaz | Eğriler |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| MobileNetV2 | RGB | 12 / 14 | 0.971302 | 1.000000 | 1.000000 | 0.000189 | NLL (F1 eşit) | 1381.2 | 36.5 / 114.2 | mps | [Eğriler](../results/runs/e2_mobilenet_v2_rgb_ce_s0/curves.png) |
| EfficientNetB0 | RGB | 12 / 15 | 0.991317 | 1.000000 | 1.000000 | 0.000341 | NLL (F1 eşit) | 2037.6 | 41.2 / 157.6 | mps | [Eğriler](../results/runs/e2_efficientnet_b0_rgb_ce_s0/curves.png) |
| ResNet50 | RGB | 5 / 9 | 0.983395 | 1.000000 | 1.000000 | 0.000167 | NLL (F1 eşit) | 2220.4 | 110.2 / 313.0 | mps | [Eğriler](../results/runs/e2_resnet50_rgb_ce_s0/curves.png) |
| MobileNetV2 | gri (E2a) | 5 / 10 | 0.980349 | 0.983293 | 0.984365 | 0.052119 | NLL (F1 eşit) | 917.0 | 36.3 / 113.7 | mps | [Eğriler](../results/runs/e2_mobilenet_v2_gray_ce_s0/curves.png) |
| EfficientNetB0 | gri (E2a) | 12 / 17 | 0.947741 | 0.991158 | 0.991870 | 0.017883 | F1 | 2428.6 | 43.8 / 165.2 | mps | [Eğriler](../results/runs/e2_efficientnet_b0_gray_ce_s0/curves.png) |
| ResNet50 | gri (E2a) | 14 / 15 | 0.955159 | 1.000000 | 1.000000 | 0.000237 | NLL (F1 eşit) | 4075.1 | 110.2 / 311.0 | mps | [Eğriler](../results/runs/e2_resnet50_gray_ce_s0/curves.png) |
| EfficientNetB0 | 64 px (E3a) | 12 / 13 | 0.986887 | 1.000000 | 1.000000 | 0.000410 | NLL (F1 eşit) | 1750.1 | 43.4 / 161.5 | mps | [Eğriler](../results/runs/e3_efficientnet_b0_res64_ce_s0/curves.png) |
| EfficientNetB0 | 32 px (E3a) | 10 / 15 | 0.969657 | 1.000000 | 1.000000 | 0.003613 | NLL (F1 eşit) | 3280.9 | 57.0 / 189.7 | mps | [Eğriler](../results/runs/e3_efficientnet_b0_res32_ce_s0/curves.png) |
| EfficientNetB0 | RGB + ColorJitter (E4) | 13 / 13 | 0.989137 | 1.000000 | 1.000000 | 0.000306 | NLL (F1 eşit) | 2138.2 | 56.9 / 195.9 | mps | [Eğriler](../results/runs/e4sel_efficientnet_b0_rgb_jitter_ce_s0/curves.png) |

"Belirleyici ölçüt": seçilen epoch'un F1'i ile 0,001'den az farklı başka epoch varsa seçimi NLL belirledi. Süre koşunun toplam eğitim süresidir (`metrics.json`, `train_time_s`).

- Bütün checkpoint'ler faz 2'den geldi. Yalnızca başın eğitildiği faz 1'in sonunda val macro-F1 0,947741–0,991317 aralığındaydı; hiçbir koşu faz 1'de 1,0'a ulaşmadı.
- Dokuz koşunun hepsi 18 epoch sınırından önce durdu. `e4sel_efficientnet_b0_rgb_jitter_ce_s0` son epoch'u (13 / 13), `e3_efficientnet_b0_res64_ce_s0` (12 / 13) ve `e2_resnet50_gray_ce_s0` (14 / 15) sondan bir önceki epoch'u seçti. Bu epoch'lar NLL'yi biraz düşürdü (yeni en iyi checkpoint), fakat iyileşme `nll_min_delta` altında kaldığı için patience sayacı sıfırlanmadı. Sıfırdan koşulardaki aynı durma davranışıdır.
- `e2_mobilenet_v2_gray_ce_s0` epoch 5'i seçti: epoch 10'un F1'i 0,000061 daha yüksek (0,983354) ancak eşitlik toleransı içinde ve NLL'i daha yüksek (0,057560 ve 0,052119). EfficientNetB0 gri koşusunda seçimi F1 tek başına belirledi.
- Maliyet: sıfırdan RGB referanslarının eğitimi 192,5–614,4 s sürdü; pretrained RGB referansları 1.381,2–2.220,4 s. Faz 2 epoch'unun medyan süresi MobileNetV2'de 114 s, EfficientNetB0'da 158–196 s, ResNet50'de 311–313 s.
- **`e3_efficientnet_b0_res32_ce_s0` süre kaydı:** sistem güç günlüğüne (`pmset -g log`) göre bilgisayar bu koşunun faz 1'inde üç kez uyudu: 3 s (`Idle Sleep`), 15 s ve 902 s (`Maintenance Sleep`); toplam yaklaşık 920 s. Koşunun `caffeinate -i` süreci bu sırada çalışıyordu; uyku önleme kaydı koşunun başından sonuna kadar açıktı. Başlangıç (`config.yaml`), bitiş (`metrics.json`) ve epoch sürelerinden kurulan zaman çizelgesine göre uykular sırasıyla epoch 1, 2 ve 3'e düşer; bu epoch'lar 53,77, 57,03 ve 940,68 s sürdü. İşlem askıya alındı ve kaldığı yerden devam etti. Hesaplama etkilenmedi: seçim ve durdurma kuralı `history.csv` üzerinden yeniden oynatıldı ve `best.pt` val değerlerini yeniden üretti. Etkilenen yalnızca süre kayıtlarıdır: koşunun toplam süresi (3.280,9 s) ve faz 1 medyanı (57,03 s, epoch 2) uykuyu içerir ve diğer sürelerle karşılaştırılmamalıdır; faz 2 epoch süreleri etkilenmez. Koşu yeniden yapılmadı. Diğer sekiz koşunun eğitimi boyunca güç günlüğünde uyku kaydı yok ve hiçbir epoch süresi kendi fazının medyanının 1,5 katını aşmadı.

### E1 — Mimari karşılaştırması (RGB referansı)

| Model | Seed sayısı | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | Parametre |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.003896 ± 0.001102 | 243.764 |
| Compact Residual CNN | 3 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004550 ± 0.004587 | 270.740 |
| MobileNetV2 | 1 | 1.000000 | 1.000000 | 0.000189 | 2.249.492 |
| EfficientNetB0 | 1 | 1.000000 | 1.000000 | 0.000341 | 4.033.168 |
| ResNet50 | 1 | 1.000000 | 1.000000 | 0.000167 | 23.549.012 |

Sıfırdan modellerde üç seed ortalaması ± örnek standart sapma, pretrained modellerde tek koşu (seed 0).

- Beş mimarinin hepsi RGB validation'da doygun (F1 ve accuracy 1,0); mimariler arasındaki fark yalnızca NLL'de görülebiliyor.
- Pretrained modellerin NLL'i (0,000167–0,000341) sıfırdan modellerin altı seed'inin hepsinden (0,001813–0,009846) düşük. Bu fark yalnızca ön eğitime veya mimariye bağlanamaz: pretrained koşular 224 px giriş, ImageNet normalizasyonu, iki fazlı eğitim, batch 32 ve en fazla 18 epoch kullandı; sıfırdan koşular 100 px, train istatistikleri, tek faz, batch 64 ve en fazla 30 epoch. Pretrained modellerde tek seed vardır.
- Üç pretrained model arasındaki NLL farkları tek seed'de ve binde birin altında; aralarında sıralama yapılmaz.

### E2a — Gri eğitim, gri validation

| Model | Seed sayısı | Gri val macro-F1 | Gri val accuracy | Gri val NLL | ΔF1 (gri − RGB) | ΔNLL (gri − RGB) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 3 | 0.977979 ± 0.010928 | 0.979987 ± 0.010446 | 0.061250 ± 0.023603 | −0.022021 ± 0.010928 | +0.057355 ± 0.022614 |
| Compact Residual CNN | 3 | 0.989693 ± 0.014412 | 0.990828 ± 0.012292 | 0.037945 ± 0.020923 | −0.010307 ± 0.014412 | +0.033394 ± 0.023286 |
| MobileNetV2 | 1 | 0.983293 | 0.984365 | 0.052119 | −0.016707 | +0.051930 |
| EfficientNetB0 | 1 | 0.991158 | 0.991870 | 0.017883 | −0.008842 | +0.017543 |
| ResNet50 | 1 | 1.000000 | 1.000000 | 0.000237 | 0.000000 | +0.000070 |

Farklar aynı modelin (sıfırdan modellerde aynı seed'in) RGB referansına göredir ([Şekil 19](../reports/figures/19_pretrained_e2_grayscale.png)).

- Gri eğitimde MobileNetV2 ve EfficientNetB0 küçük bir F1 kaybı gösterdi (−0,016707 ve −0,008842); ResNet50 1,0'da kaldı. NLL üç modelde de yükseldi.
- Pretrained değerler sıfırdan modellerin seed aralıklarının içinde (baseline 0,966576–0,988360, residual 0,973224–1,000000). E2a'da pretrained ve sıfırdan modeller arasında bir fark iddia edilmez.
- Hatalar: MobileNetV2'de 25 görüntü (Nectarine 1 → Peach 1 11, Nectarine 1 → Pear Red 1 9, diğerleri 1–2), EfficientNetB0'da 13 (Nectarine 1 → Peach 1 12, Pear Williams 1 → Apple Golden 1 1). ResNet50'de hata yok.

### E2b — RGB checkpoint'leri gri validation üzerinde

| Model | Seed sayısı | Gri val macro-F1 | Gri val accuracy | Gri val NLL | ΔF1 (gri − RGB) | ΔNLL (gri − RGB) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 3 | 0.199552 ± 0.021349 | 0.312487 ± 0.020717 | 3.426508 ± 0.141940 | −0.800448 ± 0.021349 | +3.422613 ± 0.141477 |
| Compact Residual CNN | 3 | 0.165813 ± 0.025747 | 0.282885 ± 0.010032 | 4.370185 ± 0.132667 | −0.834187 ± 0.025747 | +4.365635 ± 0.132581 |
| MobileNetV2 | 1 | 0.463186 | 0.540338 | 3.193123 | −0.536814 | +3.192935 |
| EfficientNetB0 | 1 | 0.498976 | 0.567855 | 1.634142 | −0.501024 | +1.633802 |
| ResNet50 | 1 | 0.477935 | 0.533458 | 2.104463 | −0.522065 | +2.104296 |

- RGB'de eğitilen pretrained modeller gri val'de de büyük kayıp verdi: F1 0,463186–0,498976. NLL MobileNetV2'de (3,193) eşit olasılıklı tahminin değerinin (ln 20 ≈ 3,0) üstünde, EfficientNetB0'da (1,634) ve ResNet50'de (2,104) altında.
- Pretrained modellerin gri val F1'i sıfırdan modellerin altı seed'inin hepsinden yüksek (0,143967–0,221155). Tek seed ve eşit olmayan eğitim koşulları nedeniyle (E1) bu sonuç, ImageNet ön eğitiminin renk kaybına karşı genel olarak daha dayanıklı olduğu biçiminde yorumlanmaz.
- **Yorum sınırı:** pretrained modellerde normalizasyon eğitimde ve değerlendirmede aynıdır (ImageNet mean/std, görüntü koşulundan bağımsız). Sıfırdan modellerin E2b'sindeki "RGB train istatistikleri gri girdiye uygulanıyor" karışıklığı burada yoktur. Model yine de eğitimde görmediği üç eşit kanallı girdiler alır; kayıp yalnızca renk bilgisinin kaybını değil, bu dağılım kaymasını da içerir.

### E3 — Düşük çözünürlük (EfficientNetB0)

Görüntü PIL `BOX` ile 64 veya 32 px'e küçültülüp bilinear ile 224 px model girişine büyütüldü. E3a koşuları kendi çözünürlüklerindeki val üzerinde seçildi; E3b ana değerlendirmesi 100 px RGB referansının checkpoint'idir. Pretrained modelde iki tarafta da aynı ImageNet normalizasyonu kullanıldığı için E3b tanısal değerlendirmesine gerek yoktur.

| Model | Koşul | Val macro-F1 | Val accuracy | Sınıf dengeli val NLL | ΔF1 (− 100 px) | ΔAccuracy | ΔNLL |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | E3a 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.002949 ± 0.000712 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.000947 ± 0.001427 |
| Baseline CNN | E3a 32 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.006476 ± 0.002872 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.002580 ± 0.003236 |
| Baseline CNN | E3b 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.014154 ± 0.000746 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.010258 ± 0.001097 |
| Baseline CNN | E3b 32 | 0.913893 ± 0.023192 | 0.938920 ± 0.017154 | 0.199217 ± 0.032536 | −0.086107 ± 0.023192 | −0.061080 ± 0.017154 | +0.195321 ± 0.031609 |
| Compact Residual CNN | E3a 64 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.018410 ± 0.014916 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.013860 ± 0.015063 |
| Compact Residual CNN | E3a 32 | 1.000000 ± 0.000000 | 1.000000 ± 0.000000 | 0.004919 ± 0.003461 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.000369 ± 0.001138 |
| Compact Residual CNN | E3b 64 | 0.995908 ± 0.007088 | 0.995831 ± 0.007221 | 0.014065 ± 0.017360 | −0.004092 ± 0.007088 | −0.004169 ± 0.007221 | +0.009515 ± 0.012784 |
| Compact Residual CNN | E3b 32 | 0.983658 ± 0.028305 | 0.985199 ± 0.025636 | 0.054950 ± 0.065156 | −0.016342 ± 0.028305 | −0.014801 ± 0.025636 | +0.050400 ± 0.060592 |
| EfficientNetB0 | E3a 64 | 1.000000 | 1.000000 | 0.000410 | 0.000000 | 0.000000 | +0.000069 |
| EfficientNetB0 | E3a 32 | 1.000000 | 1.000000 | 0.003613 | 0.000000 | 0.000000 | +0.003272 |
| EfficientNetB0 | E3b 64 | 1.000000 | 1.000000 | 0.002485 | 0.000000 | 0.000000 | +0.002144 |
| EfficientNetB0 | E3b 32 | 0.828279 | 0.838024 | 0.394079 | −0.171721 | −0.161976 | +0.393739 |

| Model | Çözünürlük | ΔF1 (E3a − E3b) | ΔAccuracy (E3a − E3b) | ΔNLL (E3a − E3b) |
|---|---:|---:|---:|---:|
| Baseline CNN | 64 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | −0.011205 ± 0.001454 |
| Baseline CNN | 32 | +0.086107 ± 0.023192 | +0.061080 ± 0.017154 | −0.192741 ± 0.034499 |
| Compact Residual CNN | 64 | +0.004092 ± 0.007088 | +0.004169 ± 0.007221 | +0.004345 ± 0.022181 |
| Compact Residual CNN | 32 | +0.016342 ± 0.028305 | +0.014801 ± 0.025636 | −0.050031 ± 0.061729 |
| EfficientNetB0 | 64 | 0.000000 | 0.000000 | −0.002075 |
| EfficientNetB0 | 32 | +0.171721 | +0.161976 | −0.390466 |

Sıfırdan modellerde E3b değerleri ana değerlendirmedir (100 px train istatistikleri); E3a − E3b farkları bu nedenle normalizasyon farkını da içerir (E3 bölümündeki yorum sınırı). Grafik: [Şekil 20](../reports/figures/20_pretrained_e3_resolution.png).

- **E3a:** 64 ve 32 px'te eğitilip aynı çözünürlükte değerlendirilen EfficientNetB0 doygun (F1 1,0). NLL 32 px'te 0,003613'e yükseldi (100 px: 0,000341).
- **E3b 64 px:** 100 px EfficientNetB0, 64 px val'de F1 1,0'ı korudu; NLL 0,000341'den 0,002485'e çıktı.
- **E3b 32 px:** F1 0,828279 (ΔF1 −0,171721), NLL 0,394079. Bu değer sıfırdan modellerin altı seed'inin hepsinden düşük (baseline 0,887157–0,928606; residual 0,950975–1,000000). Tek seed ve farklı eğitim koşulları nedeniyle EfficientNetB0'ın düşük çözünürlüğe genel olarak daha duyarlı olduğu iddia edilmez. Pretrained girişte 32 px görüntü yaklaşık 7 kat, sıfırdan modellerde yaklaşık 3 kat büyütülür; bu farkın sonuca etkisi bu deneyde ayrıca test edilmedi.
- **E3a − E3b:** pretrained modelde iki taraf aynı normalizasyonu kullanır. 32 px'te eğitilen model 32 px val'de F1'i +0,171721 artırdı ve NLL'yi 0,390466 düşürdü. İki taraf farklı eğitim koşularıdır ve tek seed vardır; fark betimseldir.

### E4 — ColorJitter (EfficientNetB0)

ColorJitter kapalı koşul `e2_efficientnet_b0_rgb_ce_s0`, açık koşul `e4sel_efficientnet_b0_rgb_jitter_ce_s0`; config'ler yalnızca ad ve `data.color_jitter: true` bakımından farklı. ColorJitter parametreleri (parlaklık, kontrast, doygunluk 0,3; hue 0,05; yalnızca train) ve renk kaydırma (parlaklık × 0,803125, doygunluk × 0,703752, hue +0,113751 tur) sıfırdan modellerin E4 koşullarıyla aynıdır. Sıfırdan E4 koşularını B adına A yürütmüştü (`run_by: B`); EfficientNetB0 koşusu pretrained koşularla birlikte `run_by: A` olarak kaydedildi.

| Model | ColorJitter | Temiz macro-F1 | Kaydırılmış macro-F1 | Temiz accuracy | Kaydırılmış accuracy | Temiz NLL | Kaydırılmış NLL |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | kapalı | 1.000000 ± 0.000000 | 0.258928 ± 0.033413 | 1.000000 ± 0.000000 | 0.332291 ± 0.032099 | 0.003896 ± 0.001102 | 5.311927 ± 0.682162 |
| Baseline CNN | açık | 1.000000 ± 0.000000 | 0.588223 ± 0.091779 | 1.000000 ± 0.000000 | 0.622055 ± 0.077261 | 0.006853 ± 0.002380 | 1.036623 ± 0.224365 |
| Compact Residual CNN | kapalı | 1.000000 ± 0.000000 | 0.109031 ± 0.026416 | 1.000000 ± 0.000000 | 0.210757 ± 0.021041 | 0.004550 ± 0.004587 | 8.523577 ± 1.010465 |
| Compact Residual CNN | açık | 0.994282 ± 0.009904 | 0.366134 ± 0.076420 | 0.993746 ± 0.010832 | 0.424015 ± 0.055828 | 0.043900 ± 0.068853 | 2.398016 ± 0.806271 |
| EfficientNetB0 | kapalı | 1.000000 | 0.599271 | 1.000000 | 0.653533 | 0.000341 | 1.517212 |
| EfficientNetB0 | açık | 1.000000 | 0.911962 | 1.000000 | 0.914947 | 0.000306 | 0.267215 |

| Model | Karşılaştırma | ΔF1 | ΔAccuracy | ΔNLL |
|---|---|---:|---:|---:|
| Baseline CNN | açık − kapalı, temiz val | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 | +0.002958 ± 0.003474 |
| Baseline CNN | açık − kapalı, kaydırılmış val | +0.329295 ± 0.109231 | +0.289764 ± 0.094144 | −4.275304 ± 0.853241 |
| Baseline CNN | kaydırılmış − temiz, kapalı | −0.741072 ± 0.033413 | −0.667709 ± 0.032099 | +5.308032 ± 0.683183 |
| Baseline CNN | kaydırılmış − temiz, açık | −0.411777 ± 0.091779 | −0.377945 ± 0.077261 | +1.029769 ± 0.226658 |
| Compact Residual CNN | açık − kapalı, temiz val | −0.005718 ± 0.009904 | −0.006254 ± 0.010832 | +0.039349 ± 0.064268 |
| Compact Residual CNN | açık − kapalı, kaydırılmış val | +0.257103 ± 0.101170 | +0.213258 ± 0.072105 | −6.125561 ± 1.648214 |
| Compact Residual CNN | kaydırılmış − temiz, kapalı | −0.890969 ± 0.026416 | −0.789243 ± 0.021041 | +8.519027 ± 1.012369 |
| Compact Residual CNN | kaydırılmış − temiz, açık | −0.628148 ± 0.066850 | −0.569731 ± 0.045006 | +2.354117 ± 0.740785 |
| EfficientNetB0 | açık − kapalı, temiz val | 0.000000 | 0.000000 | −0.000034 |
| EfficientNetB0 | açık − kapalı, kaydırılmış val | +0.312691 | +0.261413 | −1.249997 |
| EfficientNetB0 | kaydırılmış − temiz, kapalı | −0.400729 | −0.346467 | +1.516872 |
| EfficientNetB0 | kaydırılmış − temiz, açık | −0.088038 | −0.085053 | +0.266909 |

Grafik: [Şekil 21](../reports/figures/21_pretrained_e4_colorshift.png).

- **Temiz val:** ColorJitter EfficientNetB0'ın temiz val sonucunu değiştirmedi (iki koşulda F1 1,0; NLL farkı −0,000034).
- **Kaydırılmış val, ColorJitter kapalı:** F1 0,599271, NLL 1,517212. Bu değer sıfırdan modellerin kapalı koşuldaki altı seed'inin hepsinden yüksek (baseline 0,221200–0,284782, residual 0,080829–0,133198).
- **Kaydırılmış val, ColorJitter açık:** F1 0,911962 (+0,312691), NLL 0,267215 (−1,249997). Kaydırmanın neden olduğu F1 kaybı −0,400729'dan −0,088038'e indi, ancak temiz performansa ulaşılmadı.
- ColorJitter'ın kaydırılmış val'deki F1 kazancı sıfırdan modellerin ortalama kazançlarıyla aynı büyüklükte (baseline +0,329295 ± 0,109231, residual +0,257103 ± 0,101170). Tek seed olduğu için kazançların büyüklüğü karşılaştırılmaz.
- Kaydırmanın hue bileşeni (+0,114 tur) ColorJitter'ın eğitim aralığının (±0,05 tur) dışındadır (E4 bölümü).

### Sınıf bazlı analiz

Sayılar `reports/error_analysis/pretrained_confusions.csv` ve `pretrained_per_class.csv` dosyalarından alındı ([Şekil 22](../reports/figures/22_pretrained_per_class_f1.png)). Validation'da her sınıfın desteği 65–148 görüntüdür. Hatasız değerlendirmeler: RGB referansları, E3a koşuları, ColorJitter açık koşunun temiz val'i, ResNet50 E2a ve EfficientNetB0 E3b 64 px.

- **E2a (gri → gri):** MobileNetV2 ve EfficientNetB0'daki hataların çoğu Nectarine 1 → Peach 1 (11 ve 12 görüntü). EDA'da Peach 1 – Nectarine 1 renkte ve griye çevrilmiş görüntüde en zor aile içi çift olarak belirlenmişti (`docs/eda_report.md`). Sıfırdan gri modellerde bu karışıklık neredeyse yok (altı koşu toplamı 1 görüntü, baseline seed 2). Tek seed nedeniyle bunun genel bir eğilim olduğu söylenemez. Golden–Granny Smith, Lemon–Lemon Meyer ve Cherry 1–Plum çiftleri hiçbir pretrained gri modelde birbirine karışmadı.
- **E2b (RGB → gri):** üç modelde de tahminler en çok Grape Blue 1'de (MobileNetV2 505, EfficientNetB0 323, ResNet50 453 yanlış atama), ikinci olarak Avocado 1'de (107 / 136 / 147) toplanıyor. Sıfırdan baseline'da da gri val tahminleri Grape Blue 1'de toplanmıştı. Lemon 1, Lemon Meyer 1 ve Nectarine 1 üç modelde de F1 < 0,05; Banana 1 ve Pineapple 1 üç modelde de F1 1,0'da kaldı. Cherry 1'in F1'i 0,967 / 0,993 / 1,000; sıfırdan baseline'da Cherry 1 görüntülerinin tamamı her seed'de Grape Blue 1 olarak tahmin edilmişti.
- **E3b 32 px (EfficientNetB0, 259 hata):** hataların çoğu altı sınıftan geliyor: Pear Red 1 (102 görüntünün 79'u; → Banana 1 49, → Strawberry 1 30), Mango 1 (57; → Apple Granny Smith 1 40, → Grape Blue 1 11), Lemon 1 (39; → Banana 1), Pear Williams 1 (31; → Banana 1), Nectarine 1 (24; → Cherry Rainier 1 22) ve Avocado 1 (14); ayrıca Apple Golden 1, Apple Red Delicious 1 ve Plum 1'de 5'er. Banana 1'e 129 görüntü yanlış atandı (F1 0,534, precision kaybı). Sıfırdan baseline'da 32 px'te tutarlı kayıp Strawberry 1'deydi; EfficientNetB0'da Strawberry 1'in recall'u 1,0 (F1 0,822, precision kaybı). İki model ailesinde düşük çözünürlükte bozulan sınıflar farklı. EDA çiftlerinden Apple Golden 1 → Pear Williams 1 ve Plum 1 → Cherry 1 (5'er görüntü) görüldü; Peach–Nectarine, Lemon–Lemon Meyer ve Golden–Granny Smith karışmadı.
- **E4 kaydırılmış val (EfficientNetB0):** ColorJitter kapalıyken 554 hata; Lemon Meyer 1 (→ Avocado 1 39, → Mango 1 34), Peach 1 (→ Mango 1 74) ve Kiwi 1'in (→ Avocado 1 70) F1'i 0, Nectarine 1'in 0,027. Yanlış atamalar en çok Avocado 1 (193) ve Mango 1'de (188) toplanıyor. ColorJitter açıkken hata 136'ya indi ve yalnızca üç sınıftan geliyor: Cherry Rainier 1 → Grape White 1 (111 görüntünün 74'ü), Kiwi 1 → Avocado 1 (70 görüntünün 37'si) ve Nectarine 1 (25: → Peach 1 13, → Kiwi 1 10, → Grape White 1 2). En çok kazanan sınıflar Lemon Meyer 1 (0 → 1,000), Peach 1 (0 → 0,919), Nectarine 1 (0,027 → 0,797) ve Lemon 1 (0,352 → 1,000). Cherry Rainier 1 → Grape White 1 iki koşulda da sürdü (75 ve 74); sıfırdan baseline'da da aynı karışıklık iki koşulda görülmüştü. Kaydırmanın hue bileşeninin eğitim aralığı dışında olmasıyla ilişkili olabilir; bu deney bunu ayrıca test etmez.

### Sınırlılıklar

- Pretrained modellerde tek seed (0) var; seed varyansı tahmin edilemez ve bütün pretrained karşılaştırmaları betimseldir. MPS'te aynı seed bit düzeyinde aynı sonucu garanti etmez.
- Sıfırdan ve pretrained koşular eşit koşullarda değildir: giriş boyutu (100 ve 224 px), normalizasyon (train istatistikleri ve ImageNet), eğitim reçetesi (tek faz, learning rate 0,001, batch 64, en fazla 30 epoch; iki faz, learning rate 0,001 / 0,0001, batch 32, en fazla 18 epoch). Farklar yalnızca ön eğitime veya mimariye bağlanamaz.
- Temiz validation doygun (RGB, E3a ve E4 temiz: F1 1,0); farklar yalnızca NLL'de ve çapraz koşul değerlendirmelerinde görülebiliyor. E3 ve E4 yalnızca EfficientNetB0 ile yapıldı.
- Çapraz koşullar tek ve yapay dönüşümlerdir (gri, BOX küçültme ve bilinear büyütme, sabit renk kaydırma); gerçek kamera, ışık veya sıkıştırma bozulmalarını temsil etmez. 100 px görüntüyü 224 px'e büyütmek yeni bilgi eklemez.
- Validation seti, her sınıf için train'deki aynı fiziksel meyvenin başka açılardan çekilmiş görüntülerinden oluşur (D5, D6) ve arka plan kontrollüdür. ImageNet ön eğitimi olsa da sonuçlar gerçek dünya görüntülerine genelleme iddiası taşımaz.
- `e3_efficientnet_b0_res32_ce_s0` süre kaydı yaklaşık 15 dakikalık sistem uykusunu içerir (yukarıda).
- Resmî test setinde değerlendirme yapılmadı. Test sonuçları bütün modeller ve checkpoint'ler sabitlendikten sonra her checkpoint için bir kez üretilecektir.


## Transfer learning: ince ayar derinliği (2026-12-11)

Amaç: workflow'un 8. adımındaki "önce omurgayı dondur, sonra seçili son blokları küçük öğrenme oranıyla çöz" önerisini
tam ince ayarla karşılaştırmak. Koşuları A yürüttü (`run_by: A`). Altı koşu (`tl_late_<model>_<renk>_ce_s0`), karşılık
gelen `e2_<model>_<renk>_ce_s0` koşusuyla ad ve `train.finetune: late` dışında aynı config'i kullanır (config'ler
karşılaştırılarak doğrulandı). Faz 1 aynıdır ve iki varyantta da aynı sonuçları verdi. Faz 2'de yalnızca omurganın son
aşaması ve baş eğitilir: MobileNetV2 `features[17:]` (886.080 parametre, omurganın %40'ı), EfficientNetB0
`features[7:]` (1.129.392, %28), ResNet50 `layer4` (14.964.736, %64). Dondurulmuş katmanlar `eval` modunda kalır,
BatchNorm istatistikleri değişmez (otomatik test). Karşılaştırma yalnızca validation'da yapıldı; final modeller
(`e2_*`, tam ince ayar) ve resmî test sonuçları bu deneyden önce sabitlenmişti ve değiştirilmedi.

| Model | Renk | Faz 1 sonu val macro-F1 | NLL | Son aşama: val macro-F1 | NLL | Epoch (seçilen / koşulan) | Tüm ağ: val macro-F1 | NLL | Epoch | Eğitilen parametre (son aşama) | Faz 2 epoch süresi, s (son aşama / tüm ağ, medyan) | Süre (dk, son aşama) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | RGB | 0,9713 | 0,0704 | 0,9959 | 0,0114 | 8 / 12 | 1,0000 | 0,0002 | 12 / 14 | 911.700 | 35,8 / 114,2 | 7,0 |
| MobileNetV2 | gri | 0,9803 | 0,1133 | 0,9942 | 0,0218 | 8 / 13 | 0,9833 | 0,0521 | 5 / 10 | 911.700 | 36,4 / 113,7 | 7,8 |
| EfficientNetB0 | RGB | 0,9913 | 0,0469 | 0,9913 \* | 0,0469 | 3 / 8 | 1,0000 | 0,0003 | 12 / 15 | 1.155.012 | 50,0 / 157,6 | 6,5 |
| EfficientNetB0 | gri | 0,9477 | 0,1722 | 0,9725 | 0,1043 | 10 / 15 | 0,9912 | 0,0179 | 12 / 17 | 1.155.012 | 49,5 / 165,2 | 12,2 |
| ResNet50 | RGB | 0,9834 | 0,0606 | 1,0000 | 0,0001 | 12 / 13 | 1,0000 | 0,0002 | 5 / 9 | 15.005.716 | 129,9 / 313,0 | 26,6 |
| ResNet50 | gri | 0,9552 | 0,1644 | 0,9724 | 0,1227 | 10 / 15 | 1,0000 | 0,0002 | 14 / 15 | 15.005.716 | 135,9 / 311,0 | 32,4 |

\* Faz 2'deki hiçbir epoch faz 1 checkpoint'ini geçemedi; seçilen checkpoint faz 1'den.

- Son aşamayı çözmek, altı koşunun beşinde dondurulmuş omurgaya göre val macro-F1'i artırdı (EfficientNetB0 RGB hariç).
- Tüm ağı çözmek dört koşuda daha yüksek val macro-F1 verdi, ResNet50 RGB'de eşit (1,0000; NLL 0,0001'e karşı 0,0002),
  MobileNetV2 gri'de daha düşük (0,9833'e karşı 0,9942). En büyük fark gri girdide EfficientNetB0 ve ResNet50'de.
- Son aşama eğitimi epoch başına MobileNetV2 ve EfficientNetB0'da yaklaşık 3, ResNet50'de yaklaşık 2,4 kat daha hızlı.
- Tek seed olduğu için farklar kesin değildir; validation'da final modellerdeki tam ince ayar tercihini destekler.
