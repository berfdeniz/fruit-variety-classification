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
