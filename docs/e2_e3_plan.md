# E2 / E3 deney planı — grayscale ve düşük çözünürlük

Durum: plan onaylandı, koşular başlamadı. Genel tasarım: `docs/project_plan.md` §4. Koşuları A yürütür.

## 1. Ortak ilkeler

- Her deneyde yalnızca bir faktör değişir: E2'de `data.color`, E3'te `data.resolution`.
- Her koşu kendi eğitim koşulundaki **val** üzerinde seçilir (gri eğitilen model gri val ile). Çapraz koşul
  değerlendirmeleri model seçiminde kullanılmaz.
- **Resmî test bu aşamada kullanılmaz.** Bütün modeller sabitlendikten sonra her checkpoint için bir kez `--final`
  ile değerlendirilir. Bu dokümandaki bütün sonuçlar validation sonuçlarıdır.
- Çapraz koşul değerlendirmesinde normalizasyon modelin kendi eğitim istatistikleriyle yapılır; yalnızca görüntü
  koşulu değişir (`docs/interface.md` §5, `data.stats_condition`).
- Seed: sıfırdan modeller 0, 1, 2; pretrained modeller 1 seed (0).
- Mevcut koşular silinmez ve üzerine yazılmaz; aynı isimle eğitim kod tarafından engellenir.

### Sabit parametreler

| Grup | Değer |
|---|---|
| Split | `splits/split.csv` (train 7.609, val 1.599) |
| Modeller | `fruitcls.models.scratch:baseline_cnn`, `fruitcls.models.scratch:compact_residual_cnn` |
| Optimizer | AdamW, lr 0,001, weight decay 0,0001 |
| Batch / epoch | 64 / en fazla 30 |
| Scheduler | cosine |
| Loss | `ce` (D3) |
| Checkpoint seçimi | val macro-F1; fark < 0,001 ise sınıf dengeli val NLL; sonra erken epoch |
| Early stopping | patience 5, `nll_min_delta` 0,001 |
| Veri | `input_size` 100, `normalization: train_stats`, `augment: true`, `color_jitter: false`, `color_shift: none` |
| Cihaz | `device: auto` (MPS), `num_workers` 0 |

Referans koşul: RGB, 100 px. Bütün koşular `configs/experiments/e1_baseline.yaml` veya `e1_residual.yaml` ile ve
`--set` override'larıyla çalıştırılır; birleşmiş config her koşunun `config.yaml` dosyasına yazılır.

## 2. RGB referansları (yeni checkpoint kuralı)

| Koşu | Model | Seed | Durum |
|---|---|---|---|
| `e1sel_baseline_rgb_ce_s{0,1,2}` | Baseline CNN | 0–2 | mevcut (D3) |
| `e1sel_residual_rgb_ce_s{0,1,2}` | Compact Residual CNN | 0–2 | koşulacak |

```bash
for seed in 0 1 2; do
  python -m fruitcls.train --config configs/experiments/e1_residual.yaml \
    --set "name=e1sel_residual_rgb_ce_s${seed}" "seed=${seed}" train.loss=ce run_by=A
done
```

Eski `e1_*` koşuları eski seçim kuralıyla eğitildiği için E2/E3 karşılaştırmalarında referans olarak kullanılmaz.

## 3. E2 — Grayscale

Soru: renk bilgisi kaldırıldığında sınıflandırma, özellikle renge dayanan çiftler, nasıl etkilenir?

Değişken: `data.color = gray`. Görüntü tek kanala çevrilip üç kanala kopyalanır; mimari değişmez. Gri eğitimde
normalizasyon gri train görüntülerinden hesaplanır.

| Karşılaştırma | Eğitim | Değerlendirme | Ölçtüğü |
|---|---|---|---|
| E2a | gray | gray val | renk olmadan öğrenilebilen ayrım |
| E2b | rgb (referans) | gray val, RGB train istatistikleri | RGB modelin renge bağımlılığı |

| Koşu | Model | Seed |
|---|---|---|
| `e2_baseline_gray_ce_s{0,1,2}` | Baseline CNN | 0–2 |
| `e2_residual_gray_ce_s{0,1,2}` | Compact Residual CNN | 0–2 |

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" \
      --set "name=e2_${model}_gray_ce_s${seed}" "seed=${seed}" train.loss=ce run_by=A data.color=gray
  done
done
```

Değerlendirme (eğitim yok):

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    python -m fruitcls.evaluate --run "results/runs/e2_${model}_gray_ce_s${seed}" --split val
    python -m fruitcls.evaluate --run "results/runs/e1sel_${model}_rgb_ce_s${seed}" --split val
    python -m fruitcls.evaluate --run "results/runs/e1sel_${model}_rgb_ce_s${seed}" --split val \
      --set data.color=gray --tag gray
  done
done
```

Pretrained kısım (EfficientNetB0 fabrikasından sonra): MobileNetV2, EfficientNetB0 ve ResNet50 için RGB ve gray,
seed 0, `normalization: imagenet`, `input_size: 224`. İsimler `e2_<model>_{rgb,gray}_ce_s0`.

## 4. E3 — Düşük çözünürlük

Soru: görüntüdeki detay azaldığında performans nasıl düşer?

Değişken: `data.resolution ∈ {64, 32}`. Görüntü PIL `BOX` (area) ile küçültülür, bilinear ile model giriş boyutuna
(100) büyütülür. Mimari ve giriş boyutu sabittir; yalnızca bilgi içeriği azalır. Normalizasyon düşük çözünürlüklü
train görüntülerinden hesaplanır.

| Karşılaştırma | Eğitim | Değerlendirme | Ölçtüğü |
|---|---|---|---|
| E3a | 64 / 32 | aynı çözünürlükte val | düşük çözünürlükte öğrenilebilen ayrım |
| E3b | 100 (referans) | 64 ve 32 val, 100 px train istatistikleri | yüksek çözünürlükte eğitilen modelin dayanıklılığı |

| Koşu | Model | Seed |
|---|---|---|
| `e3_baseline_res64_ce_s{0,1,2}` | Baseline CNN | 0–2 |
| `e3_baseline_res32_ce_s{0,1,2}` | Baseline CNN | 0–2 |
| `e3_residual_res64_ce_s{0,1,2}` | Compact Residual CNN | 0–2 |
| `e3_residual_res32_ce_s{0,1,2}` | Compact Residual CNN | 0–2 |

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    for res in 64 32; do
      python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" \
        --set "name=e3_${model}_res${res}_ce_s${seed}" "seed=${seed}" train.loss=ce run_by=A "data.resolution=${res}"
    done
  done
done
```

Değerlendirme (eğitim yok):

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    for res in 64 32; do
      python -m fruitcls.evaluate --run "results/runs/e3_${model}_res${res}_ce_s${seed}" --split val
      python -m fruitcls.evaluate --run "results/runs/e1sel_${model}_rgb_ce_s${seed}" --split val \
        --set "data.resolution=${res}" --tag "res${res}"
    done
  done
done
```

Pretrained kısım (fabrikadan sonra): EfficientNetB0, `res64` ve `res32`, seed 0, `input_size: 224`. Referans E2'deki
`e2_efficientnet_b0_rgb_ce_s0` koşusudur.

## 5. Metrikler ve raporlama

- Her koşul için val macro-F1, accuracy ve sınıf dengeli val NLL; çapraz koşul değerlendirmeleri (E2b, E3b) dahil
  (`eval/<split>_<tag>/metrics.json`: `balanced_nll`, `training_condition`, `evaluated_condition`,
  `normalization`).
- Sıfırdan modellerde üç seed ortalaması ve örnek standart sapması.
- Seed bazında eşleştirilmiş fark: koşul − RGB 100 px referans (aynı model, aynı seed).
- Sınıf bazında F1 (`per_class.csv`) ve confusion matrix. E2 için özellikle Golden–Granny Smith, Lemon–Lemon Meyer ve
  Cherry 1–Plum; E3 için ilk bozulan sınıflar.
- E3: her model için 100 / 64 / 32 px performans eğrisi; E3a ve E3b ayrı çizgiler.
- B6 için gri modellerin örnek bazlı tahminleri (`eval/val/predictions.csv`).
- Sonuçlar `docs/experiment_log.md` dosyasına, figürler `reports/figures/` altına yazılır.

Beklenen sınırlılık: aynı koşulda eğitilip değerlendirilen modellerde val macro-F1 yine 1,0'a doyabilir. Bu durumda
farklar NLL'de ve çapraz koşul değerlendirmelerinde aranır; doygunluk raporda olduğu gibi belirtilir. Her sınıf tek
fiziksel meyveden oluştuğu için sonuçlar gerçek dünyaya genelleme iddiası taşımaz (D5).

## 6. Sıra ve tahmini maliyet

| Adım | Koşu | Tahmini süre (MPS) |
|---|---:|---|
| Residual RGB referansları | 3 | ~25–30 dk |
| E2 sıfırdan | 6 | ~35–40 dk |
| E3 sıfırdan | 12 | ~70–80 dk |
| Çapraz koşul değerlendirmeleri | 18 değerlendirme | birkaç dakika |
| Pretrained kısımlar | 8 | EfficientNetB0 fabrikasından sonra |

## 7. E4 ile ilgili sınırlılık

E4 koşuları (`e4_*_rgb_jitter_ce_s*`) ve onların ColorJitter kapalı karşılıkları (`e1_*_rgb_ce_s*`) eski checkpoint
kuralıyla seçildi: val macro-F1'in en yüksek olduğu ilk epoch, NLL kullanılmadan. E4 kendi içinde tutarlıdır, çünkü
açık ve kapalı koşulların ikisi de aynı kuralla seçildi. Ancak E2/E3 koşuları yeni kuralla seçildiği için E4 sonuçları
E2/E3 ile aynı tabloda doğrudan karşılaştırılmamalı; bir arada sunulduklarında bu fark belirtilmelidir. E4'ün yeni
kuralla yeniden koşulup koşulmayacağı ayrıca kararlaştırılacaktır.
