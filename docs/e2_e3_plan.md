# E2 / E3 deney planı — grayscale ve düşük çözünürlük

Durum (2026-12-07): residual RGB referansları (§2), E2 sıfırdan modeller (E2a, E2b, E2b tanısal; PR #15–#17) ve
E3 sıfırdan modeller (E3a, E3b, E3b tanısal; PR #19) tamamlandı; sonuçlar `docs/experiment_log.md` dosyasında.
Pretrained kısımların altyapısı ve protokolü `docs/pretrained_models.md` dosyasında; koşular ve değerlendirmeler PR C'de
tamamlandı (sonuçlar `docs/experiment_log.md` "Pretrained modeller" bölümünde). Resmî test değerlendirmesi tamamlandı;
sonuçlar `docs/test_results.md` dosyasında. Genel tasarım: `docs/project_plan.md` §4. Koşuları A yürütür.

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
- Her değerlendirme `eval/<split>[_<tag>]/` altına yazılır ve her koşul kendine özgü bir tag kullanır.
  Varsayılan modda `evaluate.py` var olan klasörün üzerine yazar; yalnızca tanısal mod (`--stats-source evaluated`)
  bunu reddeder. Bu yüzden değerlendirme komutları hedef klasör varsa koşuyu atlar ve hiçbir değerlendirme
  ikinci kez çalıştırılmaz.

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
| `e1sel_residual_rgb_ce_s{0,1,2}` | Compact Residual CNN | 0–2 | mevcut (PR #15) |

Kullanılan komut (kayıt için; yeniden çalıştırılmaz):

```bash
for seed in 0 1 2; do
  python -m fruitcls.train --config configs/experiments/e1_residual.yaml \
    --set "name=e1sel_residual_rgb_ce_s${seed}" "seed=${seed}" train.loss=ce run_by=A
done
```

Eski `e1_*` koşuları eski seçim kuralıyla eğitildiği için E2/E3 karşılaştırmalarında referans olarak kullanılmaz.

## 3. E2 — Grayscale

Durum: sıfırdan kısım tamamlandı (PR #16, #17). Sonuçlar: `docs/experiment_log.md` § E2. Aşağıdaki komutlar
kayıt içindir ve yeniden çalıştırılmaz.

Soru: renk bilgisi kaldırıldığında sınıflandırma, özellikle renge dayanan çiftler, nasıl etkilenir?

Değişken: `data.color = gray`. Görüntü tek kanala çevrilip üç kanala kopyalanır; mimari değişmez. Gri eğitimde
normalizasyon gri train görüntülerinden hesaplanır.

| Karşılaştırma | Eğitim | Değerlendirme | Ölçtüğü |
|---|---|---|---|
| E2a | gray | gray val | renk olmadan öğrenilebilen ayrım |
| E2b | rgb (referans) | gray val, RGB train istatistikleri | RGB modelin renge bağımlılığı |
| E2b tanısal | rgb (referans) | gray val, gri train istatistikleri (`--stats-source evaluated`) | E2b'nin normalizasyon seçimine duyarlılığı |

Değerlendirme klasörleri: E2a `e2_*/eval/val/`, E2b `e1sel_*/eval/val_gray/`, E2b tanısal
`e1sel_*/eval/val_gray_graystats/`.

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
    python -m fruitcls.evaluate --run "results/runs/e1sel_${model}_rgb_ce_s${seed}" --split val \
      --set data.color=gray --tag gray_graystats --stats-source evaluated
  done
done
```

Pretrained kısım (EfficientNetB0 fabrikasından sonra): MobileNetV2, EfficientNetB0 ve ResNet50 için RGB ve gray,
seed 0, `normalization: imagenet`, `input_size: 224`. İsimler `e2_<model>_{rgb,gray}_ce_s0`. Durum: tamamlandı (PR C).

## 4. E3 — Düşük çözünürlük

Durum: sıfırdan kısım tamamlandı (PR #19). Sonuçlar: `docs/experiment_log.md` § E3. Aşağıdaki komutlar
kayıt içindir ve yeniden çalıştırılmaz.

Soru: görüntüdeki detay azaldığında performans nasıl düşer?

Değişken: `data.resolution ∈ {64, 32}`. Görüntü PIL `BOX` (area) ile küçültülür, bilinear ile model giriş boyutuna
(100) büyütülür. Mimari ve giriş boyutu sabittir; yalnızca bilgi içeriği azalır. Diğer bütün ayarlar §1'deki sabit
parametrelerdir; RGB referanslarından tek fark `data.resolution`'dır.

Normalizasyon: E3a koşuları kendi çözünürlüklerindeki train görüntülerinden hesaplanan mean/std ile eğitilir.
İstatistikler `transforms.train_statistics` tarafından ham train görüntülerine yalnızca deterministik uzamsal dönüşüm
(`spatial_transform`: BOX küçültme → bilinear büyütme) uygulanarak, augmentation ve ColorJitter'dan önce hesaplanır ve
`data/normalization/<manifest-sha256>-<color>-<resolution>-<input_size>.json` olarak önbelleğe alınır. Val ve test
dönüşümleri deterministiktir; geometrik augmentation (flip, ±10° rotation) yalnızca train'de, büyütülmüş 100 px
görüntüye uygulanır.

| Karşılaştırma | Eğitim | Değerlendirme | Normalizasyon | Ölçtüğü |
|---|---|---|---|---|
| E3a | 64 / 32 | aynı çözünürlükte val | kendi çözünürlüğünün train istatistikleri | düşük çözünürlükte öğrenilebilen ayrım |
| E3b (ana) | 100 (referans) | 64 ve 32 val | 100 px RGB train istatistikleri (eğitim koşulu) | yüksek çözünürlükte eğitilen modelin dayanıklılığı |
| E3b tanısal | 100 (referans) | 64 ve 32 val | 64 / 32 px train istatistikleri (`--stats-source evaluated`) | E3b'nin normalizasyon seçimine duyarlılığı |

E3b'nin ana sonucu 100 px eğitim istatistikleriyle üretilir (protokol, `docs/interface.md` §5). Tanısal değerlendirme
ayrı raporlanır, E3b'nin yerine geçmez ve hiçbir seçimde kullanılmaz. Düşük çözünürlükte kanal ortalamaları neredeyse
değişmez, std biraz düşer; bu yüzden tanısal farkın E2b'dekinden küçük olması beklenir, ancak bu ölçülmeden
varsayılmaz.

| Koşu | Model | Seed | Eşleştiği RGB 100 px referansı |
|---|---|---|---|
| `e3_baseline_res64_ce_s{0,1,2}` | Baseline CNN | 0–2 | `e1sel_baseline_rgb_ce_s{0,1,2}` |
| `e3_baseline_res32_ce_s{0,1,2}` | Baseline CNN | 0–2 | `e1sel_baseline_rgb_ce_s{0,1,2}` |
| `e3_residual_res64_ce_s{0,1,2}` | Compact Residual CNN | 0–2 | `e1sel_residual_rgb_ce_s{0,1,2}` |
| `e3_residual_res32_ce_s{0,1,2}` | Compact Residual CNN | 0–2 | `e1sel_residual_rgb_ce_s{0,1,2}` |

Eşleştirme aynı model ve aynı seed ile yapılır (ör. `e3_residual_res32_ce_s1` ↔ `e1sel_residual_rgb_ce_s1`).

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

Değerlendirme klasörleri (hepsi val; mevcut `e1sel_*` klasörleri `val`, `val_gray`, `val_gray_graystats` ile çakışmaz):

| Değerlendirme | Koşu | Tag | Klasör | Adet |
|---|---|---|---|---:|
| E3a | `e3_*` | — | `e3_*/eval/val/` | 12 |
| RGB 100 px referansı | `e1sel_*` | — | `e1sel_*/eval/val/` (mevcut, yeniden çalıştırılmaz) | 0 |
| E3b (ana) | `e1sel_*` | `res64`, `res32` | `e1sel_*/eval/val_res64/`, `val_res32/` | 12 |
| E3b tanısal | `e1sel_*` | `res64_resstats`, `res32_resstats` | `e1sel_*/eval/val_res64_resstats/`, `val_res32_resstats/` | 12 |

Değerlendirme (eğitim yok; E3a eğitimleri bittikten sonra). Hedef klasör varsa komut atlanır:

```bash
run_eval() {  # run_eval <run> <out> [evaluate argümanları...]
  local run="results/runs/$1" out="results/runs/$1/eval/$2"; shift 2
  if [ -e "$out" ]; then echo "atlandı (mevcut): $out"; return; fi
  python -m fruitcls.evaluate --run "$run" --split val "$@"
}
for seed in 0 1 2; do
  for model in baseline residual; do
    for res in 64 32; do
      run_eval "e3_${model}_res${res}_ce_s${seed}" val
      run_eval "e1sel_${model}_rgb_ce_s${seed}" "val_res${res}" \
        --set "data.resolution=${res}" --tag "res${res}"
    done
  done
done
```

Tanısal değerlendirme (ayrı adım, E3b'den sonra):

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    for res in 64 32; do
      run_eval "e1sel_${model}_rgb_ce_s${seed}" "val_res${res}_resstats" \
        --set "data.resolution=${res}" --tag "res${res}_resstats" --stats-source evaluated
    done
  done
done
```

Pretrained kısım (fabrikadan sonra): EfficientNetB0, `res64` ve `res32`, seed 0, `input_size: 224`. Referans E2'deki
`e2_efficientnet_b0_rgb_ce_s0` koşusudur. Durum: tamamlandı (PR C).

## 5. Metrikler ve raporlama

- Her koşul için val macro-F1, accuracy ve sınıf dengeli val NLL; çapraz koşul değerlendirmeleri (E2b, E3b) dahil
  (`eval/<split>_<tag>/metrics.json`: `balanced_nll`, `training_condition`, `evaluated_condition`,
  `normalization`).
- Sıfırdan modellerde üç seed ortalaması ve örnek standart sapması.
- Seed bazında eşleştirilmiş fark: koşul − RGB 100 px referans (aynı model, aynı seed).
- Sınıf bazında F1 (`per_class.csv`) ve confusion matrix. E2 için özellikle Golden–Granny Smith, Lemon–Lemon Meyer ve
  Cherry 1–Plum; E3 için ilk bozulan sınıflar.
- E3: her model için 100 / 64 / 32 px performans eğrisi; E3a ve E3b ayrı çizgiler. 100 px noktası iki çizgide de
  `e1sel_*/eval/val/` sonucudur.
- E3 eşleştirilmiş farklar (seed başına, sonra ortalama ± örnek std): E3a − referans, E3b − referans ve aynı
  çözünürlükte E3a − E3b. E3b tanısal sonuçlar ayrı tabloda, E3b ana sonucuna göre fark olarak verilir.
- **Yorum sınırı (E3a − E3b):** karşılaştırma aynı çözünürlükte yapılsa da normalizasyon koşulları farklıdır: E3a
  kendi çözünürlüğünün train istatistiklerini, E3b ana değerlendirmesi 100 px train istatistiklerini kullanır. Bu
  nedenle fark yalnızca eğitim çözünürlüğüne bağlanamaz. Normalizasyon etkisini değerlendirmek için E3b tanısal
  sonuçları ayrıca raporlanır; E3b tanısal ile E3a aynı çözünürlüğün train istatistiklerini kullandığından
  E3a − E3b tanısal farkı da yanında verilir. Bu fark normalizasyonu eşitler, ancak modeller farklı koşullarda
  eğitildiği için yine yalnızca betimsel olarak yorumlanır.
- E3 normalizasyon değerleri: 64 ve 32 px train mean/std, `metrics.json` içindeki `normalization.mean/std` ile birlikte
  raporlanır.
- B6 için gri modellerin örnek bazlı tahminleri (`eval/val/predictions.csv`).
- Sonuçlar `docs/experiment_log.md` dosyasına, figürler `reports/figures/` altına yazılır. Çapraz koşul ve tanısal
  değerlendirmeler eğitim koşusu olmadığı için `results/experiment_log.csv` dosyasına yazılmaz.

Beklenen sınırlılık: aynı koşulda eğitilip değerlendirilen modellerde val macro-F1 yine 1,0'a doyabilir. Bu durumda
farklar NLL'de ve çapraz koşul değerlendirmelerinde aranır; doygunluk raporda olduğu gibi belirtilir. Üç seed ile
anlamlılık iddiası yapılmaz; MPS'te aynı seed bit düzeyinde aynı sonucu garanti etmez. Her sınıf tek fiziksel meyveden
oluştuğu için sonuçlar gerçek dünyaya genelleme iddiası taşımaz (D5).

## 6. Sıra ve tahmini maliyet

Süreler E1sel/E2 koşularının ölçülen eğitim sürelerine dayanır (`results/experiment_log.csv`, MPS): Baseline CNN
178–353 s (ortalama ~240 s), Compact Residual CNN 347–702 s (ortalama ~600 s).

| Adım | Koşu | Süre (MPS) |
|---|---:|---|
| Residual RGB referansları | 3 | tamamlandı (~26 dk) |
| E2 sıfırdan | 6 | tamamlandı (~47 dk) |
| E3a sıfırdan | 12 | ~85 dk tahmini (aralık ~55–105 dk); ilk 64/32 koşusunda istatistik hesabı ve örnek başına ek resize maliyeti ölçülmedi |
| E3b + E3a değerlendirmeleri | 24 değerlendirme | birkaç dakika |
| E3b tanısal | 12 değerlendirme | birkaç dakika |
| Pretrained kısımlar | 9 koşu + 10 değerlendirme | tamamlandı (PR C, toplam eğitim ~5,6 saat) |

## 7. E4 ve eski checkpoint kuralı

E4 koşuları (`e4_*_rgb_jitter_ce_s*`) ve onların ColorJitter kapalı karşılıkları (`e1_*_rgb_ce_s*`) eski checkpoint
kuralıyla seçilmişti: val macro-F1'in en yüksek olduğu ilk epoch, NLL kullanılmadan. Bu koşular yeni kurala göre yeniden
seçilemediği için (NLL kaydı ve epoch checkpoint'leri yok) E4 yeni kuralla yeniden koşuldu (2026-12-07): açık koşullar
`e4sel_*_rgb_jitter_ce_s*`, kapalı koşul `e1sel_*_rgb_ce_s*` referansları. Böylece E2, E3 ve E4 aynı seçim kuralını
kullanır ve aynı tabloda karşılaştırılabilir. Eski `e1_*` ve `e4_*` koşuları silinmedi, nihai karşılaştırmalarda
kullanılmaz. Ayrıntı: `docs/e4_color_augmentation.md`.
