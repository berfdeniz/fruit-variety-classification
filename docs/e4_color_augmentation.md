# E4 / B5 — ColorJitter karşılaştırması

RGB referans koşulu, B4’te seçilen standart CE ve mevcut validation split’i sabit kalır. Karşılaştırılan tek eğitim ayarı `data.color_jitter` değeridir. Açık koşulda parlaklık, kontrast ve doygunluk 0,3, hue 0,05 ile ColorJitter yalnızca train bölümüne uygulanır. Checkpoint seçimi bütün koşularda aynı kuraldır: temiz val macro-F1; 0,001 altı farkta sınıf dengeli val NLL; sonra erken epoch. Durdurma: patience 5, `nll_min_delta` 0,001.

| Model | Seed | ColorJitter kapalı | ColorJitter açık |
|---|---|---|---|
| Baseline CNN | 0, 1, 2 | `e1sel_baseline_rgb_ce_s{seed}` | `e4sel_baseline_rgb_jitter_ce_s{seed}` |
| Compact Residual CNN | 0, 1, 2 | `e1sel_residual_rgb_ce_s{seed}` | `e4sel_residual_rgb_jitter_ce_s{seed}` |
| EfficientNetB0 | 0 | ImageNet ağırlıklı RGB referans koşusu (`e2_efficientnet_b0_rgb_ce_s0`) | `e4sel_efficientnet_b0_rgb_jitter_ce_s0` |

Kapalı koşul, yeni kuralla eğitilmiş RGB referanslarıdır. Açık koşullar aynı yapılandırmadan, yalnızca `data.color_jitter` değiştirilerek üretildi (koşuları B adına A yürüttü):

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" \
      --set "name=e4sel_${model}_rgb_jitter_ce_s${seed}" "seed=${seed}" train.loss=ce run_by=B data.color_jitter=true
  done
done
```

## Renk kaydırma

`data.color_shift=e4`, RGB görüntüye normalizasyondan önce şu işlemleri sırayla uygular:

| İşlem | Örnekleme aralığı | Seed 42 değeri |
|---|---|---:|
| Parlaklık çarpanı | 0,72–0,85 | 0.803125 |
| Doygunluk çarpanı | 0,70–0,85 | 0.703752 |
| Hue kaydırması | +0,10–+0,15 tur | +0.113751 tur |

Aynı parametreler her görüntü, model ve seed için kullanılır. Bu ayar yalnızca val/test dönüşümlerinde etkindir. Eğitim ve normalizasyon istatistikleri bu renk kaydırmasını kullanmaz; değerlendirme modelin eğitim istatistikleriyle (100 px RGB) yapılır. Parlaklık ve doygunluk çarpanları ColorJitter'ın eğitim aralığında (0,7–1,3), hue kaydırması ise ColorJitter'ın hue aralığının (±0,05 tur) dışındadır.

### Validation

Her checkpoint, seçimde kullanılmayan bir çapraz koşul değerlendirmesiyle renk kaydırılmış val üzerinde bir kez değerlendirilir (hedef klasör varsa atlanır; varsayılan modda `evaluate.py` üzerine yazar):

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    for run in "e4sel_${model}_rgb_jitter_ce_s${seed}" "e1sel_${model}_rgb_ce_s${seed}"; do
      [ -e "results/runs/${run}/eval/val_colorshift" ] && continue
      python -m fruitcls.evaluate --run "results/runs/${run}" --split val --set data.color_shift=e4 --tag colorshift
    done
  done
done
```

### Resmî test

Bütün koşular sabitlendikten sonra her checkpoint’in temiz ve renk kaydırılmış test sonuçları bir kez üretilir:

```bash
run_dir=results/runs/e4sel_baseline_rgb_jitter_ce_s0
python -m fruitcls.evaluate --run "$run_dir" --split test --final
python -m fruitcls.evaluate --run "$run_dir" --split test --final --tag colorshift --set data.color_shift=e4
```

Temiz ve kaydırılmış sonuçlarda macro-F1, accuracy ve sınıf dengeli NLL ayrı raporlanır. Scratch modeller için üç seed ortalaması ve örnek standart sapması, EfficientNetB0 için tek seed sonucu kullanılır.

## Durum

Sıfırdan modellerin 6 açık koşusu ve 12 renk kaydırılmış validation değerlendirmesi tamamlandı (2026-12-07); sonuçlar [deney günlüğünde](experiment_log.md) "E4 — ColorJitter, yeni checkpoint kuralıyla" bölümünde. EfficientNetB0'ın iki koşusu ve iki renk kaydırılmış validation değerlendirmesi PR C'de tamamlandı; sonuçlar deney günlüğünün "Pretrained modeller" bölümünde. Temiz ve renk kaydırılmış resmî test, tüm modeller ve checkpoint’ler sabitlendikten sonra bir kez çalıştırıldı; sonuçlar [resmî test sonuçlarında](test_results.md).

## Checkpoint seçim kuralı ve eski koşular

İlk E4 koşuları (`e4_*_rgb_jitter_ce_s*`) ve kapalı karşılıkları (`e1_*_rgb_ce_s*`) eski kuralla seçilmişti (val macro-F1'in en yüksek olduğu ilk epoch). Bu koşular yeni kurala göre yeniden seçilemez: `history.csv` dosyalarında NLL yoktur ve yalnızca seçilen checkpoint saklanmıştır. Bu nedenle açık koşullar yeni kuralla `e4sel_*` olarak yeniden eğitildi ve kapalı koşul olarak `e1sel_*` referansları kullanıldı. Eski koşular silinmedi; kayıt için korunur ve nihai karşılaştırmalarda kullanılmaz.
