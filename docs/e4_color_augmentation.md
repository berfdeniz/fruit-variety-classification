# E4 / B5 — ColorJitter karşılaştırması

RGB referans koşulu, B4’te seçilen standart CE ve mevcut validation split’i sabit kalır. Karşılaştırılan tek eğitim ayarı `data.color_jitter` değeridir. Açık koşulda parlaklık, kontrast ve doygunluk 0,3, hue 0,05 ile ColorJitter yalnızca train bölümüne uygulanır. Her checkpoint temiz validation macro-F1’e göre seçilir.

| Model | Seed | ColorJitter kapalı | ColorJitter açık |
|---|---|---|---|
| Baseline CNN | 0, 1, 2 | B4’teki `e1_baseline_rgb_ce_s{seed}` | `e4_baseline_rgb_jitter_ce_s{seed}` |
| Compact Residual CNN | 0, 1, 2 | B4’teki `e1_residual_rgb_ce_s{seed}` | `e4_residual_rgb_jitter_ce_s{seed}` |
| EfficientNetB0 | 0 | A’nın ImageNet ağırlıklı referans koşulu | Aynı model, eğitim planı ve seed ile ColorJitter açık |

B4’ün scratch checkpoint’leri kapalı koşulu karşılar. Açık koşulları aynı eğitim yapılandırmasından üretmek için:

```bash
for seed in 0 1 2; do
  for model in baseline residual; do
    python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" \
      --set "name=e4_${model}_rgb_jitter_ce_s${seed}" "seed=${seed}" train.loss=ce data.color_jitter=true
  done
done
```

## Renk kaydırılmış test

`data.color_shift=e4`, RGB görüntüye normalizasyondan önce şu işlemleri sırayla uygular:

| İşlem | Örnekleme aralığı | Seed 42 değeri |
|---|---|---:|
| Parlaklık çarpanı | 0,72–0,85 | 0.803125 |
| Doygunluk çarpanı | 0,70–0,85 | 0.703752 |
| Hue kaydırması | +0,10–+0,15 tur | +0.113751 tur |

Aynı parametreler her görüntü, model ve seed için kullanılır. Bu ayar yalnızca val/test dönüşümlerinde etkindir. Eğitim ve normalizasyon istatistikleri bu renk kaydırmasını kullanmaz. Bütün koşular sabitlendikten sonra her checkpoint’in temiz ve renk kaydırılmış test sonuçları bir kez üretilir:

```bash
run_dir=results/runs/e4_baseline_rgb_jitter_ce_s0
python -m fruitcls.evaluate --run "$run_dir" --split test --final
python -m fruitcls.evaluate --run "$run_dir" --split test --final --tag colorshift --set data.color_shift=e4
```

Temiz ve kaydırılmış test sonuçlarında macro-F1 ve accuracy ayrı raporlanır. Scratch modeller için üç seed ortalaması ve örnek standart sapması, EfficientNetB0 için tek seed sonucu kullanılır.

## Durum

A’nın EfficientNetB0 oluşturucusu ve referans eğitim planı henüz repoda bulunmadığından bu modelin iki koşusu bekliyor. Temiz ve renk kaydırılmış resmî test, tüm modeller ve checkpoint’ler sabitlendikten sonra çalıştırılacak. Validation sonuçları [deney günlüğüne](experiment_log.md) kaydedilir.

## Sınırlılık: checkpoint seçim kuralı

Bu bölümdeki açık ve kapalı koşular eski checkpoint kuralıyla seçildi (val macro-F1'in en yüksek olduğu ilk epoch). Karşılaştırma kendi içinde tutarlıdır. Sonraki deneyler (E2, E3) yeni kuralla seçildiği için E4 sonuçları onlarla aynı tabloda doğrudan karşılaştırılmamalıdır. Ayrıntı: [E2/E3 planı §7](e2_e3_plan.md), [D3](dataset_decisions.md).
