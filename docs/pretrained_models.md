# Pretrained modeller ve iki fazlı transfer öğrenme

Durum (2026-12-07): altyapı ve testler PR B (#21) ile birleştirildi. PR C'de §6'daki 9 eğitim koşusu ve 10 validation
değerlendirmesi tamamlandı; sonuçlar `docs/experiment_log.md` "Pretrained modeller" bölümünde. Resmî test
değerlendirmesi tamamlandı; sonuçlar `docs/test_results.md` dosyasında.
Genel tasarım: `docs/project_plan.md` §4. Koşuları A yürütür.

## 1. Modeller

| Model | Builder (`model.builder`) | Ağırlık | Omurga çıktısı | Sınıflandırma başı | Parametre (20 sınıf) |
|---|---|---|---:|---|---:|
| MobileNetV2 | `fruitcls.models.pretrained:mobilenet_v2` | `MobileNet_V2_Weights.IMAGENET1K_V1` | 1280 | Dropout(0,2) → Linear(1280, 20) | 2.249.492 |
| EfficientNetB0 | `fruitcls.models.pretrained:efficientnet_b0` | `EfficientNet_B0_Weights.IMAGENET1K_V1` | 1280 | Dropout(0,2) → Linear(1280, 20) | 4.033.168 |
| ResNet50 | `fruitcls.models.pretrained:resnet50` | `ResNet50_Weights.IMAGENET1K_V1` | 2048 | Linear(2048, 20) | 23.549.012 |

VGG16 ve DenseNet121 hesaplama maliyeti nedeniyle dışarıda bırakıldı (`docs/project_plan.md` §4).

torchvision'ın bu ağırlıklar için verdiği bilgiler (bizim ölçümümüz değildir): ImageNet-1K top-1 doğruluğu sırasıyla
%71,9, %77,7 ve %76,1; dosya boyutu 13,6, 20,5 ve 97,8 MB.

**Baş uyarlama.** Model torchvision'dan ImageNet ağırlıklarıyla (1000 sınıf) kurulur. Yalnızca son `Linear` katman
20 çıkışlı, rastgele başlatılmış yeni bir katmanla değiştirilir; torchvision'ın kendi Dropout katmanı korunur. Sonuç
`TransferModel(backbone, head)` olarak sarılır:

- `backbone`: sınıflandırıcısı `Identity` yapılmış torchvision modeli (özellik katmanları, global average pooling,
  flatten);
- `head`: yukarıdaki sınıflandırma başı;
- `forward(x) = head(backbone(x))`, çıktı ham logit `(N, 20)`.

**Ağırlık adı.** `model.kwargs.weights` zorunludur ve açık bir enum adı olmalıdır. `DEFAULT` reddedilir, çünkü başka bir
torchvision sürümünde farklı bir ağırlığa işaret edebilir (torchvision 0.29.2'de MobileNetV2 ve ResNet50 için `DEFAULT`
= `IMAGENET1K_V2`). Üç model için de `IMAGENET1K_V1` seçildi; EfficientNetB0'ın yalnızca V1 ağırlığı vardır ve
böylece üç model aynı ağırlık kuşağından gelir. `weights: null` rastgele başlatma demektir ve yalnızca testlerde
kullanılır.

**İndirme.** Ağırlıklar ilk eğitimde torchvision tarafından `~/.cache/torch/hub/checkpoints/` altına indirilir ve
hash'leri kontrol edilir. Git'e girmez. Sürümler: torch 2.15.0, torchvision 0.29.2 (her koşunun `metrics.json`
dosyasına yazılır).

## 2. Giriş verisi

- `data.input_size: 224`, `data.normalization: imagenet` (torchvision ImageNet mean/std).
- 100 px görüntü bilinear ile 224 px'e büyütülür. E3'te önce PIL `BOX` ile 64 veya 32 px'e küçültülür, sonra
  bilinear ile 224 px'e büyütülür. Bu zincir sıfırdan modellerle aynıdır; tek fark giriş boyutu ve normalizasyondur.
- Merkez kırpma yapılmaz. torchvision'ın hazır değerlendirme dönüşümü (232 veya 256 px'e büyütüp 224 px merkez kırpma,
  EfficientNetB0'da bicubic) kullanılmaz: meyve beyaz arka planda karenin ortasında ve neredeyse tamamını kaplıyor,
  kırpma kenarlarını keser. Train, val ve test için aynı deterministik zincir kullanılır.
- Gri görüntü 3 kanala kopyalandığı için modellerin 3 kanallı giriş katmanı değiştirilmeden kullanılır.
- ImageNet normalizasyonu sabittir ve görüntü koşuluna bağlı değildir. Bu yüzden pretrained modellerde E2b/E3b
  tanısal değerlendirmesi (`--stats-source evaluated`) aynı istatistikleri verir ve çalıştırılmaz.
- Augmentation sıfırdan modellerle aynıdır: yalnızca train'de yatay çevirme ve ±10° döndürme (224 px görüntü
  üzerinde). ColorJitter yalnızca E4'te açılır.

## 3. Eğitim protokolü

| | Faz 1: `frozen` | Faz 2: `full` |
|---|---|---|
| Epoch | 3 (sabit) | en fazla 15 |
| Eğitilen parametreler | yalnızca baş | bütün model |
| Omurga modu | `eval` (BatchNorm istatistikleri ve stochastic depth sabit) | `train` |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | yeni AdamW, lr 1e-4, weight decay 1e-4 |
| Öğrenme oranı | sabit | cosine, `T_max` 15 |
| Erken durdurma | yok | patience 5, `nll_min_delta` 0,001 |

Ortak ayarlar: batch 32, standart CE (D3), seed 0, `device: auto` (MPS), `num_workers` 0, `augment: true`,
`color_jitter: false` (referans koşul). Config dosyaları: `configs/experiments/e1_{mobilenet_v2,efficientnet_b0,resnet50}.yaml`.

Config anahtarları: `train.frozen_epochs` ve `train.frozen_lr` faz 1'i, `train.epochs` ve `train.lr` faz 2'yi
tanımlar. Varsayılan `frozen_epochs: 0` tek fazlı eğitimdir; sıfırdan modellerin eğitimi değişmez (aynı toy
koşusunda `history.csv` ve `best.pt` önceki kodla bit düzeyinde aynı çıktı).

**Faz 1.** Omurga parametrelerinde `requires_grad=False` yapılır ve optimizer yalnızca baş parametrelerini alır. Her
train epoch'unda model `train` moduna alındıktan sonra omurga yeniden `eval` moduna alınır. Böylece BatchNorm
`running_mean`, `running_var` ve `num_batches_tracked` değerleri değişmez ve omurga sabit bir özellik çıkarıcı olarak
çalışır; baştaki Dropout etkin kalır. Amaç, rastgele başlatılmış başın büyük gradyanlarının ince ayarın başında
ImageNet ağırlıklarını bozmasını önlemektir.

**Faz 2.** `requires_grad` geri açılır, bütün model `train` modunda eğitilir ve yeni bir AdamW oluşturulur (faz 1'in
Adam momentleri taşınmaz).

**Faz 2, yalnızca son blok (`train.finetune: late`).** Varsayılan `full` yukarıdaki gibi bütün modeli eğitir. `late`
seçilirse faz 2'de yalnızca omurganın son aşaması ve baş eğitilir: MobileNetV2'de `features[17:]` (son inverted
residual blok ve son 1×1 konvolüsyon, 886.080 parametre), EfficientNetB0'da `features[7:]` (son MBConv aşaması ve son
konvolüsyon, 1.129.392), ResNet50'de `layer4` (14.964.736). Omurganın geri kalanı `requires_grad=False` ve `eval`
modunda kalır, yani BatchNorm istatistikleri değişmez; son blok `train` modunda çalışır. Faz adı `history.csv`'de
`late` olarak yazılır, öğrenme oranı, scheduler, checkpoint kuralı ve erken durdurma `full` ile aynıdır. Bu seçenek
yalnızca workflow'un 8. adımındaki "dondurulmuş omurga / kısmi ince ayar / tam ince ayar" karşılaştırması için
kullanıldı (`tl_late_*` koşuları, yalnızca validation; deney günlüğünde "Transfer learning: ince ayar derinliği").

**Checkpoint seçimi.** Kural değişmez: val macro-F1; fark 0,001'den küçükse sınıf dengeli val NLL; sonra erken epoch.
Kural iki fazın bütün epoch'larına uygulanır; `best.pt` faz 1'den de gelebilir. Epoch numaraları kesintisizdir
(1–3 `frozen`, 4–18 `full`).

**Erken durdurma.** Yalnızca faz 2'de çalışır. Patience sayacı faz 2 başında sıfırlanır; referans checkpoint (son
sıfırlamadaki) faz 1'den taşınır. Faz 2, faz 1'in en iyi sonucunu anlamlı biçimde geçemezse 5 epoch sonra durur.
Bir koşu en fazla 18 epoch sürer.

## 4. Kayıtlar

- `history.csv`: yeni `phase` sütunu (`frozen` / `full`; tek fazlı koşularda hep `full`).
- `curves.png`: faz geçişi kesikli dikey çizgiyle gösterilir.
- `best.pt`: `phase` alanı eklendi.
- `metrics.json`: `best_phase`, `frozen_epochs`, `frozen_lr`, `pretrained` (ağırlık adı),
  `n_trainable_params_frozen` (faz 1'de eğitilen parametre sayısı = baş), `torchvision_version`.
- `results/experiment_log.csv`: sütunlar değişmedi, eski satırlara dokunulmaz. İki fazlı koşularda `lr` faz 2 değeri,
  `max_epochs` = 3 + 15 = 18, `scheduler` = `frozen3@0.001+cosine`, `pretrained` = `IMAGENET1K_V1` yazılır.
- `evaluate.py` modeli `weights=None` ile kurar ve bütün ağırlıkları `best.pt`'den yükler; değerlendirme ImageNet
  dosyasına ihtiyaç duymaz.

## 5. Testler

`tests/test_pretrained.py` ağ erişimi olmadan çalışır; bir fixture ağırlık indirmeyi her testte engeller.

| Test | Doğruladığı |
|---|---|
| `test_builder_replaces_only_the_final_layer` | üç modelde baş boyutu, parametre sayısı, 224 px forward/backward |
| `test_pretrained_weights_reach_the_backbone` | sahte bir indirmeyle verilen ağırlıklar omurgaya birebir yüklenir, doğru URL istenir, baş yenidir |
| `test_weight_names_must_be_explicit_and_valid` | `DEFAULT` ve geçersiz adlar reddedilir, `weights` zorunludur |
| `test_experiment_config_matches_agreed_protocol` | üç config bu dokümandaki protokolle aynıdır |
| `test_frozen_phase_leaves_backbone_bn_statistics_and_weights_unchanged` | üç gerçek mimaride faz 1: BatchNorm istatistikleri ve omurga ağırlıkları değişmez, BatchNorm katmanları `eval` modunda çalışır, yalnızca baş güncellenir |
| `test_full_phase_trains_backbone_in_train_mode` | üç mimaride faz 2: BatchNorm `train` modunda, istatistikler ve omurga ağırlıkları güncellenir |
| `test_frozen_phase_in_training_keeps_backbone_identical_to_initialisation` | `train()` içinde faz 1 sonrası omurga başlangıç durumuyla aynıdır |
| `test_two_phase_history_learning_rates_and_log` | `phase` sütunu, faz başına lr (sabit / cosine), `experiment_log.csv` satırı |
| `test_patience_counts_only_in_the_full_phase` | faz 1'de erken durdurma olmaz |
| `test_checkpoint_selection_spans_both_phases` | en iyi checkpoint faz 1'de de faz 2'de de seçilebilir |
| `test_invalid_phase_settings_are_rejected_before_the_run_starts`, `test_freezing_requires_a_backbone` | hatalı ayarlar koşu başlamadan reddedilir |
| `test_single_phase_runs_keep_their_settings` | tek fazlı koşuların kaydı değişmez |
| `test_evaluation_rebuilds_without_pretrained_weights` | değerlendirme ağırlık indirmeden eğitimdeki val sonucunu üretir |

## 6. PR C koşuları (tamamlandı)

Bütün koşular seed 0, `run_by: A`. Önce `e2_efficientnet_b0_rgb_ce_s0` koşuldu; E3 ve E4'ün referansıdır. Ölçülen
eğitim süresi (MPS, Apple M2) koşu başına 917–4.075 s, dokuz koşuda toplam 20.229 s (yaklaşık 5,6 saat); bu toplam
`e3_efficientnet_b0_res32_ce_s0` sırasındaki yaklaşık 15 dakikalık sistem uykusunu içerir (`docs/experiment_log.md`).

| Deney | Koşu | Override |
|---|---|---|
| E1 / E2 RGB referansı | `e2_{mobilenet_v2,efficientnet_b0,resnet50}_rgb_ce_s0` | — |
| E2a gri | `e2_{mobilenet_v2,efficientnet_b0,resnet50}_gray_ce_s0` | `data.color=gray` |
| E3a | `e3_efficientnet_b0_res{64,32}_ce_s0` | `data.resolution=64` / `32` |
| E4 | `e4sel_efficientnet_b0_rgb_jitter_ce_s0` | `data.color_jitter=true` |

```bash
for model in efficientnet_b0 mobilenet_v2 resnet50; do
  python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" --set "name=e2_${model}_rgb_ce_s0"
  python -m fruitcls.train --config "configs/experiments/e1_${model}.yaml" --set "name=e2_${model}_gray_ce_s0" data.color=gray
done
```

Validation değerlendirmeleri (10): E2b için üç RGB referansı gri val üzerinde (`--set data.color=gray --tag gray`);
E3b için `e2_efficientnet_b0_rgb_ce_s0` 64 ve 32 px val üzerinde (`--tag res64`, `--tag res32`); E4 için
`e2_efficientnet_b0_rgb_ce_s0` ve `e4sel_efficientnet_b0_rgb_jitter_ce_s0` renk kaydırılmış val üzerinde
(`--set data.color_shift=e4 --tag colorshift`); sıfırdan E2 koşularında olduğu gibi üç gri koşunun kendi val
değerlendirmesi (`eval/val/`, örnek bazlı tahminler). Resmî test, bütün checkpoint'ler sabitlendikten sonra her
checkpoint için bir kez `--final` ile çalıştırılır.

## 7. Sınırlılıklar

- Pretrained modellerde tek seed var; seed varyansı tahmin edilemez ve farklar betimsel yorumlanır.
- MPS'te aynı seed bit düzeyinde aynı sonucu garanti etmez.
- 100 px görüntüyü 224 px'e büyütmek yeni bilgi eklemez; yalnızca modelin ImageNet'te gördüğü ölçeğe yaklaştırır ve
  hesaplama maliyetini artırır.
- Val macro-F1 1,0'a doyabilir; bu durumda farklar sınıf dengeli NLL'de ve çapraz koşul değerlendirmelerinde aranır.
- Her sınıf tek bir fiziksel meyveden ve kontrollü beyaz arka plandan oluşur (D5). ImageNet ön eğitimi olsa da
  sonuçlar gerçek dünyaya genelleme iddiası taşımaz.
