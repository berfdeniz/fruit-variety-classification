# Ortak Arayüz — veri, model, config, eğitim ve değerlendirme

`src/fruitcls/train.py` ve `src/fruitcls/evaluate.py` veri setini ve modeli kendileri oluşturmaz. Hangi fonksiyonun
çağrılacağını config'teki `"paket.modül:fonksiyon"` yolundan öğrenirler. Bu yüzden B'nin veri ve model kodu,
A'nın pretrained modelleri ve eğitim kodu ayrı dosyalarda kalır; ortak bir kayıt dosyasına (registry) gerek yoktur.

| Bileşen | Sahibi | Dosya (öneri) | Config anahtarı |
|---|---|---|---|
| Dataset + transform'lar | B | `src/fruitcls/data.py` | `data.builder` (varsayılan `fruitcls.data:build_dataset`) |
| Sıfırdan CNN'ler | B | B'nin seçtiği modül, ör. `src/fruitcls/models/scratch.py` | `model.builder` |
| Pretrained modeller | A | `src/fruitcls/models/pretrained.py` (`docs/pretrained_models.md`) | `model.builder` |
| Eğitim / değerlendirme | A | `train.py`, `evaluate.py` | — |

## 1. Dataset sözleşmesi (B)

```python
def build_dataset(split: str, data_cfg: dict) -> torch.utils.data.Dataset
```

- `split` ∈ {`"train"`, `"val"`, `"test"`}. Kaynak her zaman `splits/split.csv` dosyasıdır.
- `split == "unused"` olan görüntüler hiçbir durumda döndürülmez.
- `dataset[i]` şunu döndürür: `(x, y)`
  - `x`: `torch.float32`, şekli `[3, input_size, input_size]`
  - `y`: `int`, `split.csv` içindeki `label` sütunu (sıra `configs/classes.yaml` ile aynı, 0–19)
- `dataset.targets` bir özelliktir: veri seti sırasıyla etiket listesi (`list[int]`). Eğitim kodu, class-weighted CE
  ağırlıklarını yalnızca train veri setinin `targets` değerlerinden hesaplar.
- `val` ve `test` için dönüşümler deterministik olmalıdır; rastgele augmentation yalnızca `train` içindir.

`data_cfg` anahtarları ve anlamları (varsayılanlar `configs/defaults.yaml` içinde):

| Anahtar | Değerler | Anlamı | Hangi split |
|---|---|---|---|
| `color` | `rgb`, `gray` | `gray`: tek kanala çevrilip 3 kanala kopyalanır | hepsi |
| `resolution` | `100`, `64`, `32` | PIL `BOX` ile bu boyuta küçültülür, sonra bilinear ile `input_size`'a büyütülür; `100` = orijinal | hepsi |
| `input_size` | `100` (sıfırdan), `224` (pretrained) | modele giren kenar uzunluğu | hepsi |
| `normalization` | `train_stats`, `imagenet` | `train_stats`: mean/std **yalnızca `split == "train"` görüntülerinden** hesaplanır ve dosyaya kaydedilir; `imagenet`: torchvision ImageNet değerleri | hepsi |
| `augment` | `true`, `false` | hafif geometrik augmentation (flip/rotate); parametreler `docs/`'ta belgelenir | yalnızca train |
| `color_jitter` | `true`, `false` | `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)` | yalnızca train |
| `color_shift` | `none`, `e4` | E4 için sabit seed'li, deterministik renk kaydırması | yalnızca val/test değerlendirmesi |
| `stats_condition` | `null` veya `{color, resolution, input_size}` | `train_stats` istatistiklerinin hangi koşuldaki train görüntülerinden hesaplanacağı; `null` = görüntünün kendi koşulu. Eğitimde `null` kalır; `evaluate.py` bunu her zaman modelin eğitim koşuluna sabitler | hepsi |

B yeni bir anahtar eklerse, onu `configs/defaults.yaml` dosyasına varsayılan değeriyle ve bu tabloya ekler.

## 2. Model sözleşmesi (B: sıfırdan, A: pretrained)

```python
def builder(num_classes: int, **kwargs) -> torch.nn.Module
```

- Çıktı ham logit'tir, şekli `(N, num_classes)`; softmax uygulanmaz.
- `kwargs`, config'teki `model.kwargs` sözlüğünden gelir.
- Eğitim başlamadan önce `train.py` tek bir örnekle çıktı şeklini kontrol eder ve uyuşmazlıkta hata verir.
- Omurgası dondurulabilen modeller `backbone` ve `head` alt modüllerini taşır (`fruitcls.models.pretrained.TransferModel`).
  `train.frozen_epochs > 0` yalnızca bu modellerle çalışır.
- Pretrained builder'larda `model.kwargs.weights` başlangıç ağırlığının açık adıdır (ör. `IMAGENET1K_V1`); `null`
  rastgele başlatmadır. Değerlendirme bu değeri `null` yapar, çünkü bütün ağırlıklar `best.pt` içindedir.

## 3. Config

- Varsayılanlar: `configs/defaults.yaml`. Kabul edilen başlangıç değerleri:
  - AdamW, lr 1e-3, weight decay 1e-4, cosine scheduler
  - batch size 64, en fazla 30 epoch, erken durdurma sabrı 5
  - giriş boyutu 100
- Deney dosyaları: `configs/experiments/<isim>.yaml`. Yalnızca varsayılandan farklı olan değerler yazılır.
  - `name` ve `model.builder` zorunludur.
  - Pretrained modellerde `data.input_size: 224` ve `data.normalization: imagenet` yazılır.
- İki fazlı eğitim: `train.frozen_epochs` (varsayılan 0) ve `train.frozen_lr`. Faz 1'de yalnızca baş eğitilir, omurga
  `eval` modunda kalır; faz 2 `train.epochs` ve `train.lr` ile bütün modeli eğitir. Ayrıntılar:
  `docs/pretrained_models.md` §3.
- Komut satırında değer değiştirmek için: `--set train.lr=3e-4 data.color=gray`.
- Önerilen isim biçimi: `<model>_<koşul>_<loss>_s<seed>`, ör. `baseline_rgb_ce_s0`. `run_by: A` veya `run_by: B` yazılır.

Örnek:

```yaml
name: baseline_rgb_ce_s0
run_by: B
seed: 0
model:
  builder: fruitcls.models.scratch:baseline_cnn
train:
  loss: ce
```

## 4. Eğitim

```bash
python -m fruitcls.train --config configs/experiments/baseline_rgb_ce_s0.yaml
```

- Yalnızca `train` ve `val` yüklenir; `test` eğitim sırasında hiç yüklenmez.
- Her epoch'ta train/val loss, accuracy ve macro-F1 hesaplanır.
- Her epoch'ta ayrıca **sınıf dengeli val NLL** hesaplanır: her val görüntüsü için −log p(doğru sınıf), önce sınıf
  içinde, sonra sınıflar arasında eşit ağırlıkla ortalanır. Softmax çıktısından, eğitim loss'undan bağımsız aynı
  formülle hesaplandığı için CE ve weighted CE koşuları arasında karşılaştırılabilir.
- `best.pt` şu kurala göre seçilir (her epoch o ana kadarki en iyiyle karşılaştırılır):
  1. val macro-F1 yüksek olan;
  2. macro-F1 farkı **0.001'den küçükse** eşitlik sayılır ve sınıf dengeli val NLL düşük olan seçilir;
  3. NLL de eşitse (fark ≤ 1e-12) daha erken epoch korunur.
- Early stopping için `train.nll_min_delta` (varsayılan 0.001) kullanılır; checkpoint seçimini değiştirmez.
  Patience sayacı yalnızca yeni bir `best.pt` kaydedildiğinde **ve** bu checkpoint son sıfırlamadaki referansa göre
  anlamlı iyileşme gösterdiğinde sıfırlanır: macro-F1 en az 0.001 yüksek, ya da F1 eşitken sınıf dengeli NLL en az
  `nll_min_delta` düşük. Daha küçük NLL iyileşmeleri `best.pt`'yi günceller ama sayacı sıfırlamaz; birikerek eşiği
  aşınca sıfırlar. Sabır kadar epoch boyunca sıfırlama olmazsa eğitim durur.
- CE / weighted CE seçimi aynı kuralı `metrics.json` değerleri üzerinden uygular (`fruitcls.train.choose_loss`);
  tam eşitlikte standart CE seçilir.
- Aynı `name` ile daha önce sonuç yazılmış bir klasöre eğitim başlatılamaz (`FileExistsError`); eski sonuçlar korunur.
- `train.frozen_epochs > 0` ise checkpoint seçimi iki fazın bütün epoch'larını kapsar; erken durdurma yalnızca faz
  2'de çalışır ve sayacı faz 2 başında sıfırlanır. Faz 1 sabit `train.frozen_lr`, faz 2 kendi uzunluğunda cosine
  kullanır.
- `train.loss: weighted_ce` seçilirse ağırlıklar `n / (C · n_c)` formülüyle, yalnızca train veri setinden hesaplanır.
- Cihaz `device: auto` ise MPS kullanılır, MPS yoksa CPU.

Çıktılar `results/runs/<name>/` altına yazılır:

| Dosya | İçerik |
|---|---|
| `config.yaml` | birleştirilmiş, eksiksiz config |
| `history.csv` | epoch başına faz (`phase`: `frozen` / `full`), lr, loss, accuracy, macro-F1, sınıf dengeli val NLL (`val_balanced_nll`), süre |
| `curves.png` | loss ve macro-F1 eğrileri |
| `best.pt` | en iyi checkpoint (git'e girmez) |
| `metrics.json` | en iyi epoch ve fazı (`best_phase`), val macro-F1/accuracy, `best_val_balanced_nll`, `selection_rule`, `f1_tie_tolerance`, `nll_min_delta`, koşulan epoch sayısı, `frozen_epochs`, `frozen_lr`, `pretrained`, süre, cihaz, parametre sayıları, class weights, torch/torchvision sürümü |

Her koşu `results/experiment_log.csv` dosyasına otomatik olarak bir satır ekler. Satırda CLAUDE.md'nin istediği
bütün alanlar bulunur: mimari, optimizer, lr, batch, epoch, loss, seed, durdurma kuralı, en iyi val metriği, süre,
cihaz ve koşturan kişi.

## 5. Değerlendirme

```bash
python -m fruitcls.evaluate --run results/runs/<name> --split val
python -m fruitcls.evaluate --run results/runs/<name> --split test --final
```

- `best.pt` yüklenir; sonuçlar `results/runs/<name>/eval/<split>[_<tag>]/` altına yazılır: `metrics.json`,
  `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix.png`, `predictions.csv`.
- **Test** değerlendirmesi yalnızca `--final` ile çalışır ve `results/test_evaluations.csv` dosyasına kaydedilir.
  Bütün model ve hiperparametre seçimleri bittikten sonra kullanılır.
- Eğitimden farklı bir koşulda test etmek için `--set` ve `--tag` birlikte kullanılır. Bu değerlendirmeler yeniden
  eğitim gerektirmez:

| Deney | Örnek |
|---|---|
| E2: RGB ile eğitilmiş model, gri test | `--set data.color=gray --tag gray` |
| E3: yüksek çözünürlükle eğitilmiş model, düşük çözünürlüklü test | `--set data.resolution=32 --tag res32` |
| E4: renk kaydırılmış test | `--set data.color_shift=e4 --tag colorshift` |

- Çapraz koşul değerlendirmesinde yalnızca görüntü koşulu değişir; normalizasyon modelin **kendi eğitim
  istatistikleriyle** yapılır. `evaluate.py`, `data.stats_condition` değerini kayıtlı `config.yaml` içindeki eğitim
  koşuluna (`color`, `resolution`, `input_size`) sabitler; bu değer `--set` ile değiştirilemez. Örneğin RGB 100 px
  eğitilmiş bir model gri ya da 32 px val üzerinde değerlendirilirken RGB 100 px train mean/std kullanılır. Kullanılan
  normalizasyon değerlendirme `metrics.json` dosyasında `normalization` alanına yazılır.
- **Tanısal istisna:** `--stats-source evaluated` açıkça verilirse istatistikler değerlendirilen görüntü koşulundan
  (ör. gri) alınır. Bu mod yalnızca val üzerinde çalışır, `--tag` ister ve var olan bir değerlendirme klasörünün
  üzerine yazmaz. Varsayılan `--stats-source training`'dir; normal değerlendirmede eğitim istatistiklerinin kilidi
  açılmaz. `normalization` alanı `stats_source`, `diagnostic` ve kullanılan `mean`/`std` değerlerini içerir.
- Değerlendirme `metrics.json` dosyası ayrıca şunları içerir: `balanced_nll` (sınıf dengeli NLL: her sınıfın
  örneklerinde doğru sınıfın −log olasılığı ortalanır, sonra sınıflar eşit ağırlıkla ortalanır; log-softmax ile
  hesaplanır ve doğru sınıf olasılığı `nll_prob_eps` = 1e-12 altına inmeyecek şekilde sınırlanır),
  `training_condition` ve `evaluated_condition` (`color`, `resolution`, `input_size`, `color_shift`) ve
  `cross_condition` (iki koşul farklıysa `true`). `per_class.csv` sınıf başına `nll` sütununu içerir. Aynı NLL
  fonksiyonu eğitimde checkpoint seçimi için de kullanılır.

## 6. Kurallar
- Test verisi eğitimde, normalizasyon istatistiklerinde, hiperparametre ve model seçiminde kullanılmaz.
- `unused` görüntüler hiçbir aşamada yüklenmez.
- Bu sözleşmedeki bir imza değişecekse, önce bu dosya PR ile güncellenir.
- Kodda yorum ve docstring kullanılmaz; açıklamalar `docs/` altında tutulur.
