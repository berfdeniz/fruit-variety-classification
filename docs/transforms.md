# Görüntü dönüşümleri

Dönüşümler deney YAML dosyasındaki `data` ayarlarıyla seçilir. Varsayılanlar `configs/defaults.yaml` dosyasındadır.

| Ayar | Uygulama |
|---|---|
| `color` | `rgb` veya `gray`. Grayscale görüntünün tek kanalı RGB biçiminde üç kanala kopyalanır. |
| `resolution` | `100` özgün çözünürlüktür. `64` ve `32` için PIL BOX ile küçültülür. |
| `input_size` | Görüntü model boyutuna bilinear ile getirilir. Sıfırdan modeller için varsayılan 100, EfficientNetB0 için 224 kullanılır. |
| `augment` | Yalnızca train. %50 olasılıkla yatay çevirme, ardından −10° ile +10° arasında düzgün dağılımla döndürme. Döndürmede bilinear interpolasyon ve beyaz dolgu kullanılır. |
| `color_jitter` | Yalnızca train. Parlaklık, kontrast ve doygunluk 0.3, hue 0.05. |
| `normalization` | Tensör dönüşümünden sonra `train_stats` veya `imagenet` ile kanal başına normalizasyon. |

İşlem sırası renk modu, çözünürlük, model giriş boyutu, geometri, ColorJitter, tensör ve normalizasyondur. Val ve test'te geometri ve ColorJitter devre dışıdır.

## Normalizasyon

`train_stats`, yalnızca `splits/split.csv` içinde `train` olarak işaretli görüntüleri kullanır. Renk modu ve boyut dönüşümleri uygulandıktan sonra, augmentation öncesindeki `[0, 1]` piksel değerlerinden kanal başına ortalama ve popülasyon standart sapması hesaplanır. Sonuç `data/normalization/` altında split dosyasının SHA-256 değeri, renk modu, çözünürlük ve giriş boyutuna göre JSON olarak önbelleğe alınır.

7.609 eğitim görüntüsünden hesaplanan RGB, 100×100 referans değerleri:

| İstatistik | R | G | B |
|---|---:|---:|---:|
| Ortalama | 0.639580 | 0.549652 | 0.474989 |
| Standart sapma | 0.324946 | 0.360747 | 0.385605 |

`imagenet` için ortalama `(0.485, 0.456, 0.406)`, standart sapma `(0.229, 0.224, 0.225)`. Grayscale kanalları tensör dönüşümünde ve `train_stats` sonrasında eşittir. ImageNet kanal başına farklı değer uyguladığı için o modda eşitlik normalizasyondan önce geçerlidir.

[Örnek figür](../reports/figures/11_transforms.png) üç eğitim görüntüsünde her dönüşümü gösterir. Normalizasyon sütunlarında görselleştirme için normalize değerlerin −3 ile +3 aralığı 0 ile 1 aralığına eşlenmiştir. Geometri ve ColorJitter örneklerinde sabit seed kullanılmıştır.
