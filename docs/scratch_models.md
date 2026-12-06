# Sıfırdan CNN modelleri

Her iki model de `(N, 3, H, W)` biçiminde RGB tensör alır. Referans deneyde giriş boyutu 100×100 pikseldir. Çıktı `(N, num_classes)` biçiminde ham logittir. Son katman softmax uygulamaz. Aşağıdaki sayılar 20 sınıf için eğitilebilir parametre toplamlarıdır.

| Model | Mimari | Parametre |
|---|---|---:|
| Baseline CNN | 32, 64, 128 ve 128 kanallı dört Conv–BatchNorm–ReLU–MaxPool bloğu, global average pooling ve tam bağlantılı sınıflandırıcı | 243.764 |
| Compact Residual CNN | 32 kanallı Conv–BatchNorm–ReLU giriş katmanı, dört residual blok (32, 48, 64, 96 kanal), global average pooling ve tam bağlantılı sınıflandırıcı | 270.740 |

Baseline tüm konvolüsyonlarda 3×3 çekirdek ve her blokta 2×2 max pooling kullanır. Residual blokta iki adet 3×3 konvolüsyon vardır. İlk blok çözünürlüğü korur ve girişini doğrudan kısa bağlantıya aktarır. Sonraki üç blok stride 2 ile çözünürlüğü düşürür. Bu bloklar kısa bağlantının boyutunu eşlemek için 1×1 konvolüsyon ve BatchNorm kullanır.

Deney YAML dosyasında Baseline CNN seçimi:

```yaml
model:
  builder: fruitcls.models.scratch:baseline_cnn
```

Compact Residual CNN için `model.builder` değerini `fruitcls.models.scratch:compact_residual_cnn` yapın. Eğitim kodu `num_classes` değerini proje yapılandırmasından geçirir.
