# Sesi 10 — Speech Recognition using CNN

Materi utama ada dalam **[sesi10.ipynb](sesi10.ipynb)**. Buka notebook, pilih kernel Python 3, lalu jalankan semua sel dari atas ke bawah (**Run All**). Jika library belum tersedia, aktifkan baris `%pip install` pada sel pertama.

Semua path memakai **relative path** dari folder notebook (`code/Sesi10`). Jupyter dan VS Code otomatis menjalankan notebook dari foldernya sendiri, jadi cukup buka `sesi10.ipynb` lalu jalankan.

| Variabel | Relative path | Keterangan |
| --- | --- | --- |
| `DATA` | `../Sesi7/Audio` | Dataset: naik satu folder ke `code/`, lalu masuk `Sesi7/Audio` |
| `MODEL_PATH` | `model_sesi10.pt` | Model disimpan di folder yang sama dengan notebook |

Dataset sama dengan Sesi 7–8: `../Sesi7/Audio`, berisi 225 rekaman dari 14 kata (apple, banana, book, cat, dog, eye, fast, god, human, kiwi, lime, orange, peach, pineapple).

```
Audio (.wav) → log-mel spectrogram (40 × 101) → CNN → softmax → kata
```

---

## 1. Konsep CNN

**Convolutional Neural Network (CNN)** adalah neural network yang mempelajari **pola lokal** pada data berbentuk grid, seperti gambar. Spectrogram juga berbentuk grid: sumbu-y menunjukkan frekuensi, sumbu-x menunjukkan waktu, dan warna menunjukkan energi. Karena itu, kata yang diucapkan dapat dikenali seperti mengenali gambar.

| Lapisan | Cara kerja | Makna pada audio |
| --- | --- | --- |
| **Convolution** | Filter kecil (3×3) digeser ke seluruh input. Pada setiap posisi, nilai input dikalikan dengan bobot filter lalu dijumlahkan. Hasilnya disebut *feature map*. | Mendeteksi pola lokal seperti awal suara (onset), perubahan nada, dan formant. |
| **ReLU** | `max(0, x)`: nilai negatif dijadikan 0. | Hanya meneruskan pola yang benar-benar terdeteksi. Ini juga membuat model non-linear. |
| **Max pooling** | Mengambil nilai terbesar dari setiap area 2×2, sehingga ukuran menjadi setengah. | Pola tetap dikenali walaupun sedikit bergeser dalam waktu atau frekuensi. Komputasi juga lebih ringan. |
| **Fully connected (Linear)** | Menggabungkan semua fitur menjadi satu skor untuk setiap kelas. | 14 skor, satu untuk setiap kata. |
| **Softmax** | Mengubah skor menjadi probabilitas dengan total 1. | Kata dengan probabilitas tertinggi menjadi prediksi. |

Ide kuncinya:

* **Weight sharing:** satu filter dipakai di seluruh posisi. Pola yang sama dapat dikenali di mana pun posisinya, dan jumlah parameter tetap kecil.
* **Hierarki fitur:** layer awal menangkap pola sederhana. Layer yang lebih dalam menggabungkannya menjadi pola yang lebih kompleks dan khas untuk setiap kata.
* **Filter dipelajari:** nilai filter tidak dirancang oleh manusia, tetapi diperbarui melalui *backpropagation*. Di MFCC (Sesi 3) setiap tahap dirancang manual, sedangkan CNN mempelajari fiturnya sendiri.

### CNN vs HMM-GMM (Sesi 7–8)

| | HMM-GMM | CNN |
| --- | --- | --- |
| Jumlah model | Satu model per kata | Satu model untuk semua kata |
| Input | Urutan frame dengan panjang bebas | Gambar spectrogram berukuran tetap |
| Fitur | Dirancang manual (6 puncak STFT) | Dipelajari sendiri dari spectrogram |
| Output | Log-likelihood setiap model; pilih yang tertinggi | Probabilitas setiap kata (softmax) |
| Training | EM / Baum-Welch | Backpropagation + gradient descent |

---

## 2. Penjelasan code per bagian

### Setup
Library utama yang digunakan: `librosa` (membaca audio dan membuat mel spectrogram), `torch` (membangun dan melatih CNN), serta `scikit-learn` (split data dan evaluasi). `torch.manual_seed(42)` membuat hasil training bisa diulang pada komputer yang sama.

### Audio → log-mel spectrogram
Fungsi `extract_features(path)`:

1. `librosa.load(path, sr=8000)` membaca audio sebagai mono dan menyamakan sample rate ke 8 kHz.
2. `librosa.util.fix_length(audio, size=8000)` menyamakan panjang menjadi **1 detik**. Audio di dataset berdurasi 0,11–0,87 detik, sehingga semuanya cukup ditambah nol di bagian akhir. CNN membutuhkan ukuran input yang sama.
3. `melspectrogram(n_fft=256, hop_length=80, n_mels=40)` menghitung energi untuk setiap frame 32 ms dengan pergeseran 10 ms, lalu memetakannya ke 40 filter mel. Langkah ini sama dengan tahap *mel filterbank* pada MFCC.
4. `power_to_db` mengubah energi ke skala desibel (log), mirip cara telinga manusia mendengar.

Hasilnya, setiap audio menjadi matriks **(40 mel × 101 frame)**, yaitu `1 + 8000 / 80 = 101` frame.

### Demo konvolusi
Sel ini menunjukkan satu langkah CNN secara manual memakai `F.conv2d`, `F.relu`, dan `F.max_pool2d`. Filter `[-1, 0, 1]` bernilai positif saat energi **naik** dari kiri ke kanan, jadi filter ini mendeteksi *onset* suara. Setelah ReLU, hanya bagian onset yang tersisa. Max pooling mengecilkan ukuran dari 40×101 menjadi 20×50. Nilai dB digeser ke 0..80 agar *padding* nol di tepi berarti hening dan tidak memunculkan tepi palsu.

### Data latih dan uji
* Split **75% latih / 25% uji** (168 / 57 file) dengan `stratify` dan `random_state=42`, sama dengan Sesi 8, sehingga file uji kedua sesi identik.
* Normalisasi `(x - mean) / std` memakai statistik **data latih saja** agar informasi data uji tidak bocor ke training.
* `unsqueeze(1)` menambahkan dimensi *channel*: **(N, 1, 40, 101)**, seperti gambar grayscale. Format PyTorch adalah `(batch, channel, tinggi, lebar)`.
* `DataLoader(batch_size=16, shuffle=True)` membagi data latih ke dalam batch acak setiap epoch.

### Arsitektur model

```
Input            (1, 40, 101)
Conv block 1  →  (16, 20, 50)    Conv 3×3 → BatchNorm → ReLU → MaxPool 2×2
Conv block 2  →  (32, 10, 25)
Conv block 3  →  (64, 5, 12)
AdaptiveAvgPool → (64, 1, 1) → Flatten → 64 fitur
Dropout 0.3 → Linear → 14 skor (logits)
```

| Komponen | Fungsi |
| --- | --- |
| `Conv2d(kernel_size=3, padding=1)` | 3×3 filter; `padding=1` menjaga ukuran sebelum pooling. Jumlah filter bertambah 16 → 32 → 64 agar semakin banyak pola yang dapat dipelajari. |
| `BatchNorm2d` | Menormalkan output setiap layer agar training stabil dan cepat. |
| `MaxPool2d(2)` | Mengecilkan tinggi dan lebar menjadi setengah. |
| `AdaptiveAvgPool2d(1)` | Merata-ratakan setiap feature map menjadi satu angka, sehingga jumlah parameter jauh lebih kecil daripada langsung di-*flatten*. |
| `Dropout(0.3)` | Mematikan 30% neuron secara acak saat training untuk mengurangi overfitting pada dataset kecil. |
| `Linear(64, 14)` | Menghasilkan satu skor untuk setiap kata. |

Total parameter: **24.430**, cukup kecil untuk dilatih di CPU.

### Training
Setiap batch melewati empat langkah:

1. **Forward:** `logits = model(xb)`.
2. **Loss:** `CrossEntropyLoss`, yang sudah termasuk softmax. Nilainya kecil jika probabilitas kata yang benar tinggi.
3. **Backward:** `loss.backward()` menghitung gradien semua bobot, termasuk nilai filter konvolusi.
4. **Update:** `optimizer.step()` memperbarui bobot dengan **Adam** (`lr=0.003`). `optimizer.zero_grad()` menghapus gradien batch sebelumnya.

**`CosineAnnealingLR`** menurunkan learning rate secara perlahan dari 0,003 menuju 0 selama 60 epoch. Langkah besar di awal mempercepat belajar, sedangkan langkah kecil di akhir membuat bobot stabil. Saat materi ini disiapkan, training tanpa scheduler memberi akurasi uji yang sangat berubah-ubah antar-seed (51–93%). Dengan scheduler, hasilnya stabil di 91–96%.

`model.train()` mengaktifkan Dropout dan BatchNorm mode latih. Akurasi latih yang dicetak dihitung selama training dengan Dropout aktif, sehingga sedikit lebih rendah daripada akurasi model saat evaluasi.

### Evaluasi
`model.eval()` mematikan Dropout dan membuat BatchNorm memakai statistik hasil training. `torch.no_grad()` menonaktifkan perhitungan gradien karena tidak dibutuhkan saat prediksi. `argmax` memilih kata dengan skor tertinggi. Pada confusion matrix, **baris = aktual** dan **kolom = prediksi**; angka pada diagonal adalah jawaban benar.

### Simpan dan prediksi audio baru
File `model_sesi10.pt` menyimpan `state_dict` (bobot model), daftar kata, serta mean/std normalisasi. Semua informasi ini diperlukan agar audio baru diproses sama persis seperti data latih. Untuk memuat model, arsitektur dibuat ulang dengan `build_model`, lalu bobot dimasukkan dengan `load_state_dict`. Fungsi `predict_file` menerapkan softmax dan menampilkan 3 kata dengan probabilitas tertinggi.

---

## 3. Hasil

Sudah diuji **Run All** pada Python 3.12 (torch 2.14, CPU). Training 60 epoch selesai dalam kurang dari satu menit.

| Item | Hasil |
| --- | --- |
| Data | 225 rekaman, 14 kata; 168 latih, 57 uji |
| Akurasi uji CNN | **94,74%** (3 kesalahan: 2× `eye` → `cat`, 1× `fast` → `cat`) |
| Pembanding Sesi 8 (HMM-GMM, file uji sama) | 85,96% |
| Contoh prediksi `banana09.wav` | banana 74,5%, pineapple 10,5%, apple 7,8% |

Catatan membaca hasil:

* Data uji hanya 57 file, sehingga satu kesalahan mengubah akurasi sekitar 1,75%. Angka bisa berbeda sedikit pada komputer atau versi library lain. Pada 5 seed berbeda, akurasi berada di kisaran 91–96%.
* Probabilitas softmax adalah keyakinan model, **bukan jaminan benar**. Kata di luar 14 kata tetap akan dipaksa masuk ke salah satu label.
* Learning rate, jumlah epoch, dan scheduler dipilih saat menyiapkan materi. Untuk eksperimen sungguhan, pilih pengaturan dengan **validation set**, lalu gunakan test set hanya untuk evaluasi akhir.
* Model ini mengenali **satu kata per rekaman** (*isolated word recognition*), belum mentranskripsikan kalimat. Untuk kalimat dibutuhkan model sekuensial seperti CTC (lihat wav2vec di Sesi 5).

## 4. Latihan

1. Ganti `EPOCHS` menjadi 20, lalu bandingkan loss dan akurasinya. Apakah model *underfitting*?
2. Hapus `conv_block(32, 64)` dan ubah `nn.Linear(64, ...)` menjadi `nn.Linear(32, ...)`. Bagaimana pengaruhnya terhadap akurasi?
3. Ubah filter pada demo konvolusi menjadi `[[-1,-1,-1],[0,0,0],[1,1,1]]`. Pola apa yang sekarang terdeteksi? (Petunjuk: perubahan pada sumbu frekuensi.)
4. Rekam suara sendiri untuk salah satu dari 14 kata (WAV), lalu ganti `audio_baru` pada sel terakhir.

Setelah mengubah fitur atau arsitektur, jalankan ulang notebook dari atas agar model dilatih dan disimpan ulang. File `model_sesi10.pt` dibuat otomatis oleh sel terakhir. Muat hanya file model yang Anda buat sendiri atau percayai.

Referensi: [PyTorch — Conv2d](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html), [PyTorch — CosineAnnealingLR](https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html), [librosa — melspectrogram](https://librosa.org/doc/latest/generated/librosa.feature.melspectrogram.html).
