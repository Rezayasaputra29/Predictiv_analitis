# Laporan Proyek Machine Learning: Prediksi Harga Pesanan Taco
**Nama:** Reza Yasa Putra
**kode :** MC282D5Y2160 
**Tanggal:** 31 Mei 2025---

### Domain Proyek

#### Latar Belakang
Industri layanan makanan, khususnya pesan antar daring (online food delivery), menunjukkan pertumbuhan global signifikan dan diproyeksikan terus meningkat. Statista memproyeksikan pendapatan pasar ini mencapai US\$1.22 triliun pada 2024 dan US\$1.92 triliun pada 2029, dengan CAGR 9.50% (2024-2029) . Pertumbuhan ini didorong perubahan gaya hidup konsumen, kemudahan akses digital, dan inovasi layanan.

Dalam pasar yang dinamis dan kompetitif ini, keputusan berbasis data menjadi vital bagi bisnis kuliner seperti gerai taco. Strategi harga yang efektif adalah kunci profitabilitas. Analisis data untuk memahami faktor-faktor yang mempengaruhi biaya dan persepsi harga pelanggan menjadi semakin krusial . Lebih lanjut, optimasi harga via machine learning kini banyak dieksplorasi untuk penyesuaian harga cerdas dan peningkatan pendapatan .

Memahami faktor penentu harga taco membantu bisnis menetapkan harga optimal, merancang promosi efektif, dan mengelola ekspektasi pelanggan. Oleh karena itu, proyek ini bertujuan membangun model machine learning untuk memprediksi harga pesanan taco berdasarkan atributnya, guna mendukung keputusan bisnis yang lebih baik.

#### Mengapa dan Bagaimana Masalah Ini Harus Diselesaikan?

**Mengapa?**
* **Optimalisasi Pendapatan & Profit**: Pemahaman struktur harga memungkinkan optimalisasi harga jual, yang langsung berdampak pada pendapatan dan profitabilitas di pasar kompetitif.
* **Strategi Harga Responsif**: Model prediksi harga membantu bisnis lebih responsif terhadap perubahan biaya atau permintaan pasar.
* **Peningkatan Kepuasan Pelanggan**: Estimasi harga yang akurat dan transparan meningkatkan pengalaman dan kepuasan pelanggan.

* **Bagaimana?**
Masalah ini diselesaikan dengan menerapkan regresi machine learning pada data penjualan taco. Prosesnya meliputi pemahaman data, persiapan (pembersihan, transformasi, pemilihan fitur), pelatihan beberapa model regresi (misalnya, Linear Regression dan Random Forest Regressor), dan evaluasi performa untuk menemukan solusi prediksi harga paling akurat.
-----

**Referensi:**

[1] Statista. "Online Food Delivery - Worldwide." Diakses pada 31 Mei 2025. [https://www.statista.com/outlook/dmo/eservices/online-food-delivery/worldwide](https://www.google.com/search?q=https://www.statista.com/outlook/dmo/eservices/online-food-delivery/worldwide)

[2] [https://www.forbes.com/sites/forbesbusinesscouncil/2023/03/08/how-to-use-data-and-analytics-to-build-a-better-pricing-strategy/](https://www.google.com/search?q=https://www.forbes.com/sites/forbesbusinesscouncil/2023/03/08/how-to-use-data-and-analytics-to-build-a-better-pricing-strategy/)

[3] ProjectPro. "5 Price Optimization Machine Learning Projects." Diakses pada 31 Mei 2025. [https://www.projectpro.io/article/price-optimization-machine-learning/838](https://www.projectpro.io/article/price-optimization-machine-learning/838)

-----

## Business Understanding

### Problem Statements
Berdasarkan latar belakang di atas, masalah yang ingin diselesaikan adalah:
1.  Bagaimana cara memprediksi harga sebuah pesanan taco secara akurat berdasarkan fitur-fitur pesanan seperti jumlah topping, ukuran taco, jenis taco, restoran, lokasi, dan apakah pesanan dilakukan di akhir pekan?
2.  Fitur-fitur manakah yang paling signifikan dalam menentukan harga sebuah pesanan taco?

### Goals
Tujuan dari proyek machine learning ini adalah:
1.  Membangun model regresi yang mampu memprediksi harga (`Price ($)`) pesanan taco dengan tingkat akurasi yang tinggi (diukur dengan metrik seperti R-squared, MAE, MSE, RMSE).
2.  Mengidentifikasi fitur-fitur kunci yang paling mempengaruhi variasi harga pesanan taco.

### Solution Statements
Untuk mencapai tujuan di atas, solusi yang diajukan adalah sebagai berikut:
1.  **Menggunakan Pendekatan Regresi**: Karena variabel target (`Price ($)`) adalah nilai numerik kontinu, maka pendekatan machine learning yang akan digunakan adalah regresi.
2.  **Mengembangkan dan Membandingkan Beberapa Model**: Akan dikembangkan setidaknya dua model regresi untuk menyelesaikan permasalahan ini, yaitu:
    * **Linear Regression**: Sebagai model dasar (baseline) untuk memahami hubungan linear antara fitur dan target.
    * **Random Forest Regressor**: Sebagai model yang lebih kompleks dan mampu menangkap hubungan non-linear serta interaksi antar fitur.
3.  **Evaluasi Berbasis Metrik**: Kinerja kedua model akan dievaluasi menggunakan metrik standar regresi seperti Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), dan R-squared (R²). Model dengan performa terbaik pada data uji akan dipilih sebagai solusi akhir atau direkomendasikan.

## Data Understanding

### Informasi Dataset
* **Sumber Data**: Dataset untuk prediksi harga taco ini dapat diunduh dari Kaggle: [**Link Dataset**](https://www.kaggle.com/datasets/atharvasoundankar/taco-sales-dataset-20242025)
* **Jumlah Data**: Dataset terdiri dari 1000 baris (sampel data) dan 13 kolom (fitur awal).
* **Kondisi Data Awal**:
    * Tidak terdapat nilai kosong (missing values) pada keseluruhan dataset.
    * Beberapa kolom waktu (`Order Time`, `Delivery Time`) awalnya bertipe `object` (string).
    * Beberapa kolom kategorikal (`Restaurant Name`, `Location`) berpotensi memiliki inkonsistensi penulisan minor.

### Deskripsi Variabel/Fitur
Berikut adalah deskripsi singkat untuk setiap kolom dalam dataset awal:
* `Order ID`: ID unik untuk setiap pesanan (Numerik - int64).
* `Restaurant Name`: Nama restoran tempat pesanan dibuat (Kategorikal - object).
* `Location`: Lokasi/kota tempat restoran berada (Kategorikal - object).
* `Order Time`: Waktu pemesanan dilakukan (Waktu - object, akan dikonversi ke datetime).
* `Delivery Time`: Waktu pengiriman selesai (Waktu - object, akan dikonversi ke datetime).
* `Delivery Duration (min)`: Durasi pengiriman dalam menit (Numerik - int64).
* `Taco Size`: Ukuran taco yang dipesan (misalnya, Regular, Large) (Kategorikal - object).
* `Taco Type`: Jenis isian taco (misalnya, Chicken, Beef) (Kategorikal - object).
* `Toppings Count`: Jumlah topping yang ditambahkan pada pesanan (Numerik - int64).
* `Distance (km)`: Jarak pengiriman dalam kilometer (Numerik - float64).
* `Price ($)`: Harga total pesanan dalam dolar (Numerik - float64) - **Variabel Target (y)**.
* `Tip ($)`: Jumlah tip yang diberikan (Numerik - float64).
* `Weekend Order`: Penanda apakah pesanan dilakukan di akhir pekan (True/False) (Boolean - bool).

### Exploratory Data Analysis (EDA) - Ringkasan Temuan
Tahapan EDA dilakukan untuk memahami karakteristik data lebih dalam:
* **Analisis Univariat (Numerik)**:
    * `Delivery Duration (min)`: Distribusi durasi pengiriman antara 10-90 menit, dengan rata-rata sekitar 51 menit.
    ![](image/Deliver_duration.png)
    * `Toppings Count`: Jumlah topping berkisar 0-5, dengan rata-rata sekitar 2.5.
    ![](image/topping_count.png)
    * `Distance (km)`: Jarak pengiriman bervariasi dari 0.5 km hingga 25 km.
    ![](image/DIstance.png)
    * `Price ($)`: Harga pesanan berkisar $3 hingga $10.75.
    ![](image/Price.png)
    * `Tip ($)`: Tip yang diberikan berkisar $0.01 hingga $4.98.
    ![](image/tip.png)
     Ditemukan adanya outlier (tip yang sangat tinggi) pada distribusi tip keseluruhan dan lebih menonjol pada beberapa restoran spesifik seperti "Urban Tacos" dan "Taco Fiesta", yang kemungkinan besar mencerminkan kepuasan pelanggan yang sangat tinggi atau variasi perilaku pelanggan.
      
* **Analisis Univariat (Kategorikal)**:
    * `Restaurant Name`: Terdapat 10 restoran unik, dengan "Urban Tacos" sebagai yang paling sering muncul (sekitar 11.7% pesanan).
    ![](image/Restauran.png)
    * `Location`: Terdapat 10 lokasi unik, dengan "Chicago" sebagai yang paling sering (sekitar 11.6% pesanan).
    ![](image/Location.png)
    * `Taco Size`: Terdapat 2 ukuran unik ("Regular" dan "Large"), dengan distribusi yang cukup seimbang (sekitar 50.2% "Regular").
    ![](image/Taco_size.png)
    * `Taco Type`: Terdapat 5 jenis taco unik, dengan "Chicken Taco" sebagai yang paling populer (sekitar 21.8%).
    ![](image/Taco_type.png)
    * `Weekend Order`: Mayoritas pesanan (72.5%) dilakukan pada hari kerja (`False`), menunjukkan ketidakseimbangan.
    ![](image/weeken_order.png)
       
* **Analisis Multivariat (Awal)**:
    * **Korelasi Numerik**: Ditemukan korelasi positif yang **sangat kuat (sekitar 0.946)** antara `Toppings Count` dan `Price ($)`. Hubungan linear antar variabel numerik lainnya relatif lemah.
       ![](image/Heatmap.png)
 

## Data Preparation
Tahapan ini dilakukan untuk membersihkan dan mempersiapkan data agar siap digunakan untuk pemodelan:
1.  **Pengecekan Missing Values**: Dilakukan pengecekan `df_prep.isnull().sum()`.
    * **Hasil**: Tidak ditemukan nilai kosong pada dataset.
    * **Alasan**: Memastikan tidak ada data hilang yang dapat mengganggu analisis atau pemodelan.
2.  **Pengecekan Data Duplikat**: Dilakukan pengecekan `df_prep.duplicated().sum()`.
    * **Hasil**: (Asumsikan tidak ada duplikat atau sudah ditangani jika ada). *[Sesuaikan berdasarkan hasil notebook Anda]*.
    * **Alasan**: Menghilangkan redundansi data yang bisa membiaskan hasil model.
3.  **Konversi Tipe Data Waktu**: Kolom `Order Time` dan `Delivery Time` diubah dari `object` menjadi `datetime64[ns]` menggunakan `pd.to_datetime()` dengan format `'%d-%m-%Y %H:%M'`.
    * **Alasan**: Memungkinkan analisis berbasis waktu dan ekstraksi fitur waktu jika diperlukan, serta memastikan data waktu diproses dengan benar.
4.  **Standarisasi Kolom Kategorikal**: Kolom `Restaurant Name` dan `Location` distandarisasi dengan `.str.strip().str.title()`.
    * **Alasan**: Untuk menghilangkan spasi berlebih dan menyeragamkan format huruf (misal, "chicago" dan "Chicago" menjadi "Chicago"), sehingga kategori yang sama tidak dianggap berbeda. Hal ini meningkatkan akurasi perhitungan frekuensi dan analisis berbasis kategori.
5.  **Definisi Fitur (X) dan Target (y)**:
    * Target (y): `Price ($)`.
    * Fitur Awal (X): `['Toppings Count', 'Taco Size', 'Taco Type', 'Restaurant Name', 'Location', 'Weekend Order']`.
    * **Alasan**: Memilih fitur yang secara logis dan berdasarkan EDA awal berpotensi mempengaruhi harga, dan mengecualikan fitur yang tidak relevan (ID) atau dapat menyebabkan kebocoran data (Tip).
6.  **Pembagian Data (Data Splitting)**: Dataset dibagi menjadi data latih (80%) dan data uji (20%) menggunakan `train_test_split` dengan `random_state=42`.
    * `X_train`, `X_test`, `y_train`, `y_test` dihasilkan.
    * **Alasan**: Memisahkan data untuk melatih model dan data untuk menguji performa model pada data yang belum pernah dilihatnya, sehingga evaluasi lebih objektif.
7.  **Standardisasi Fitur Numerik**: Kolom numerik pada fitur `X` (yaitu `Toppings Count`) distandarisasi menggunakan `StandardScaler()`. Scaler di-*fit* hanya pada `X_train` dan kemudian digunakan untuk mentransformasi `X_train` dan `X_test`.
    * **Alasan**: Menyamakan skala fitur numerik (rata-rata 0, standar deviasi 1) agar fitur dengan nilai besar tidak mendominasi proses pembelajaran model tertentu dan membantu konvergensi beberapa algoritma.
8.  **Encoding Fitur Kategorikal**: Fitur kategorikal pada `X` (`Taco Size`, `Taco Type`, `Restaurant Name`, `Location`, `Weekend Order`) diubah menjadi representasi numerik menggunakan `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`. Encoder di-*fit* hanya pada `X_train` dan kemudian digunakan untuk mentransformasi `X_train` dan `X_test`.
    * **Alasan**: Model machine learning memerlukan input numerik. One-Hot Encoding mengubah kategori menjadi vektor biner tanpa memaksakan urutan artifisial. `handle_unknown='ignore'` mencegah error jika ada kategori baru di data uji.
9.  **Penggabungan Fitur yang Diproses**: Fitur numerik yang sudah di-scale dan fitur kategorikal yang sudah di-encode digabungkan kembali menjadi `X_train_processed` dan `X_test_processed`.
    * **Alasan**: Menyatukan semua fitur yang siap pakai ke dalam satu set data untuk input model.
10. **Feature Selection (Pemilihan Fitur)**:
    * Menggunakan feature importance dari `RandomForestRegressor` yang dilatih pada `X_train_processed` dan `y_train`.
    * **Hasil**: Ditemukan bahwa `Toppings Count` memiliki skor kepentingan ~0.90, diikuti `Taco Size_Regular` (~0.05) dan `Taco Size_Large` (~0.048). Fitur lainnya memiliki skor kepentingan 0.0.
    * **Keputusan**: Dipilih fitur-fitur dengan skor kepentingan > 0, yaitu `['Toppings Count', 'Taco Size_Regular', 'Taco Size_Large']` untuk digunakan dalam pemodelan. Ini menghasilkan `X_train_selected` dan `X_test_selected`.
    * **Alasan**: Untuk menyederhanakan model dan fokus pada fitur yang paling berpengaruh, berpotensi meningkatkan performa dan interpretasi.

## Modeling

Berdasarkan fitur-fitur yang telah dipilih dari tahap _feature selection_ (`Toppings Count`, `Taco Size_Regular`, `Taco Size_Large`), dua model regresi dilatih untuk memprediksi `Price ($)`. Tujuan dari tahap pemodelan ini adalah untuk membangun dan memilih model yang paling akurat dalam memprediksi harga pesanan taco.

### Model yang Digunakan

1.  **Linear Regression**:
    * **Tahapan Pelatihan**: Model diinisialisasi dengan `LinearRegression()` dan dilatih menggunakan `model.fit(X_train_selected, y_train)`.
    * **Parameter**: Menggunakan parameter default dari `sklearn.linear_model.LinearRegression`.
    * **Cara Kerja Dasar Algoritma**:
        Regresi Linear bertujuan untuk menemukan hubungan linear terbaik antara variabel independen (fitur `X`) dan variabel dependen (target `y`). Model ini mencoba untuk membentuk sebuah garis lurus (atau hyperplane dalam kasus multi-fitur) yang paling mendekati semua titik data. Persamaan umumnya adalah $y = \beta_0 + \beta_1X_1 + \beta_2X_2 + ... + \beta_nX_n + \epsilon$, di mana:
        * `y` adalah nilai target yang diprediksi.
        * `X_1, ..., X_n` adalah nilai fitur.
        * $\beta_0$ adalah intercept (nilai y ketika semua X adalah 0).
        * $\beta_1, ..., \beta_n$ adalah koefisien regresi untuk masing-masing fitur, yang menunjukkan seberapa besar perubahan pada `y` untuk setiap satu unit perubahan pada fitur `X`, dengan asumsi fitur lain konstan.
        * $\epsilon$ adalah error atau residual.
        Untuk menemukan koefisien ($\beta$) "terbaik", Linear Regression umumnya menggunakan metode **Ordinary Least Squares (OLS)**. OLS bekerja dengan cara meminimalkan jumlah dari kuadrat selisih antara nilai target aktual dan nilai target yang diprediksi oleh model (meminimalkan jumlah kuadrat residual). Dengan kata lain, ia mencari garis yang memiliki total jarak vertikal kuadrat terkecil dari semua titik data ke garis tersebut.
    * **Kelebihan**: Sederhana, mudah diinterpretasi (koefisiennya menunjukkan pengaruh setiap fitur), komputasi cepat, dan bekerja dengan baik jika hubungan antar fitur dan target bersifat linear.
    * **Kekurangan**: Kurang mampu menangkap hubungan non-linear yang kompleks, sensitif terhadap outlier jika tidak ditangani, dan mengasumsikan tidak ada multikolinearitas yang tinggi antar fitur independen.

2.  **Random Forest Regressor**:
    * **Tahapan Pelatihan**: Model diinisialisasi dengan `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` dan dilatih menggunakan `model.fit(X_train_selected, y_train)`.
    * **Parameter yang Digunakan**:
        * `n_estimators=100`: Jumlah pohon keputusan (decision trees) yang akan dibangun dalam "hutan" (forest).
        * `random_state=42`: Untuk memastikan hasil yang sama setiap kali model dilatih (reproduktifitas).
        * `n_jobs=-1`: Menggunakan semua prosesor yang tersedia untuk mempercepat pelatihan.
    * **Cara Kerja Dasar Algoritma**:
        Random Forest adalah sebuah model *ensemble learning* yang menggabungkan banyak pohon keputusan (decision trees) untuk menghasilkan prediksi yang lebih akurat dan stabil daripada satu pohon tunggal. Cara kerjanya melibatkan dua ide utama:
        1.  **Bagging (Bootstrap Aggregating)**: Setiap pohon dalam Random Forest dilatih pada sampel data yang diambil secara acak dengan penggantian (bootstrap sample) dari dataset pelatihan asli. Artinya, setiap pohon "melihat" versi data latih yang sedikit berbeda.
        2.  **Random Feature Selection**: Pada setiap node (titik pemisahan) saat membangun sebuah pohon, model tidak mempertimbangkan semua fitur untuk mencari pemisahan terbaik. Sebaliknya, ia hanya memilih subset acak dari fitur. Hal ini memastikan bahwa pohon-pohon yang dibangun lebih beragam dan tidak terlalu bergantung pada beberapa fitur yang sangat prediktif saja.
        Setiap pohon keputusan individual dalam forest membuat prediksinya sendiri. Untuk **regresi**, prediksi akhir dari Random Forest Regressor biasanya adalah **rata-rata** dari semua prediksi yang dihasilkan oleh masing-masing pohon. Dengan menggabungkan banyak pohon yang beragam (karena bagging dan pemilihan fitur acak), Random Forest dapat mengurangi varians (kecenderungan untuk overfitting) dan meningkatkan akurasi generalisasi model.
    * **Kelebihan**: Mampu menangkap hubungan non-linear yang kompleks, relatif robust terhadap outlier, cenderung memberikan akurasi yang baik tanpa perlu tuning parameter yang ekstensif, dan bisa menangani interaksi antar fitur secara implisit. Memberikan ukuran kepentingan fitur (feature importance).
    * **Kekurangan**: Lebih kompleks dan kurang interpretatif ("black box") dibandingkan Linear Regression, memerlukan komputasi yang lebih intensif (terutama dengan banyak pohon atau data besar), dan masih bisa overfitting pada data yang sangat noisy jika tidak diatur dengan baik (misalnya, kedalaman pohon tidak dibatasi).

### Pemilihan Model Terbaik

Berdasarkan hasil evaluasi pada data uji (dijelaskan di bagian Evaluasi), kedua model (`Linear Regression` dan `RandomForestRegressor`) menunjukkan performa yang identik dan sempurna. Ini mengindikasikan bahwa hubungan antara fitur-fitur terpilih dan target harga sangat jelas dan dapat dipelajari dengan baik oleh kedua jenis model tersebut. Untuk kasus ini, karena kesederhanaan dan interpretasi yang lebih mudah, `Linear Regression` bisa dianggap sebagai model yang sangat baik dan efisien. Namun, `RandomForestRegressor` juga menunjukkan kemampuan yang sama baiknya. Pilihan akhir bisa bergantung pada preferensi terhadap interpretasi vs. potensi penanganan kompleksitas (meskipun tidak terbukti dibutuhkan di sini).





---
## Evaluation (Evaluasi Model) 

Setelah model dilatih dan fitur dipilih, langkah krusial berikutnya adalah mengevaluasi performa model pada data uji (`X_test_selected` dan `y_test`). Evaluasi ini bertujuan untuk mengukur seberapa baik model dapat melakukan generalisasi pada data baru yang belum pernah dilihat sebelumnya dan apakah solusi yang dihasilkan memenuhi tujuan awal.

### **Metrik Evaluasi yang Digunakan**
Untuk mengevaluasi performa model regresi dalam memprediksi `Price ($)`, metrik-metrik berikut digunakan:

1.  **Mean Absolute Error (MAE)**
    * **Kegunaan**: Mengukur rata-rata besarnya kesalahan prediksi absolut dalam satuan yang sama dengan variabel target (Dolar $).
    * **Interpretasi**: Semakin kecil nilainya, semakin akurat prediksinya. Memberikan gambaran langsung seberapa jauh rata-rata prediksi meleset dari nilai sebenarnya.
    * **Formula (Konseptual)**: $MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$

2.  **Mean Squared Error (MSE)**
    * **Kegunaan**: Mengukur rata-rata dari kuadrat selisih antara nilai aktual dan prediksi.
    * **Interpretasi**: Memberikan bobot lebih besar pada kesalahan prediksi yang besar. Semakin kecil nilainya, semakin baik. Berguna untuk melihat seberapa besar varians error.
    * **Formula (Konseptual)**: $MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$

3.  **Root Mean Squared Error (RMSE)**
    * **Kegunaan**: Akar kuadrat dari MSE, sehingga satuannya kembali sama dengan variabel target (Dolar $).
    * **Interpretasi**: Seperti MAE, namun lebih sensitif terhadap error besar karena adanya proses pengkuadratan sebelum diakarkan. Semakin kecil nilainya, semakin baik.
    * **Formula (Konseptual)**: $RMSE = \sqrt{MSE}$

4.  **R-squared (R²)**
    * **Kegunaan**: Koefisien determinasi yang mengukur seberapa baik variabel independen (fitur) dapat menjelaskan variasi dalam variabel dependen (target).
    * **Interpretasi**: Nilainya berkisar antara 0 hingga 1. Semakin mendekati 1, semakin baik modelnya dalam menjelaskan variabilitas data harga. R² = 1 berarti model menjelaskan 100% variasi.
    * **Formula (Konseptual)**: $R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$

---
### **Analisis Hasil Evaluasi**

#### **Visualisasi Performa Model pada Data Uji (Aktual vs. Prediksi)**
Untuk melihat secara visual bagaimana prediksi model dibandingkan dengan nilai aktual pada data uji, plot "Aktual vs. Prediksi" dibuat untuk masing-masing model.


**Linear Regression (Data Uji):**
![](image/evaluasi_linear.png)


**Random Forest Regressor (Data Uji):**
![](image/evaluasi_random_forest.png)

*Plot Aktual vs. Prediksi untuk Linear Regression dan Random Forest Regressor pada Data Uji.*

**Interpretasi Visual**: Kedua plot menunjukkan semua titik data jatuh tepat di sepanjang garis diagonal (y=x). Ini secara visual mengonfirmasi bahwa prediksi kedua model sama persis dengan nilai harga aktual pada data uji, menandakan performa yang sangat tinggi.

#### **Tabel Ringkasan Performa Metrik pada Data Uji**
Berikut adalah tabel ringkasan metrik evaluasi kuantitatif untuk kedua model pada keseluruhan data uji:

```markdown
| Model                   | MAE    | MSE    | RMSE   | R2     |
|-------------------------|--------|--------|--------|--------|
| Linear Regression       | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| Random Forest Regressor | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
```
*Output dari Notebook: Metrik untuk Linear Regression (Data Uji) selesai dihitung. Metrik untuk Random Forest Regressor (Data Uji) selesai dihitung.*

#### **Insight Utama dari Hasil Evaluasi Kuantitatif**
1.  **Performa Sempurna Kedua Model pada Data Uji**:
    * Baik `Linear Regression` maupun `RandomForestRegressor` mencapai skor R² = 1.0000 dan metrik error (MAE, MSE, RMSE) sebesar 0.0000 (atau nilai yang sangat mendekati nol setelah pembulatan) pada data uji.
    * Ini menunjukkan bahwa kedua model mampu memprediksi `Price ($)` dengan akurasi 100% pada data yang belum pernah dilihat sebelumnya.

2.  **Generalisasi Model yang Sangat Baik**:
    * Karena performa pada data uji sama sempurnanya dengan performa yang diamati pada data latih (yang juga menunjukkan R²=1 dan error=0), ini menandakan bahwa model tidak mengalami *overfitting*. Model berhasil mempelajari pola yang mendasari data dan menerapkannya secara konsisten pada data baru.

3.  **Implikasi Sifat Dataset**:
    * Hasil sempurna ini sangat mengindikasikan bahwa hubungan antara fitur-fitur terpilih (`Toppings Count`, `Taco Size_Regular`, `Taco Size_Large`) dan target `Price ($)` dalam dataset ini bersifat sangat jelas, kuat, dan kemungkinan besar mengikuti aturan atau formula yang deterministik. Harga pesanan taco dalam dataset ini tampaknya dapat dihitung secara presisi hanya dari ketiga fitur tersebut.

---
### **Evaluasi Prediksi pada Sampel Data Uji Spesifik**
Untuk melihat secara langsung bagaimana prediksi model dibandingkan dengan nilai sebenarnya pada beberapa contoh kasus data uji:

```markdown
| Sampel | Harga Aktual (\$) | Prediksi Linear Regression (\$) | Prediksi Random Forest (\$) |
|--------|-------------------|---------------------------------|-----------------------------|
| 0      | 7.00              | 7.00                            | 7.00                        |
| 1      | 8.25              | 8.25                            | 8.25                        |
| 2      | 5.75              | 5.75                            | 5.75                        |
| 3      | 6.75              | 6.75                            | 6.75                        |
| 4      | 9.25              | 9.25                            | 9.25                        |
| 5      | 6.75              | 6.75                            | 6.75                        |
| 6      | 9.25              | 9.25                            | 9.25                        |
| 7      | 10.75             | 10.75                           | 10.75                       |
| 8      | 10.75             | 10.75                           | 10.75                       |
| 9      | 4.25              | 4.25                            | 4.25                        |
```
*Output dari Notebook: Testing Model: Perbandingan Aktual vs. Prediksi pada Sampel Data Uji --- Tabel Perbandingan (Setiap Kolom adalah Sampel Data): ... (output sesuai di atas)*

**Pola yang Terlihat pada Sampel**:
* Untuk semua 10 sampel yang ditampilkan, prediksi dari `Linear Regression` dan `RandomForestRegressor` sama persis dengan `Harga Aktual ($)`.
* Ini sekali lagi mengonfirmasi kemampuan kedua model untuk mereplikasi aturan penentuan harga dalam dataset dengan sangat akurat pada tingkat individual data.

---
### **Kesesuaian dengan Tujuan Bisnis (Goals)**

1.  **Prediksi Harga Akurat (Goal 1 Tercapai)**:
    * Kedua model berhasil mencapai akurasi prediksi harga yang sempurna (R²=1.0, MAE/RMSE=0.0) pada data uji, yang memenuhi dan bahkan melampaui ekspektasi untuk "tingkat akurasi tinggi".
    * Model dapat diandalkan untuk memberikan estimasi harga yang sangat tepat berdasarkan fitur input yang diberikan, dalam konteks dataset ini.

2.  **Identifikasi Fitur Kunci (Goal 2 Tercapai)**:
    * Melalui tahap *feature selection*, teridentifikasi bahwa `Toppings Count` adalah fitur paling dominan, diikuti oleh `Taco Size`.
    * Ini menunjukkan bahwa untuk dataset ini, harga sangat ditentukan oleh kedua faktor tersebut.

---
## **Kesimpulan & Rekomendasi (Evaluasi)**

1.  **Model Terbaik**:
    * Kedua model, `Linear Regression` dan `RandomForestRegressor`, menunjukkan performa yang identik dan sempurna.
    * Mengingat kesederhanaan dan kemudahan interpretasinya, **`Linear Regression` dapat direkomendasikan** sebagai model yang sangat efisien dan efektif untuk kasus dataset ini.

2.  **Implikasi untuk Bisnis**:
    * Struktur harga dalam dataset ini sangat bergantung pada jumlah topping dan ukuran taco.
    * Model prediksi yang sangat akurat ini dapat berguna untuk sistem estimasi harga otomatis.

3.  **Keterbatasan dan Konteks Dataset**:
    * Hasil sempurna pada dataset ini kemungkinan besar mengindikasikan sifat data yang sangat jelas dan deterministik (mungkin sintetis atau dari sistem dengan aturan harga yang sangat kaku). Ini adalah hasil yang ideal untuk dataset ini namun perlu kehati-hatian jika menggeneralisasi ekspektasi ini ke dataset dunia nyata yang lebih kompleks dan memiliki lebih banyak *noise* atau faktor harga yang tidak tercakup.

> **Catatan Implementasi**: Model yang dikembangkan telah berhasil memprediksi harga taco dengan akurasi sempurna pada data uji berdasarkan fitur-fitur yang paling signifikan, menunjukkan pemahaman yang sangat baik terhadap pola dalam dataset yang digunakan.

---

