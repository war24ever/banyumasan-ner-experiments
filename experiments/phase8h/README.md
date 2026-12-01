# NER Banyumasan — Phase 8H Final Locked Test

Paket ini menjalankan evaluasi final dua metode yang telah dibekukan pada Phase 8G:

1. `gold_only` — supervised control;
2. `gb_plst` — Gold-Balanced Partial-Label Self-Training.

Masing-masing dijalankan pada seed 13, 21, 42, 87, dan 100. Total 10 run berpasangan.

## Peringatan metodologis

Menjalankan sel training pertama akan membuka locked test secara resmi dan membuat `TEST_OPENING_RECORD.json`. Sesudah itu tidak boleh ada tuning, penggantian metode, perubahan seed, atau penghapusan run berdasarkan hasil test. Jika GB-PLST tidak unggul, hasil tersebut tetap menjadi hasil final yang harus dilaporkan.

## Cara menjalankan di Google Colab

1. Unduh dan ekstrak ZIP paket ini.
2. Unggah `notebooks/NER_Banyumasan_08H_Final_Locked_Test_Colab.ipynb` ke Google Colab.
3. Aktifkan GPU melalui **Runtime → Change runtime type → T4 GPU** atau GPU berbayar yang tersedia.
4. Jalankan sel 1 sampai 5 secara berurutan.
5. Baca ringkasan kunci metode pada sel 5. Jika sudah siap membuka test, ubah `I_UNDERSTAND_TEST_WILL_BE_OPENED = True`.
6. Jalankan sel 6. Secara default hanya satu run dikerjakan dan langsung disimpan permanen ke Google Drive.
7. Pada sesi berikutnya, ulangi sel 1–6. Run yang sudah lengkap akan dilewati; run parsial dilanjutkan dari checkpoint.
8. Setelah status mencapai 10/10, jalankan sel agregasi.
9. Jalankan sel terakhir untuk membuat dan mengunduh `NER_Banyumasan_Phase8H_Results.zip`.

Lokasi hasil permanen:

`MyDrive/NER_Banyumasan/phase8h_final_locked_test_v1`

Pada T4, perkiraan berdasarkan run Phase 8G adalah sekitar 6–10 menit per run, atau sekitar 1–2 jam GPU untuk seluruh 10 run, di luar waktu instalasi dan antrean runtime.

## Validasi otomatis

Sebelum training, program memeriksa hash:

- GOLD train;
- validation;
- pseudo-label primer;
- locked test;
- daftar kondisi dan seed pada `FINAL_METHOD_LOCK.json`.

Run hanya dianggap lengkap jika prediksi validation dan test, metrik, riwayat training, confusion matrix, ROC-AUC, diagnostik token, serta marker penyelesaian tersedia dan konsisten.

## Keluaran agregasi

- `phase8h_all_runs.csv`;
- `phase8h_summary_mean_ci95.csv`;
- `phase8h_paired_test.csv`;
- `phase8h_paired_seed_differences.csv`;
- `PHASE8H_FINAL_SUMMARY.json`;
- pooled confusion matrix kedua kondisi;
- grafik micro-F1 per seed dan mean 95% CI;
- seluruh prediksi test untuk audit dan analisis error.

Metrik primer adalah strict entity-level micro-F1. ROC-AUC token-level tidak boleh menggantikan strict entity-level evaluation.
