import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- 1. Memuat Data ---
# Ganti 'data_jenisobat.xlsx' jika nama file Anda berbeda
try:
    df = pd.read_excel('data_jenisobat.xlsx')
except FileNotFoundError:
    print("Error: File 'data_jenisobat.xlsx' tidak ditemukan.")
    # Jika file tidak ada, kode akan berhenti. 
    # Pastikan file Excel Anda ada di folder yang sama.
    exit()

print("Data Awal (5 baris pertama):")
print(df.head())
print("-" * 30)

# --- 2. Persiapan Data (Preprocessing) ---

# Buang kolom 'No' karena tidak relevan
if 'No' in df.columns:
    df = df.drop('No', axis=1)

# Cek kolom 'Jenis_Obat'. Jika semua nilainya sama ('Analgesik'),
# kolom ini tidak membantu klasifikasi dan bisa dibuang.
if 'Jenis_Obat' in df.columns and df['Jenis_Obat'].nunique() == 1:
    print("Kolom 'Jenis_Obat' hanya punya 1 nilai, membuang kolom...")
    df = df.drop('Jenis_Obat', axis=1)

# Tentukan Fitur (X) dan Target (y)
# Kita akan memprediksi 'Efek_Samping_Utama'
X = df.drop('Efek_Samping_Utama', axis=1)
y = df['Efek_Samping_Utama']

# --- Encoding ---

# a. Encoding Fitur Kategorikal (X) menggunakan One-Hot Encoding
# Kolom numerik akan diabaikan oleh get_dummies dan tetap utuh
categorical_features = ['Nama_Obat', 'Bentuk_Obat', 'Jenis_Obat']
# Filter fitur kategorikal yang ada di X
valid_categorical_features = [col for col in categorical_features if col in X.columns]

X_encoded = pd.get_dummies(X, columns=valid_categorical_features, drop_first=True)
print(f"Data X setelah di-encode (memiliki {X_encoded.shape[1]} fitur):")
print(X_encoded.head())
print("-" * 30)

# b. Encoding Target (y) menggunakan Label Encoding
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Simpan pemetaan label untuk laporan nanti
label_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
print("Pemetaan Label Target (y):")
print(label_mapping)
print("-" * 30)

# --- 3. Membagi Data (Train-Test Split) ---
# Kita gunakan 30% data untuk testing
# stratify=y penting agar proporsi kelas efek samping di train dan test sama
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
)

# --- 4. Feature Scaling (SANGAT PENTING untuk KNN) ---
# Kita "fit" scaler HANYA pada data latih (X_train)
# lalu menggunakan scaler yang sama untuk "transform" X_train dan X_test
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 5. Membangun dan Melatih Model KNN ---
# Kita mulai dengan k=5 sebagai tebakan awal yang umum
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

# --- 6. Evaluasi Model ---
y_pred = knn.predict(X_test_scaled)

# Ubah kembali prediksi angka menjadi label teks
y_pred_labels = le.inverse_transform(y_pred)
y_test_labels = le.inverse_transform(y_test)

print(f"--- Hasil Evaluasi Model KNN (k={k}) ---")

# a. Akurasi
accuracy = accuracy_score(y_test, y_pred)
print(f"Akurasi: {accuracy * 100:.2f}%")

# b. Classification Report (Precision, Recall, F1-Score)
# zero_division=0 untuk menangani kelas yang tidak ada di data tes (karena data kecil)
print("\nClassification Report:")
print(classification_report(y_test_labels, y_pred_labels, zero_division=0))

# c. Confusion Matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_labels, y_pred_labels, labels=le.classes_)
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# --- 7. (Opsional) Mencari Nilai 'k' Terbaik ---
# Kita bisa menguji beberapa nilai k untuk melihat mana yang paling akurat
error_rate = []
k_range = range(1, 15) # Tes k dari 1 sampai 14

# Data Anda sangat kecil, jadi k maks tidak boleh terlalu besar
# Batasi k maksimal setengah dari jumlah data latih
max_k = min(15, int(len(X_train) / 2))
if max_k < 2: max_k = 2 # pastikan minimal k=1 dievaluasi
k_range = range(1, max_k)


for i in k_range:
    knn_loop = KNeighborsClassifier(n_neighbors=i)
    knn_loop.fit(X_train_scaled, y_train)
    pred_i = knn_loop.predict(X_test_scaled)
    # Rata-rata error (kebalikan dari akurasi)
    error_rate.append(np.mean(pred_i != y_test))

plt.figure(figsize=(10, 6))
plt.plot(k_range, error_rate, color='blue', linestyle='dashed', 
         marker='o', markerfacecolor='red', markersize=10)
plt.title('Error Rate vs. Nilai K')
plt.xlabel('K')
plt.ylabel('Error Rate')
plt.grid(True)
plt.show()

print("Script selesai.")