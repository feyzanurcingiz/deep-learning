import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TEMPORARILY_DISABLE_PROTOBUF_VERSION_CHECK"] = "true"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models

TOHUM = 42


def tohum_ayarla(seed=TOHUM):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def veri_yukle():
    if os.path.exists("diabetes_prediction_dataset.csv"):
        df = pd.read_csv("diabetes_prediction_dataset.csv")
        if len(df) > 15000:
            df, _ = train_test_split(df, train_size=15000, random_state=TOHUM, stratify=df["diabetes"])
        return df, "diabetes", ["gender", "smoking_history"]

    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    sutunlar = ["Hamilelik", "Glikoz", "Tansiyon", "Cilt", "Insulin", "VKI", "Soy", "Yas", "diabetes"]
    df = pd.read_csv(url, names=sutunlar)
    df["YasGrubu"] = pd.cut(df["Yas"], bins=[0, 30, 50, 120], labels=["Genc", "Orta", "Yasli"])
    return df, "diabetes", ["YasGrubu"]


def ag_kur(giris_sayisi, cikis_akt="sigmoid", kayip="binary_crossentropy"):
    ag = models.Sequential([
        layers.Input(shape=(giris_sayisi,)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation=cikis_akt),
    ])
    ag.compile(optimizer="adam", loss=kayip, metrics=["accuracy"])
    return ag


def metrikleri_topla(y_gercek, olasilik):
    olasilik = np.asarray(olasilik).reshape(-1)
    tahmin = (olasilik >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_gercek, tahmin, labels=[0, 1]).ravel()
    ozgulluk = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    auc = roc_auc_score(y_gercek, olasilik) if len(np.unique(y_gercek)) > 1 else 0.0
    return {
        "CM": f"[[{tn},{fp}],[{fn},{tp}]]",
        "F1": round(float(f1_score(y_gercek, tahmin, zero_division=0)), 4),
        "AUC": round(float(auc), 4),
        "Precision": round(float(precision_score(y_gercek, tahmin, zero_division=0)), 4),
        "Specificity": round(float(ozgulluk), 4),
        "Recall": round(float(recall_score(y_gercek, tahmin, zero_division=0)), 4),
    }


def tekli_egitim(x_e, y_e, x_t, cikis_akt="sigmoid", kayip="binary_crossentropy", olcekle=True, epoch=10):
    if olcekle:
        olcekleyici = StandardScaler()
        x_e = olcekleyici.fit_transform(x_e)
        x_t = olcekleyici.transform(x_t)
    tohum_ayarla()
    tf.keras.backend.clear_session()
    model = ag_kur(x_e.shape[1], cikis_akt, kayip)
    model.fit(x_e, y_e, epochs=epoch, batch_size=64, verbose=0)
    return model.predict(x_t, batch_size=512, verbose=0).reshape(-1)


def bes_katli_egitim(x_e, y_e, x_t, olcekle=True, epoch=10):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=TOHUM)
    tahmin_listesi = []
    for adim, (tr_idx, va_idx) in enumerate(skf.split(x_e, y_e), start=1):
        x_tr, x_va = x_e[tr_idx], x_e[va_idx]
        y_tr, y_va = y_e[tr_idx], y_e[va_idx]
        if olcekle:
            olcekleyici = StandardScaler()
            x_tr = olcekleyici.fit_transform(x_tr)
            x_va = olcekleyici.transform(x_va)
            x_t_hazir = olcekleyici.transform(x_t)
        else:
            x_t_hazir = x_t
        tohum_ayarla(TOHUM + adim)
        tf.keras.backend.clear_session()
        model = ag_kur(x_tr.shape[1], "sigmoid", "binary_crossentropy")
        model.fit(x_tr, y_tr, validation_data=(x_va, y_va), epochs=epoch, batch_size=64, verbose=0)
        tahmin_listesi.append(model.predict(x_t_hazir, batch_size=512, verbose=0).reshape(-1))
    return np.mean(np.vstack(tahmin_listesi), axis=0)


def main():
    print("Veri yukleniyor...")
    df, hedef, kategorikler = veri_yukle()
    print(f"Toplam satir: {len(df)} | Deneyler basliyor...")

    x_true = pd.get_dummies(df.drop(columns=[hedef]), columns=kategorikler, drop_first=True).to_numpy(dtype=np.float32)
    x_false = pd.get_dummies(df.drop(columns=[hedef]), columns=kategorikler, drop_first=False).to_numpy(dtype=np.float32)
    y = df[hedef].to_numpy(dtype=np.float32)

    indeksler = np.arange(len(df))
    e_idx, t_idx = train_test_split(indeksler, test_size=0.2, random_state=TOHUM, stratify=y)
    y_e, y_t = y[e_idx], y[t_idx]

    deneyler = [
        ("Temel Model", lambda: tekli_egitim(x_true[e_idx], y_e, x_true[t_idx])),
        ("1. drop_first=False", lambda: tekli_egitim(x_false[e_idx], y_e, x_false[t_idx])),
        ("2. 5 K-Fold", lambda: bes_katli_egitim(x_true[e_idx], y_e, x_true[t_idx])),
        ("3. Olcekleme Yok", lambda: tekli_egitim(x_true[e_idx], y_e, x_true[t_idx], olcekle=False)),
        ("4. Softmax", lambda: tekli_egitim(x_true[e_idx], y_e, x_true[t_idx], cikis_akt="softmax")),
        ("5. MSE Loss", lambda: tekli_egitim(x_true[e_idx], y_e, x_true[t_idx], kayip="mse")),
    ]

    satirlar = []
    for ad, calistir in deneyler:
        print(f"Calisiyor: {ad}...")
        olasilik = calistir()
        kayit = {"Deney": ad}
        kayit.update(metrikleri_topla(y_t, olasilik))
        satirlar.append(kayit)

    sonuc_df = pd.DataFrame(satirlar)
    print("\n================ SONUC TABLOSU ================")
    print(sonuc_df.to_string(index=False))
    sonuc_df.to_csv("deney_sonuclari.csv", index=False)
    print("\nTamamlandi! Sonuclar 'deney_sonuclari.csv' dosyasina kaydedildi.")


if __name__ == "__main__":
    main()
