"""
main.py
-------
Rulează tot proiectul:
  python main.py                 # folosește date_pacienti.csv (îl generează dacă lipsește)
  python main.py alt_fisier.csv  # rulează pe alt set de date cu aceleași coloane

Ieșiri: figuri/*.png și rezultate.json (toate numerele folosite în raport).
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generare_date import CARACTERISTICI, genereaza, incarca_csv, salveaza_csv
from svd_clasificare import (CentroidPCA, ClasificatorSubspatiuSVD, Standardizare,
                             curba_roc, impartire_stratificata, metrici, pca_svd,
                             svd_metoda_puterii, validare_incrucisata)

SEED = 42
CULOARE = {1: "#C0392B", 0: "#2E86C1"}          # cancer = roșu, prostatită = albastru
NUME = {1: "Cancer de prostată", 0: "Prostatită"}
DIR = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(DIR, "figuri")
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def salveaza(fig, nume):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, nume))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    cale = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DIR, "date_pacienti.csv")
    if not os.path.exists(cale):
        X, y = genereaza(seed=SEED)
        salveaza_csv(cale, X, y)
    X, y = incarca_csv(cale)
    n, d = X.shape
    R = {"n": n, "d": d, "n_cancer": int(y.sum()), "n_prostatita": int((y == 0).sum())}
    print(f"Date: {n} pacienți, {d} caracteristici "
          f"({R['n_cancer']} cancer / {R['n_prostatita']} prostatită)")

    # ---------------- împărțire antrenare / test ----------------
    tr, te = impartire_stratificata(y, frac_test=0.3, seed=SEED)
    st = Standardizare(CARACTERISTICI).fit(X[tr])
    Ztr, Zte = st.transform(X[tr]), st.transform(X[te])
    ytr, yte = y[tr], y[te]
    R.update({"n_train": len(tr), "n_test": len(te)})

    # ---------------- 1. verificarea SVD-ului propriu ----------------
    A = Ztr - Ztr.mean(axis=0)
    U1, s1, Vt1 = svd_metoda_puterii(A, seed=SEED)
    U2, s2, Vt2 = np.linalg.svd(A, full_matrices=False)
    R["verificare_svd"] = {
        "max_dif_valori_singulare": float(np.max(np.abs(s1 - s2))),
        "eroare_reconstructie_relativa": float(np.linalg.norm(A - U1 @ np.diag(s1) @ Vt1) / np.linalg.norm(A)),
        "abatere_ortogonalitate_U": float(np.linalg.norm(U1.T @ U1 - np.eye(d))),
        "abatere_ortogonalitate_V": float(np.linalg.norm(Vt1 @ Vt1.T - np.eye(d))),
        "valori_singulare": s2.tolist(),
    }
    print("SVD propriu vs numpy: max|Δσ| = %.2e, eroare reconstrucție = %.2e"
          % (R["verificare_svd"]["max_dif_valori_singulare"],
             R["verificare_svd"]["eroare_reconstructie_relativa"]))

    # ---------------- 2. Eckart–Young: eroarea aproximării de rang k ----------------
    ey = []
    for k in range(d + 1):
        Ak = U2[:, :k] @ np.diag(s2[:k]) @ Vt2[:k]
        ey.append({"k": k, "eroare_F2": float(np.linalg.norm(A - Ak) ** 2),
                   "suma_sigma2_ramase": float(np.sum(s2[k:] ** 2))})
    R["eckart_young"] = ey

    # ---------------- 3. PCA prin SVD ----------------
    pca = pca_svd(Ztr)
    ve = pca["varianta_explicata"]
    R["varianta_explicata"] = ve.tolist()
    R["incarcari_v1"] = dict(zip(CARACTERISTICI, pca["Vt"][0].round(4).tolist()))
    R["incarcari_v2"] = dict(zip(CARACTERISTICI, pca["Vt"][1].round(4).tolist()))

    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].bar(range(1, d + 1), pca["s"], color="#566573")
    ax[0].set(xlabel="indice $i$", ylabel=r"$\sigma_i$", title="Valorile singulare")
    ax[0].set_xticks(range(1, d + 1))
    ax[1].bar(range(1, d + 1), ve * 100, color="#AAB7B8", label="individuală")
    ax[1].plot(range(1, d + 1), np.cumsum(ve) * 100, "o-", color="#1C2833", ms=3, label="cumulată")
    ax[1].set(xlabel="componenta $i$", ylabel="% varianță", title="Varianța explicată")
    ax[1].set_xticks(range(1, d + 1)); ax[1].legend(frameon=False)
    salveaza(fig, "spectru_svd.png")

    fig, ax = plt.subplots(figsize=(5, 4))
    for c in (0, 1):
        T = pca["scoruri"][ytr == c]
        ax.scatter(T[:, 0], T[:, 1], s=10, alpha=0.7, color=CULOARE[c], label=NUME[c])
    ax.set(xlabel=f"PC1 ({ve[0]*100:.1f}% varianță)", ylabel=f"PC2 ({ve[1]*100:.1f}% varianță)",
           title="Pacienții de antrenare proiectați pe primele 2 direcții singulare")
    ax.legend(frameon=False)
    salveaza(fig, "pca_2d.png")

    fig, ax = plt.subplots(figsize=(7, 3))
    w = 0.38
    xs = np.arange(d)
    ax.bar(xs - w / 2, pca["Vt"][0], w, label="$v_1$", color="#1C2833")
    ax.bar(xs + w / 2, pca["Vt"][1], w, label="$v_2$", color="#AAB7B8")
    ax.set_xticks(xs); ax.set_xticklabels(CARACTERISTICI, rotation=40, ha="right")
    ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("coeficient"); ax.legend(frameon=False)
    ax.set_title("Componentele primilor doi vectori singulari drepți")
    salveaza(fig, "incarcari.png")

    # ---------------- 4. alegerea lui k prin validare încrucișată (doar pe antrenare) ----------------
    valori_k = list(range(1, d))
    cv_sub = validare_incrucisata(X[tr], ytr, CARACTERISTICI, ClasificatorSubspatiuSVD, valori_k, 5, SEED)
    cv_cen = validare_incrucisata(X[tr], ytr, CARACTERISTICI, CentroidPCA, list(range(1, d + 1)), 5, SEED)
    k_sub = max(valori_k, key=lambda k: (round(cv_sub[k][0], 10), -k))
    k_cen = max(cv_cen, key=lambda k: (round(cv_cen[k][0], 10), -k))
    R["cv_subspatiu"] = {str(k): v for k, v in cv_sub.items()}
    R["cv_centroid"] = {str(k): v for k, v in cv_cen.items()}
    R["k_optim_subspatiu"], R["k_optim_centroid"] = k_sub, k_cen
    print(f"k optim (subspațiu SVD) = {k_sub}, acuratețe CV = {cv_sub[k_sub][0]:.3f}")
    print(f"k optim (centroid PCA)  = {k_cen}, acuratețe CV = {cv_cen[k_cen][0]:.3f}")

    fig, ax = plt.subplots(figsize=(6, 3))
    for cv, et, cul in [(cv_sub, "subspațiu SVD (metoda principală)", "#1C2833"),
                        (cv_cen, "centroid în spațiul PCA (comparație)", "#AAB7B8")]:
        ks = sorted(cv)
        m = np.array([cv[k][0] for k in ks]); s = np.array([cv[k][1] for k in ks])
        ax.errorbar(ks, m * 100, yerr=s * 100, fmt="o-", ms=3, capsize=2, color=cul, label=et)
    ax.axvline(k_sub, ls=":", color="#1C2833")
    ax.set(xlabel="$k$ (dimensiunea subspațiului)", ylabel="acuratețe CV (%)",
           title="Validare încrucișată cu 5 fold-uri pe setul de antrenare")
    ax.set_xticks(range(1, d + 1)); ax.legend(frameon=False)
    salveaza(fig, "validare_k.png")

    # ---------------- 5. modelul final, evaluat O SINGURĂ DATĂ pe setul de test ----------------
    model = ClasificatorSubspatiuSVD(k_sub).fit(Ztr, ytr)
    baza = CentroidPCA(k_cen).fit(Ztr, ytr)
    R["val_sing_clasa_cancer"] = model.val_sing[1].tolist()
    R["val_sing_clasa_prostatita"] = model.val_sing[0].tolist()
    m_sub = metrici(yte, model.predict(Zte))
    m_cen = metrici(yte, baza.predict(Zte))
    fpr, tpr, auc = curba_roc(yte, model.scor(Zte))
    fpr_b, tpr_b, auc_b = curba_roc(yte, baza.scor(Zte))
    m_sub["AUC"], m_cen["AUC"] = auc, auc_b
    R["test_subspatiu"], R["test_centroid"] = m_sub, m_cen
    print("Test (subspațiu SVD):", {k: round(v, 3) for k, v in m_sub.items()})
    print("Test (centroid PCA): ", {k: round(v, 3) for k, v in m_cen.items()})

    fig, ax = plt.subplots(figsize=(3.4, 3))
    M = np.array([[m_sub["TN"], m_sub["FP"]], [m_sub["FN"], m_sub["TP"]]])
    ax.imshow(M, cmap="Greys", vmin=0, vmax=M.max() * 1.6)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["prostatită", "cancer"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["prostatită", "cancer"])
    ax.set(xlabel="clasa prezisă", ylabel="clasa reală", title="Matricea de confuzie (test)")
    salveaza(fig, "confuzie.png")

    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.plot(fpr, tpr, color="#1C2833", label=f"subspațiu SVD (AUC = {auc:.3f})")
    ax.plot(fpr_b, tpr_b, color="#AAB7B8", label=f"centroid PCA (AUC = {auc_b:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
    ax.set(xlabel="1 − specificitate", ylabel="sensibilitate", title="Curba ROC (test)")
    ax.legend(frameon=False, loc="lower right")
    salveaza(fig, "roc.png")

    Rz = model.reziduuri(Zte)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    for c in (0, 1):
        ax.scatter(Rz[yte == c, 1], Rz[yte == c, 0], s=12, alpha=0.75, color=CULOARE[c], label=NUME[c])
    lim = Rz.max() * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="$r_{cancer} = r_{prostatită}$")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="$r_1(z)$: reziduu față de subspațiul cancer",
           ylabel="$r_0(z)$: reziduu față de subspațiul prostatită",
           title="Pacienții de test în planul reziduurilor")
    ax.legend(frameon=False, fontsize=7)
    salveaza(fig, "reziduuri.png")

    # ---------------- 6. exemplu: un pacient nou ----------------
    pacient = {"varsta": 64, "volum_prostata": 38, "psa_total": 7.2, "raport_psa_liber": 12,
               "densitate_psa": 7.2 / 38, "viteza_psa": 1.1, "leucocite": 5, "crp": 2.5,
               "temperatura": 36.7, "scor_durere": 3, "scor_pca3": 48, "pirads": 4}
    z = st.transform(np.array([[pacient[c] for c in CARACTERISTICI]]))
    r = model.reziduuri(z)[0]
    eticheta = int(model.predict(z)[0])
    R["exemplu_pacient"] = {"date": pacient, "r_prostatita": float(r[0]),
                            "r_cancer": float(r[1]), "predictie": NUME[eticheta]}
    print(f"Pacient exemplu: r_prostatită = {r[0]:.3f}, r_cancer = {r[1]:.3f} -> {NUME[eticheta]}")

    with open(os.path.join(DIR, "rezultate.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)
    print("Rezultatele au fost salvate în rezultate.json, figurile în figuri/")


if __name__ == "__main__":
    main()
