"""
generare_date.py
----------------
Generează un set de date SINTETIC de pacienți cu două clase:
    1 = cancer de prostată (adenocarcinom)
    0 = prostatită (inflamație a prostatei)

ATENȚIE: datele NU provin de la pacienți reali. Distribuțiile sunt alese
astfel încât să imite tendințele clinice cunoscute (de ex. raportul PSA
liber/total este mai mic în cancer, markerii inflamatori sunt mai mari în
prostatită), cu suprapunere intenționată între clase, ca problema să nu fie
trivială. Proiectul are scop didactic (algebră liniară / SVD), nu diagnostic.

Dacă ai un set de date real, salvează-l ca CSV cu aceleași coloane
(vezi CARACTERISTICI) plus coloana "eticheta" și rulează main.py pe el.
"""

import csv
import numpy as np

CARACTERISTICI = [
    "varsta",            # ani
    "volum_prostata",    # cm^3 (ecografie transrectală)
    "psa_total",         # ng/mL
    "raport_psa_liber",  # % PSA liber din PSA total
    "densitate_psa",     # ng/mL/cm^3  = psa_total / volum_prostata
    "viteza_psa",        # ng/mL/an
    "leucocite",         # leucocite / câmp în secreția prostatică (EPS)
    "crp",               # proteina C reactivă, mg/L
    "temperatura",       # °C
    "scor_durere",       # subscorul de durere NIH-CPSI, 0..21
    "scor_pca3",         # scor PCA3 urinar
    "pirads",            # scor PI-RADS din RMN, 1..5
]


def _lognormal(rng, mediana, sigma, n):
    """Variabilă log-normală parametrizată prin mediană (mai intuitiv clinic)."""
    return rng.lognormal(mean=np.log(mediana), sigma=sigma, size=n)


def _cancer(rng, n, frac_inflamatie=0.15):
    """Pacienți cu cancer; o fracțiune are și inflamație asociată (caz dificil)."""
    varsta = np.clip(rng.normal(67, 7, n), 45, 90)
    volum = np.clip(rng.normal(42, 12, n), 18, 120)
    psa = _lognormal(rng, 8.5, 0.45, n)
    raport = np.clip(rng.normal(13, 5, n), 3, 45)
    viteza = _lognormal(rng, 0.9, 0.6, n)
    leuco = _lognormal(rng, 4, 0.7, n)
    crp = _lognormal(rng, 3, 0.7, n)
    temp = rng.normal(36.8, 0.3, n)
    durere = np.clip(rng.normal(4, 2.5, n), 0, 21)
    pca3 = _lognormal(rng, 50, 0.45, n)
    pirads = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.02, 0.08, 0.20, 0.40, 0.30])

    # cancer + inflamație concomitentă: markeri inflamatori crescuți
    m = rng.random(n) < frac_inflamatie
    k = int(m.sum())
    leuco[m] = _lognormal(rng, 14, 0.6, k)
    crp[m] = _lognormal(rng, 12, 0.7, k)
    durere[m] = np.clip(rng.normal(9, 3, k), 0, 21)
    temp[m] = rng.normal(37.2, 0.5, k)
    return varsta, volum, psa, raport, viteza, leuco, crp, temp, durere, pca3, pirads


def _prostatita(rng, n, frac_cronica_silentioasa=0.15):
    """Pacienți cu prostatită; o fracțiune are formă cronică, cu markeri slabi."""
    varsta = np.clip(rng.normal(50, 12, n), 20, 85)
    volum = np.clip(rng.normal(36, 10, n), 15, 110)
    psa = _lognormal(rng, 6.5, 0.55, n)
    raport = np.clip(rng.normal(23, 7, n), 3, 50)
    viteza = _lognormal(rng, 0.5, 0.8, n)
    leuco = _lognormal(rng, 18, 0.6, n)
    crp = _lognormal(rng, 14, 0.8, n)
    temp = rng.normal(37.5, 0.6, n)
    durere = np.clip(rng.normal(11, 4, n), 0, 21)
    pca3 = _lognormal(rng, 22, 0.5, n)
    pirads = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.10, 0.35, 0.35, 0.15, 0.05])

    # prostatită cronică „silențioasă”: inflamație slabă, greu de distins
    m = rng.random(n) < frac_cronica_silentioasa
    k = int(m.sum())
    leuco[m] = _lognormal(rng, 7, 0.6, k)
    crp[m] = _lognormal(rng, 4, 0.6, k)
    temp[m] = rng.normal(36.9, 0.3, k)
    durere[m] = np.clip(rng.normal(7, 3, k), 0, 21)
    return varsta, volum, psa, raport, viteza, leuco, crp, temp, durere, pca3, pirads


def genereaza(n_cancer=200, n_prostatita=200, seed=42):
    """Întoarce (X, y): X are forma (n, 12), y are valori 0/1."""
    rng = np.random.default_rng(seed)
    blocuri = []
    for gen, n, eticheta in [(_cancer, n_cancer, 1), (_prostatita, n_prostatita, 0)]:
        v, vol, psa, rap, vit, leu, crp, t, d, pca3, pir = gen(rng, n)
        dens = psa / vol
        X = np.column_stack([v, vol, psa, rap, dens, vit, leu, crp, t, d, pca3, pir])
        blocuri.append((X, np.full(n, eticheta)))
    X = np.vstack([b[0] for b in blocuri])
    y = np.concatenate([b[1] for b in blocuri])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def salveaza_csv(cale, X, y):
    with open(cale, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CARACTERISTICI + ["eticheta"])
        for rand, et in zip(X, y):
            w.writerow([f"{val:.4f}" for val in rand] + [int(et)])


def incarca_csv(cale):
    with open(cale, encoding="utf-8") as f:
        r = csv.reader(f)
        antet = next(r)
        date = np.array([[float(x) for x in rand] for rand in r])
    idx = [antet.index(c) for c in CARACTERISTICI]
    return date[:, idx], date[:, antet.index("eticheta")].astype(int)


if __name__ == "__main__":
    X, y = genereaza()
    salveaza_csv("date_pacienti.csv", X, y)
    print(f"Salvat date_pacienti.csv: {len(y)} pacienți "
          f"({int(y.sum())} cancer, {int((1 - y).sum())} prostatită)")
