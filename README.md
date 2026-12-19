# Cancer de prostată vs. prostatită: clasificare prin SVD

Proiect pentru Matematici Fundamentale pentru AI 1 (IAAEA, CSIE, ASE).

Fiecare clasă (cancer / prostatită) este modelată printr-un subspațiu afin de dimensiune k,
obținut din SVD-ul matricei centrate a clasei. Un pacient nou este atribuit clasei față de al
cărei subspațiu are reziduul de proiecție ortogonală cel mai mic. Partea teoretică este în
`raport.pdf`.

**Datele sunt sintetice** (generate de `generare_date.py`). Proiectul are scop didactic
și nu este un instrument de diagnostic.

## Rulare

```bash
pip install numpy matplotlib
python main.py                    # generează date_pacienti.csv dacă lipsește
python main.py date_reale.csv     # același experiment pe un CSV cu aceleași coloane + "eticheta"
```

## Fișiere

| Fișier | Conținut |
|---|---|
| `generare_date.py` | generarea datelor sintetice, citire/scriere CSV |
| `svd_clasificare.py` | SVD implementat de la zero (metoda puterii + deflație), standardizare, PCA prin SVD, clasificatorul prin subspații, metoda de comparație, metrici, validare încrucișată |
| `main.py` | experimentul complet: verificarea SVD, Eckart–Young, PCA, alegerea lui k, evaluarea pe test, figuri |
| `rezultate.json` | toate numerele obținute (folosite automat în raport) |
| `figuri/` | graficele din raport |
| `raport/` | sursa LaTeX a raportului (`raport.tex`, `genereaza_numere.py`) |

## Rezultate (seed 42)

k ales prin validare încrucișată: 1. Pe setul de test (120 pacienți): acuratețe 97,5%,
sensibilitate 95,0%, specificitate 100%, AUC 0,993.
