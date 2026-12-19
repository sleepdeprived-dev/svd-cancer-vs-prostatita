"""
svd_clasificare.py
------------------
Toată partea matematică a proiectului:
  1. svd_metoda_puterii  – SVD implementat de la zero (metoda puterii + deflație)
  2. Standardizare       – transformarea z-score (+ logaritm pentru variabile asimetrice)
  3. pca_svd             – analiza componentelor principale calculată prin SVD
  4. ClasificatorSubspatiuSVD – clasificatorul principal: fiecare clasă e
                           descrisă de un subspațiu afin de dimensiune k,
                           obținut din SVD; un pacient nou e atribuit clasei
                           al cărei subspațiu îl aproximează cel mai bine
                           (reziduu minim de proiecție ortogonală)
  5. CentroidPCA         – metodă de comparație (centroid cel mai apropiat în spațiul PCA)
  6. metrici + împărțire stratificată + validare încrucișată

Convenție: în cod, pacienții sunt pe RÂNDURI (X are forma n x d).
În raport, matricea fiecărei clase are pacienții pe COLOANE (A_c = M_c^T).
"""

import numpy as np

# Variabilele asimetrice (log-normale) primesc transformarea log înainte de standardizare
COLOANE_LOG = ["psa_total", "densitate_psa", "viteza_psa", "leucocite", "crp", "scor_pca3"]


# ---------------------------------------------------------------------------
# 1. SVD de la zero: metoda puterii cu deflație
# ---------------------------------------------------------------------------
def svd_metoda_puterii(A, k=None, tol=1e-12, max_iter=10_000, seed=0):
    """
    Calculează primele k triplete singulare (sigma_i, u_i, v_i) ale lui A (m x n).

    Pas i:  v <- A^T A v / ||A^T A v||  până la convergență  => v_i
            sigma_i = ||A v_i||,  u_i = A v_i / sigma_i
            deflație: A <- A - sigma_i u_i v_i^T
    Întoarce U (m x k), s (k,), Vt (k x n) astfel încât A ≈ U diag(s) Vt.
    """
    A = np.array(A, dtype=float)
    m, n = A.shape
    k = min(m, n) if k is None else k
    rng = np.random.default_rng(seed)
    R = A.copy()                       # matricea reziduală (deflată)
    U, S, V = [], [], []
    for _ in range(k):
        v = rng.standard_normal(n)
        # reortogonalizare față de vectorii deja găsiți (stabilitate numerică)
        for vj in V:
            v -= (vj @ v) * vj
        v /= np.linalg.norm(v)
        for _ in range(max_iter):
            w = R.T @ (R @ v)
            for vj in V:
                w -= (vj @ w) * vj
            nw = np.linalg.norm(w)
            if nw < 1e-300:            # rangul a fost epuizat
                break
            w /= nw
            if np.linalg.norm(w - v) < tol:
                v = w
                break
            v = w
        Av = R @ v
        sigma = np.linalg.norm(Av)
        u = Av / sigma if sigma > 0 else np.zeros(m)
        U.append(u); S.append(sigma); V.append(v)
        R = R - sigma * np.outer(u, v)
    return np.column_stack(U), np.array(S), np.vstack(V)


# ---------------------------------------------------------------------------
# 2. Preprocesare
# ---------------------------------------------------------------------------
class Standardizare:
    """x -> (phi(x) - mu) / s, unde phi = log pe coloanele asimetrice.
    mu și s se estimează DOAR pe setul de antrenare (fără scurgere de informație)."""

    def __init__(self, nume_coloane):
        self.idx_log = [i for i, c in enumerate(nume_coloane) if c in COLOANE_LOG]

    def _phi(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.idx_log] = np.log(X[:, self.idx_log])
        return X

    def fit(self, X):
        Z = self._phi(X)
        self.mu = Z.mean(axis=0)
        self.s = Z.std(axis=0, ddof=1)
        return self

    def transform(self, X):
        return (self._phi(X) - self.mu) / self.s

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ---------------------------------------------------------------------------
# 3. PCA prin SVD
# ---------------------------------------------------------------------------
def pca_svd(Z):
    """Z (n x d) standardizat. Z_c = Z - medie = U S V^T.
    Componentele principale = coloanele lui V; scorurile = Z_c V = U S;
    varianța explicată de componenta i = s_i^2 / sum_j s_j^2."""
    media = Z.mean(axis=0)
    U, s, Vt = np.linalg.svd(Z - media, full_matrices=False)
    var_expl = s**2 / np.sum(s**2)
    return {"medie": media, "U": U, "s": s, "Vt": Vt,
            "scoruri": U * s, "varianta_explicata": var_expl}


# ---------------------------------------------------------------------------
# 4. Clasificatorul principal: subspații afine obținute prin SVD
# ---------------------------------------------------------------------------
class ClasificatorSubspatiuSVD:
    """
    Pentru fiecare clasă c:
        A_c = [z_1 - mu_c, ..., z_{n_c} - mu_c]  (d x n_c, pacienți pe coloane)
        A_c = U_c Sigma_c V_c^T                   (SVD)
        B_c = primele k coloane ale lui U_c        (bază ortonormată)
    Reziduul unui pacient z față de clasa c:
        r_c(z) = || (I - B_c B_c^T)(z - mu_c) ||_2
    Decizia: clasa cu reziduu minim.
    Scor continuu pentru ROC: r_0(z) - r_1(z)  (>0 => mai aproape de cancer).
    """

    def __init__(self, k):
        self.k = k

    def fit(self, Z, y):
        self.clase = np.unique(y)
        self.medii, self.baze, self.val_sing = {}, {}, {}
        for c in self.clase:
            Zc = Z[y == c]
            mu = Zc.mean(axis=0)
            A = (Zc - mu).T                          # d x n_c
            U, s, _ = np.linalg.svd(A, full_matrices=False)
            self.medii[c] = mu
            self.baze[c] = U[:, :self.k]
            self.val_sing[c] = s
        return self

    def reziduuri(self, Z):
        R = np.empty((Z.shape[0], len(self.clase)))
        for j, c in enumerate(self.clase):
            D = Z - self.medii[c]                    # n x d
            B = self.baze[c]                         # d x k
            proiectie = (D @ B) @ B.T                # P_c (z - mu_c), P_c = B B^T
            R[:, j] = np.linalg.norm(D - proiectie, axis=1)
        return R

    def predict(self, Z):
        return self.clase[np.argmin(self.reziduuri(Z), axis=1)]

    def scor(self, Z):
        R = self.reziduuri(Z)
        return R[:, list(self.clase).index(0)] - R[:, list(self.clase).index(1)]


# ---------------------------------------------------------------------------
# 5. Metodă de comparație: centroid cel mai apropiat în spațiul PCA (k componente)
# ---------------------------------------------------------------------------
class CentroidPCA:
    def __init__(self, k):
        self.k = k

    def fit(self, Z, y):
        self.media = Z.mean(axis=0)
        _, _, Vt = np.linalg.svd(Z - self.media, full_matrices=False)
        self.V = Vt[:self.k].T
        T = (Z - self.media) @ self.V
        self.clase = np.unique(y)
        self.centre = np.array([T[y == c].mean(axis=0) for c in self.clase])
        return self

    def _dist(self, Z):
        T = (Z - self.media) @ self.V
        return np.linalg.norm(T[:, None, :] - self.centre[None, :, :], axis=2)

    def predict(self, Z):
        return self.clase[np.argmin(self._dist(Z), axis=1)]

    def scor(self, Z):
        D = self._dist(Z)
        return D[:, 0] - D[:, 1]


# ---------------------------------------------------------------------------
# 6. Evaluare
# ---------------------------------------------------------------------------
def impartire_stratificata(y, frac_test=0.3, seed=0):
    rng = np.random.default_rng(seed)
    idx_test = []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        idx_test.extend(idx[:int(round(frac_test * len(idx)))])
    idx_test = np.sort(np.array(idx_test))
    idx_train = np.setdiff1d(np.arange(len(y)), idx_test)
    return idx_train, idx_test


def fold_uri_stratificate(y, n_fold=5, seed=0):
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        fold[idx] = np.arange(len(idx)) % n_fold
    return [(np.where(fold != f)[0], np.where(fold == f)[0]) for f in range(n_fold)]


def validare_incrucisata(X, y, nume_coloane, constructor, valori_k, n_fold=5, seed=0):
    """Pentru fiecare k: acuratețea medie și abaterea standard pe n_fold fold-uri.
    Standardizarea se re-estimează în fiecare fold doar pe partea de antrenare."""
    rezultate = {}
    for k in valori_k:
        acc = []
        for tr, va in fold_uri_stratificate(y, n_fold, seed):
            st = Standardizare(nume_coloane).fit(X[tr])
            model = constructor(k).fit(st.transform(X[tr]), y[tr])
            acc.append(np.mean(model.predict(st.transform(X[va])) == y[va]))
        rezultate[k] = (float(np.mean(acc)), float(np.std(acc, ddof=1)))
    return rezultate


def metrici(y_adev, y_pred):
    """Clasa pozitivă = 1 (cancer)."""
    TP = int(np.sum((y_adev == 1) & (y_pred == 1)))
    TN = int(np.sum((y_adev == 0) & (y_pred == 0)))
    FP = int(np.sum((y_adev == 0) & (y_pred == 1)))
    FN = int(np.sum((y_adev == 1) & (y_pred == 0)))
    sens = TP / (TP + FN)
    spec = TN / (TN + FP)
    prec = TP / (TP + FP) if TP + FP else 0.0
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "acuratete": (TP + TN) / len(y_adev),
            "sensibilitate": sens, "specificitate": spec,
            "precizie": prec,
            "F1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0}


def curba_roc(y, scor):
    """Puncte (FPR, TPR) pentru toate pragurile + AUC (statistica Mann–Whitney)."""
    praguri = np.r_[np.inf, np.sort(np.unique(scor))[::-1]]
    P, N = np.sum(y == 1), np.sum(y == 0)
    fpr = np.array([np.sum((scor >= t) & (y == 0)) / N for t in praguri])
    tpr = np.array([np.sum((scor >= t) & (y == 1)) / P for t in praguri])
    s1, s0 = scor[y == 1], scor[y == 0]
    auc = (np.sum(s1[:, None] > s0[None, :]) + 0.5 * np.sum(s1[:, None] == s0[None, :])) / (P * N)
    return fpr, tpr, float(auc)
