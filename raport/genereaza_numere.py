"""Transformă rezultate.json în macro-uri LaTeX, ca numerele din raport să fie exact cele din rulare."""
import json, math, sys

R = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
def m(nume, val):
    out.append(f"\\newcommand{{\\{nume}}}{{{val}}}")

def p(x, z=1):  # procent cu virgulă zecimală
    return f"{x*100:.{z}f}".replace(".", "{,}") + "\\%"
def f(x, z=3):
    return f"{x:.{z}f}".replace(".", "{,}")
def sci(x):
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant.replace('.', '{,}')}\\cdot 10^{{{int(exp)}}}"

def wilson(k, n, z=1.96):
    ph = k / n
    c = (ph + z*z/(2*n)) / (1 + z*z/n)
    h = z * math.sqrt(ph*(1-ph)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return c - h, c + h

m("Ntot", R["n"]); m("Nfeat", R["d"]); m("Ncancer", R["n_cancer"]); m("Nprost", R["n_prostatita"])
m("Ntrain", R["n_train"]); m("Ntest", R["n_test"])
v = R["verificare_svd"]
m("svdDifSigma", sci(v["max_dif_valori_singulare"]))
m("svdRecon", sci(v["eroare_reconstructie_relativa"]))
m("svdOrtU", sci(v["abatere_ortogonalitate_U"]))
m("svdOrtV", sci(v["abatere_ortogonalitate_V"]))
s = v["valori_singulare"]
for i, nume in enumerate(["sigmaUnu", "sigmaDoi"]):
    m(nume, f(s[i], 2))
m("sigmaUnsprezece", f(s[10], 2)); m("sigmaDoisprezece", f(s[11], 2))
m("condNum", f(s[0] / s[11], 1))
ve = R["varianta_explicata"]
m("veUnu", p(ve[0])); m("veDoi", p(ve[1])); m("veCumDoi", p(ve[0] + ve[1]))
m("veUltim", p(ve[-1], 2))
m("kSub", R["k_optim_subspatiu"]); m("kCen", R["k_optim_centroid"])
cs, cc = R["cv_subspatiu"], R["cv_centroid"]
m("cvSub", p(cs[str(R["k_optim_subspatiu"])][0])); m("cvSubSd", p(cs[str(R["k_optim_subspatiu"])][1]))
m("cvCen", p(cc[str(R["k_optim_centroid"])][0])); m("cvCenSd", p(cc[str(R["k_optim_centroid"])][1]))
m("cvSubMax", p(cs[str(R["d"] - 1)][0]))
for pref, t in [("ts", R["test_subspatiu"]), ("tc", R["test_centroid"])]:
    for cheie, nume in [("acuratete", "Acc"), ("sensibilitate", "Sens"), ("specificitate", "Spec"),
                        ("precizie", "Prec"), ("F1", "Fu"), ("AUC", "Auc")]:
        m(pref + nume, p(t[cheie]) if cheie != "AUC" else f(t[cheie]))
    for c in ["TP", "TN", "FP", "FN"]:
        m(pref + c, t[c])
    lo, hi = wilson(t["TP"] + t["TN"], R["n_test"])
    m(pref + "CI", f"[{p(lo)},\\ {p(hi)}]")
ex = R["exemplu_pacient"]
m("exRp", f(ex["r_prostatita"])); m("exRc", f(ex["r_cancer"]))

# tabelul validării încrucișate
rows = []
for k in range(1, R["d"] + 1):
    a = cs.get(str(k)); b = cc.get(str(k))
    ca = f"{p(a[0])} $\\pm$ {p(a[1])}" if a else "--"
    cb = f"{p(b[0])} $\\pm$ {p(b[1])}" if b else "--"
    if k == R["k_optim_subspatiu"]: ca = f"\\textbf{{{ca}}}"
    if k == R["k_optim_centroid"]: cb = f"\\textbf{{{cb}}}"
    rows.append(f"{k} & {ca} & {cb} \\\\")
open("tabel_cv.tex", "w").write("\n".join(rows).replace("%", "\\%").replace("\\\\%", "\\%"))

rows = []
for e in R["eckart_young"]:
    if e["k"] in (0, 1, 2, 3, 6, 9, 11, 12):
        rows.append(f"{e['k']} & {f(e['eroare_F2'], 4)} & {f(e['suma_sigma2_ramase'], 4)} \\\\")
open("tabel_ey.tex", "w").write("\n".join(rows))

rows = []
for c in R["incarcari_v1"]:
    nume = c.replace("_", "\\_")
    rows.append(f"\\texttt{{{nume}}} & ${f(R['incarcari_v1'][c])}$ & ${f(R['incarcari_v2'][c])}$ \\\\")
open("tabel_incarcari.tex", "w").write("\n".join(rows).replace("$0{,}", "$\\phantom{-}0{,}"))

open("numere.tex", "w").write("\n".join(out).replace("%", "\\%").replace("\\\\%", "\\%") + "\n")
print("ok")
