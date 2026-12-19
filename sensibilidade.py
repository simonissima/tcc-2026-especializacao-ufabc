"""
Verificações complementares do TCC (itens 4.6.1, 4.6.4 e 5.6).

Uso: python sensibilidade.py <pasta_saida>
Lê a base_anonimizada.xlsx gerada por analise.py na mesma pasta.

 1. Ajuste de Benjamini-Hochberg nos três testes complementares
 2. Oferta de treinamento por porte, sem o respondente freelancer
 3. Valores p do Kruskal-Wallis recalculados por permutação
 4. Respondentes que usam ferramenta não indicada como homologada
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
B = pd.read_excel(Path(sys.argv[1]) / "base_anonimizada.xlsx")
REPETICOES = 5000
rng = np.random.default_rng(42)

LIKERT = ["rotina", "prompts", "compreensao", "depuracao", "dependencia", "testes", "velocidade",
          "simples", "qualidade", "falhas", "controle", "lideranca", "confortavel"]
GRUPOS = {"Grupo senioridade": ["Júnior/Pleno", "Sênior", "Especialista/Tech Lead"],
          "Grupo porte": ["Até 99", "100 a 499", "500 ou mais"]}
ORDEM = {
    "Frequência de uso": ["Constantemente", "Frequentemente", "Ocasionalmente", "Raramente"],
    "Frequência de ajustes no código da IA": ["Quase sempre", "Frequentemente", "Ocasionalmente", "Raramente", "Nunca"],
    "Treinamento": ["Formal e obrigatório", "Opcional (treinamentos/materiais)", "Não, mas há planos", "Não e sem previsão"],
}

def fdr_bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def kw(base, var, grupo):
    """Kruskal-Wallis; categorias ordinais viram postos e 'Não sei' é excluído."""
    x = base[var].map({c: i for i, c in enumerate(ORDEM[var])}) if var in ORDEM else base[var]
    ok = x.notna() & base[grupo].isin(GRUPOS[grupo])
    x, g = x[ok].to_numpy(float), base.loc[ok, grupo].to_numpy()
    H, p = stats.kruskal(*[x[g == k] for k in GRUPOS[grupo]])
    return H, p, x, g

def p_permutacao(x, g, grupo):
    """Com os valores fixos, H cresce junto com a soma de (soma dos postos)²/n."""
    postos = stats.rankdata(x)
    mascaras = [g == k for k in GRUPOS[grupo]]
    est = lambda r: sum(r[m].sum() ** 2 / m.sum() for m in mascaras)
    obs = est(postos)
    c = sum(est(rng.permutation(postos)) >= obs - 1e-9 for _ in range(REPETICOES))
    return (c + 1) / (REPETICOES + 1)

print("1. Testes complementares")
testes = [("Frequência de uso", "Grupo senioridade"),
          ("Frequência de ajustes no código da IA", "Grupo senioridade"), ("Treinamento", "Grupo porte")]
res = [kw(B, v, g) for v, g in testes]
for (v, g), (H, p, x, _), q in zip(testes, res, fdr_bh([r[1] for r in res])):
    print(f"  {v} x {g}: n = {len(x)}; H = {H:.2f}; p = {p:.3f}; p ajustado = {q:.3f}; eps2 = {H / (len(x) - 1):.2f}")

print("2. Treinamento x porte, sem o freelancer")
sem = B[B["Porte da empresa"] != "Somente eu (freelancer/proprietário)"]
H, p, x, _ = kw(sem, "Treinamento", "Grupo porte")
print(f"  n = {len(x)}; H = {H:.2f}; p = {p:.3f}")

print(f"3. Permutação ({REPETICOES} repetições)")
for grupo in GRUPOS:
    r = []
    for k in LIKERT:
        H, p, x, g = kw(B, k, grupo)
        r.append({"Afirmação": k, "p": p, "p permutação": p_permutacao(x, g, grupo), "eps2": H / (len(x) - 1)})
    t = pd.DataFrame(r)
    t["p ajustado"] = fdr_bh(t["p"]); t["p permutação ajustado"] = fdr_bh(t["p permutação"])
    print(f"  {grupo}\n{t.round(3).to_string(index=False)}")

print("4. Uso de ferramenta não indicada como homologada")
nao = np.zeros(len(B), bool)
for f in ["GitHub Copilot", "ChatGPT", "Claude", "Google Gemini", "Cursor"]:
    nao |= ((B[f"Ferramentas utilizadas: {f}"] == 1) & (B[f"Ferramentas homologadas: {f}"] == 0)).to_numpy()
print(f"  {nao.sum()} de {len(B)} ({nao.mean() * 100:.1f}%)")
