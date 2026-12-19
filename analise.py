"""
Análise dos dados do survey - TCC "Adoção de ferramentas de IA generativa por equipes
de desenvolvimento em empresas brasileiras".

Uso: python analise.py <planilha_respostas.xlsx> <pasta_saida>

Etapas (conforme item 4.6 revisado):
 1. Limpeza e anonimização
 2. Classificação das variáveis
 3. Estatística descritiva univariada (frequências; Likert: mediana, moda, % concordância, média/DP)
 4. Análise bivariada exploratória (tabelas por subgrupo, Kruskal-Wallis, Spearman, ajuste FDR)
 5. Codificação qualitativa das questões abertas
"""
import sys, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
ARQ, OUT = Path(sys.argv[1]), Path(sys.argv[2])
G = OUT / "graficos"; G.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# Paleta (validada com o validador do skill de dataviz)
# --------------------------------------------------------------------------------------
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SEQ = "#2a78d6"                                  # série única (frequências)
CAT = ["#2a78d6", "#eb6834", "#1baf7a"]          # 3 grupos (validado all-pairs)
DIV5 = ["#c4302f", "#f09a99", "#d5d4cf", "#86b6ef", "#1c5cab"]  # discordo ... concordo

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": BASE,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.8,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURF,
})

# --------------------------------------------------------------------------------------
# 1. Leitura, limpeza e anonimização
# --------------------------------------------------------------------------------------
raw = pd.read_excel(ARQ)
cols = list(raw.columns)

def col(trecho, extra=None):
    """Localiza coluna pelo trecho do enunciado (exige correspondência única com dados)."""
    achadas = [c for c in cols if trecho in c and (extra is None or extra in c) and raw[c].notna().sum() > 1]
    assert len(achadas) == 1, (trecho, achadas)
    return achadas[0]

C = {
    "ts": cols[0],
    "atuacao": col("atuação profissional principal"),
    "trabalha_br": col("trabalha (ou presta serviços)"),
    "usa_iag": col("Você utiliza ou já utilizou"),
    "genero": col("identidade de gênero"),
    "senioridade": col("nível de senioridade"),
    "experiencia": col("Há quanto tempo você atua"),
    "porte": col("porte aproximado"),
    "modelo": col("modelo de trabalho"),
    "ferramentas": col("Quais ferramentas de Inteligência Artificial Generativa"),
    "acesso": col("Como é viabilizado o acesso"),
    "frequencia": col("Com que frequência você utiliza"),
    "atividades": col("Em quais atividades do Ciclo"),
    "homologadas": col("homologada"),
    "ajustes": col("Com que frequência você precisa realizar ajustes"),
    "politica": col("posiciona-se em relação ao uso"),
    "treinamento": col("treinamento, capacitação"),
    "seguranca": col("medidas ou diretrizes de segurança"),
    "aberta1": col("Descreva uma experiência marcante"),
    "aberta2": col("Quer fazer algum apontamento"),
}

LIKERT = {  # chave: (trecho, rótulo curto, bloco)
    "rotina":      (col("alterou significativamente a minha rotina"), "A adoção da IAG alterou significativamente minha rotina e fluxo de trabalho", "Práticas de trabalho"),
    "prompts":     (col("elaborar especificações e prompts"), "Meu fluxo mudou de escrever código para elaborar especificações e prompts", "Práticas de trabalho"),
    "compreensao": (col("compreendo menos a lógica"), "Ao integrar código gerado por IA, compreendo menos a lógica do software", "Práticas de trabalho"),
    "depuracao":   (col("exige de mim um esforço cognitivo maior"), "Depurar código gerado por IA exige mais esforço cognitivo", "Práticas de trabalho"),
    "dependencia": (col("tornei dependente dos assistentes"), "Tornei-me dependente da IA para iniciar ou estruturar tarefas", "Práticas de trabalho"),
    "testes":      (col("execução de testes automatizados detalhados"), "Valido o código da IA principalmente por testes automatizados", "Práticas de trabalho"),
    "velocidade":  (col("aumentou significativamente a minha velocidade"), "A IAG aumentou significativamente minha velocidade de entrega", "Produtividade, qualidade e autonomia"),
    "simples":     (col("ocorrem principalmente em tarefas simples"), "Os ganhos ocorrem sobretudo em tarefas simples, perdendo eficácia nas complexas", "Produtividade, qualidade e autonomia"),
    "qualidade":   (col("atendem plenamente aos padrões"), "As sugestões da IA atendem plenamente aos padrões de qualidade da equipe", "Produtividade, qualidade e autonomia"),
    "falhas":      (col("injetar falhas sutis"), "A IA pode injetar falhas sutis que prejudicam a manutenção", "Produtividade, qualidade e autonomia"),
    "controle":    (col("controle total das decisões"), "Sinto-me no controle total das decisões arquiteturais e lógicas", "Produtividade, qualidade e autonomia"),
    "lideranca":   (col("liderança imediata incentiva"), "Minha liderança imediata incentiva ativamente o uso de IAG", "Cultura organizacional"),
    "confortavel": (col("confortável para compartilhar"), "Sinto-me confortável em compartilhar que usei IA em uma solução", "Cultura organizacional"),
}

TEMPO = {
    "Escrever sintaxe de código": col("[Escrever sintaxe de código]"),
    "Depurar e corrigir erros": col("[Depurar e corrigir erros"),
    "Entender a arquitetura do sistema": col("[Entender a arquitetura"),
    "Pesquisar soluções na internet": col("[Pesquisar soluções"),
    "Elaborar documentação técnica": col("[Elaborar documentação"),
    "Criar e executar testes automatizados": col("[Criar e executar testes"),
    "Realizar code review em PRs": col("[Realizar Code Review"),
}
ESCALA_TEMPO = ["Diminuiu muito", "Diminuiu", "Permaneceu igual", "Aumentou", "Aumentou muito"]

# Fluxo de exclusão (documentado para o texto da metodologia)
fluxo = {"Registros na planilha": len(raw)}
d = raw.dropna(how="all"); fluxo["Linhas totalmente vazias"] = len(raw) - len(d)
n0 = len(d)
d = d[~d[C["atuacao"]].str.startswith("Não atuo", na=False)]
fluxo["Não atuam na área de desenvolvimento/tecnologia (P1)"] = n0 - len(d); n0 = len(d)
d = d[d[C["trabalha_br"]].eq("Sim.")]
fluxo["Não trabalham em empresa com operação no Brasil ou não responderam à triagem (P2)"] = n0 - len(d); n0 = len(d)
d = d[d[C["usa_iag"]].notna()]
fluxo["Não usam/nunca usaram IAG no trabalho (P3)"] = n0 - len(d); n0 = len(d)
teste = d[C["aberta1"]].astype(str).str.strip().str.lower().isin(["teste", "aa"])
d = d[~teste]
fluxo["Respostas de teste do instrumento"] = n0 - len(d)
fluxo["Amostra final válida"] = len(d)

d = d.sort_values(C["ts"]).reset_index(drop=True)
d.insert(0, "ID", [f"R{i+1:02d}" for i in range(len(d))])
N = len(d)
print("Fluxo:", json.dumps(fluxo, ensure_ascii=False, indent=1))

# --------------------------------------------------------------------------------------
# Recodificações
# --------------------------------------------------------------------------------------
def recode(serie, mapa, ordem):
    s = serie.map(lambda v: next((r for k, r in mapa if isinstance(v, str) and v.startswith(k)), v))
    return pd.Categorical(s, categories=ordem, ordered=True)

V = pd.DataFrame({"ID": d["ID"]})
V["Atuação"] = recode(d[C["atuacao"]], [("Desenvolvimento", "Desenvolvimento/Engenharia de Software"),
    ("Outra atuação de liderança", "Liderança técnica (Tech Lead/Arquiteto)"), ("Outra função técnica", "Outra função técnica (QA/Dados/DBA)")],
    ["Desenvolvimento/Engenharia de Software", "Liderança técnica (Tech Lead/Arquiteto)", "Outra função técnica (QA/Dados/DBA)"])
V["Uso de IAG"] = recode(d[C["usa_iag"]], [("Sim, utilizo", "Utiliza atualmente"), ("Sim, já utilizei", "Já utilizou, não utiliza mais")],
    ["Utiliza atualmente", "Já utilizou, não utiliza mais"])
V["Gênero"] = pd.Categorical(d[C["genero"]], categories=["Homem cisgênero", "Mulher cisgênero"])
V["Senioridade"] = recode(d[C["senioridade"]], [("Especialista", "Especialista/Tech Lead/Arquiteto")],
    ["Júnior", "Pleno", "Sênior", "Especialista/Tech Lead/Arquiteto"])
V["Tempo de experiência"] = recode(d[C["experiencia"]], [],
    ["Menos de 1 ano", "Entre 1 e 3 anos", "Entre 3 e 5 anos", "Entre 5 e 10 anos", "Entre 10 e 15 anos", "Mais de 15 anos"])
V["Porte da empresa"] = recode(d[C["porte"]], [("Somente eu", "Somente eu (freelancer/proprietário)"),
    ("Menos de 20", "Até 20 colaboradores"), ("Entre 21", "21 a 99 colaboradores"), ("Entre 100", "100 a 299 colaboradores"),
    ("Entre 300", "300 a 499 colaboradores"), ("Mais de 500", "Mais de 500 colaboradores")],
    ["Somente eu (freelancer/proprietário)", "Até 20 colaboradores", "21 a 99 colaboradores", "100 a 299 colaboradores",
     "300 a 499 colaboradores", "Mais de 500 colaboradores", "Não sei"])
V["Modelo de trabalho"] = recode(d[C["modelo"]], [("Remoto", "Remoto"), ("Híbrido", "Híbrido"), ("Presencial", "Presencial")],
    ["Remoto", "Híbrido", "Presencial"])
V["Frequência de uso"] = recode(d[C["frequencia"]], [("Constantemente", "Constantemente"), ("Frequentemente", "Frequentemente"),
    ("Ocasionalmente", "Ocasionalmente"), ("Raramente", "Raramente")], ["Constantemente", "Frequentemente", "Ocasionalmente", "Raramente"])
V["Frequência de ajustes no código da IA"] = recode(d[C["ajustes"]], [("Quase sempre", "Quase sempre"), ("Frequentemente", "Frequentemente"),
    ("Ocasionalmente", "Ocasionalmente"), ("Raramente", "Raramente"), ("Nunca", "Nunca")],
    ["Quase sempre", "Frequentemente", "Ocasionalmente", "Raramente", "Nunca"])
V["Posicionamento da empresa"] = recode(d[C["politica"]], [("Há uma política formalizada", "Política formal documentada"),
    ("Não há diretrizes formais", "Recomendação informal da liderança"), ("A empresa é neutra", "Neutra (sem orientação)"),
    ("O uso é explicitamente proibido", "Uso proibido"), ("Não sei", "Não sei")],
    ["Política formal documentada", "Recomendação informal da liderança", "Neutra (sem orientação)", "Uso proibido", "Não sei"])
V["Treinamento"] = recode(d[C["treinamento"]], [("Sim, forneceu treinamento formal", "Formal e obrigatório"),
    ("Sim, ofereceu", "Opcional (treinamentos/materiais)"), ("Não forneceu, mas há planos", "Não, mas há planos"),
    ("Não forneceu e não há", "Não e sem previsão"), ("Não sei", "Não sei")],
    ["Formal e obrigatório", "Opcional (treinamentos/materiais)", "Não, mas há planos", "Não e sem previsão", "Não sei"])

# Grupos agregados para a análise bivariada
V["Grupo senioridade"] = pd.Categorical(V["Senioridade"].astype(str).map({"Júnior": "Júnior/Pleno", "Pleno": "Júnior/Pleno",
    "Sênior": "Sênior", "Especialista/Tech Lead/Arquiteto": "Especialista/Tech Lead"}),
    categories=["Júnior/Pleno", "Sênior", "Especialista/Tech Lead"], ordered=True)
V["Grupo porte"] = pd.Categorical(V["Porte da empresa"].astype(str).map({
    "Somente eu (freelancer/proprietário)": "Até 99", "Até 20 colaboradores": "Até 99", "21 a 99 colaboradores": "Até 99",
    "100 a 299 colaboradores": "100 a 499", "300 a 499 colaboradores": "100 a 499", "Mais de 500 colaboradores": "500 ou mais"}),
    categories=["Até 99", "100 a 499", "500 ou mais"], ordered=True)

for k, (c, _, _) in LIKERT.items():
    V[k] = d[c].astype(float)
for k, c in TEMPO.items():
    V["tempo: " + k] = pd.Categorical(d[c], categories=ESCALA_TEMPO, ordered=True)

# Múltipla seleção
OPC = {
    "Ferramentas utilizadas": [("GitHub Copilot", "GitHub Copilot"), ("ChatGPT", "ChatGPT"), ("Claude", "Claude"),
        ("Google Gemini", "Google Gemini"), ("Cursor", "Cursor"), ("LLMs locais", "LLMs locais/código aberto")],
    "Ferramentas homologadas": [("GitHub Copilot", "GitHub Copilot"), ("ChatGPT", "ChatGPT"), ("Claude", "Claude"),
        ("Google Gemini", "Google Gemini"), ("Cursor", "Cursor"), ("Nenhuma oficialmente", "Nenhuma (em testes)")],
    "Modelo de acesso": [("Licença corporativa", "Licença corporativa paga pela empresa"),
        ("Licença individual", "Licença individual paga pelo profissional"), ("Versões gratuitas", "Versões gratuitas")],
    "Atividades do SDLC": [("Escrita de algoritmos", "Escrita de algoritmos/lógica de negócio"),
        ("Refatoração", "Refatoração/otimização de código"), ("Explicação de códigos", "Explicação de códigos"),
        ("Identificação de erros", "Depuração e correção de falhas"), ("Geração de cenários", "Geração de testes/massas de dados"),
        ("Elaboração de documentação", "Documentação técnica"), ("Geração e validação de consultas", "Consultas SQL/migrações"),
        ("Apoio a processos de planejamento", "Planejamento e modelagem de projetos"),
        ("Apoio em Code Review", "Code review, vulnerabilidades e débito técnico"), ("Deploy e monitoramento", "Deploy e monitoramento")],
    "Medidas de segurança": [("Proibição de inserção", "Proibição de dados sensíveis em ferramentas públicas"),
        ("Obrigatoriedade do uso exclusivo", "Uso exclusivo de licenças corporativas"),
        ("Bloqueio de portas", "Bloqueio/restrição de assistentes nas IDEs"),
        ("Não existem diretrizes", "Não existem diretrizes claras"), ("Não sei", "Não sei")],
}
SRC = {"Ferramentas utilizadas": "ferramentas", "Ferramentas homologadas": "homologadas", "Modelo de acesso": "acesso",
       "Atividades do SDLC": "atividades", "Medidas de segurança": "seguranca"}
def separar(txt):
    """Separa respostas de múltipla seleção do Google Forms: vírgula fora de parênteses seguida de maiúscula."""
    partes, atual, prof = [], "", 0
    for i, ch in enumerate(txt):
        prof += (ch == "(") - (ch == ")")
        if ch == "," and prof == 0 and txt[i + 1:i + 3].strip()[:1].isupper():
            partes.append(atual.strip()); atual = ""
        else:
            atual += ch
    return [p for p in partes + [atual.strip()] if p]

OUTRAS = {}
MS = {}
for nome, opcoes in OPC.items():
    tokens = d[C[SRC[nome]]].fillna("").map(separar)
    m = pd.DataFrame({rot: tokens.map(lambda ts: any(x.startswith(t) for x in ts)) for t, rot in opcoes})
    resto = tokens.map(lambda ts: [x.strip(" .") for x in ts if not any(x.startswith(t) for t, _ in opcoes)])
    if resto.map(len).any():
        m["Outras"] = resto.map(len) > 0
        OUTRAS[nome] = sorted(set(sum(resto.tolist(), [])))
    MS[nome] = m
print("Outras:", OUTRAS)

# --------------------------------------------------------------------------------------
# 2-3. Estatística descritiva
# --------------------------------------------------------------------------------------
def freq(cat):
    s = pd.Series(cat)
    t = s.value_counts(sort=False).rename("n").to_frame()
    if isinstance(s.dtype, pd.CategoricalDtype):
        t = t.reindex(s.cat.categories, fill_value=0)
    t = t[t["n"] > 0]
    t["%"] = (t["n"] / t["n"].sum() * 100).round(1)
    t.index.name = "Categoria"
    return t

def freq_ms(m):
    t = pd.DataFrame({"n": m.sum()}).sort_values("n", ascending=False)
    t["% dos respondentes"] = (t["n"] / len(m) * 100).round(1)
    t.index.name = "Opção"
    return t

def moda(x):
    vc = pd.Series(x).value_counts()
    return "/".join(str(int(v)) for v in sorted(vc[vc == vc.max()].index))

lik_rows = []
for k, (_, rot, bloco) in LIKERT.items():
    x = V[k].dropna()
    lik_rows.append({"Código": k, "Bloco": bloco, "Afirmação": rot, "n": len(x),
        "Mediana": x.median(), "Moda": moda(x), "Q1": x.quantile(.25), "Q3": x.quantile(.75),
        "Média": round(x.mean(), 2), "DP": round(x.std(ddof=1), 2),
        "% Discordância (1-2)": round((x <= 2).mean() * 100, 1), "% Neutro (3)": round((x == 3).mean() * 100, 1),
        "% Concordância (4-5)": round((x >= 4).mean() * 100, 1),
        **{f"n({i})": int((x == i).sum()) for i in range(1, 6)}})
LIK = pd.DataFrame(lik_rows)

tempo_rows = []
for k in TEMPO:
    s = V["tempo: " + k]; codes = pd.Series(s.cat.codes, dtype=float).replace(-1, np.nan) + 1
    tempo_rows.append({"Atividade": k, "n": int(codes.notna().sum()),
        **{e: int((s == e).sum()) for e in ESCALA_TEMPO},
        "% Diminuiu (total)": round(codes.le(2).mean() * 100, 1), "% Permaneceu igual": round(codes.eq(3).mean() * 100, 1),
        "% Aumentou (total)": round(codes.ge(4).mean() * 100, 1), "Mediana (1=diminuiu muito ... 5=aumentou muito)": codes.median()})
TEMPO_T = pd.DataFrame(tempo_rows)

# --------------------------------------------------------------------------------------
# 4. Bivariada exploratória
# --------------------------------------------------------------------------------------
def fdr_bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def biv(grupo):
    rows = []
    gs = V[grupo].cat.categories
    for k, (_, rot, bloco) in LIKERT.items():
        amostras = [V.loc[V[grupo] == g, k].dropna() for g in gs]
        H, p = stats.kruskal(*amostras)
        n = sum(len(a) for a in amostras)
        r = {"Código": k, "Afirmação": rot}
        for g, a in zip(gs, amostras):
            r[f"{g} (n={len(a)}) - Mediana"] = a.median()
            r[f"{g} (n={len(a)}) - % Concordância"] = round((a >= 4).mean() * 100, 1)
        r.update({"H (Kruskal-Wallis)": round(H, 3), "p": round(p, 4), "ε² (tamanho de efeito)": round(H / (n - 1), 3)})
        rows.append(r)
    t = pd.DataFrame(rows); t["p ajustado (FDR)"] = fdr_bh(t["p"]).round(4)
    return t

BIV_SEN, BIV_PORTE = biv("Grupo senioridade"), biv("Grupo porte")

keys = list(LIKERT)
rho = pd.DataFrame(index=keys, columns=keys, dtype=float); pv = rho.copy()
for a in keys:
    for b in keys:
        r_, p_ = stats.spearmanr(V[a], V[b], nan_policy="omit")
        rho.loc[a, b], pv.loc[a, b] = r_, p_
pares = []
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        pares.append({"kA": a, "kB": b, "Item A": LIKERT[a][1], "Item B": LIKERT[b][1], "ρ de Spearman": round(rho.loc[a, b], 3), "p": round(pv.loc[a, b], 4)})
PARES = pd.DataFrame(pares); PARES["p ajustado (FDR)"] = fdr_bh(PARES["p"]).round(4)
PARES = PARES.sort_values("p").reset_index(drop=True)

def cross(lin, colg):
    t = pd.crosstab(V[lin], V[colg], dropna=True)
    pct = (t / t.sum() * 100).round(1)
    out = t.astype(str) + " (" + pct.astype(str) + "%)"
    out.loc["Total (n)"] = t.sum().astype(str)
    return out

CROSS = {
    "Posicionamento × Porte": cross("Posicionamento da empresa", "Grupo porte"),
    "Treinamento × Porte": cross("Treinamento", "Grupo porte"),
    "Frequência × Senioridade": cross("Frequência de uso", "Grupo senioridade"),
    "Ajustes × Senioridade": cross("Frequência de ajustes no código da IA", "Grupo senioridade"),
}
# testes ordinais complementares (Kruskal-Wallis) para as tabelas cruzadas com variável ordinal
KW_EXTRA = []
for lin, g in [("Frequência de uso", "Grupo senioridade"), ("Frequência de ajustes no código da IA", "Grupo senioridade"),
               ("Treinamento", "Grupo porte")]:
    sub = V[V[lin].astype(str) != "Não sei"]
    am = [pd.Series(sub.loc[sub[g] == c, lin].cat.codes) for c in V[g].cat.categories]
    H, p = stats.kruskal(*am); KW_EXTRA.append({"Variável": lin, "Grupo": g, "H": round(H, 3), "p": round(p, 4)})
KW_EXTRA = pd.DataFrame(KW_EXTRA)

# --------------------------------------------------------------------------------------
# 5. Codificação qualitativa (codificação preliminar - revisar com a orientadora)
# --------------------------------------------------------------------------------------
CATS = {
    "P+ Ganho de velocidade e produtividade": ["R03", "R04", "R11", "R13", "R21", "R23", "R28", "R30"],
    "P+ Automação de tarefas repetitivas, testes e documentação": ["R03", "R09", "R13", "R15", "R27"],
    "P+ Compreensão de código e integração a projetos": ["R01", "R06", "R24"],
    "P+ Refatoração e modernização de código": ["R08", "R14", "R19"],
    "P+ Depuração e resolução de problemas": ["R05", "R25", "R29"],
    "P+ Planejamento e apoio a todo o ciclo de desenvolvimento": ["R20", "R26"],
    "N- Erros, bugs e falhas de segurança introduzidos pela IA": ["R12", "R14", "R17", "R25"],
    "N- Falta de contexto e limitação em tarefas complexas": ["R01", "R03", "R11", "R14"],
    "N- Necessidade de supervisão humana e de contexto no prompt": ["R11", "R27"],
    "N- Pressão organizacional e expectativas da liderança": ["R22", "R30"],
    "O  Dependência/automatismo no uso": ["R18"],
    "O  Rápida evolução das ferramentas": ["R10"],
    "O  Sem impacto percebido": ["R02"],
}
POL = {**{r: "Positiva" for r in "R04 R05 R06 R08 R09 R13 R15 R19 R20 R21 R23 R24 R26 R27 R28 R29".split()},
       **{r: "Mista" for r in "R01 R03 R11 R14 R25 R30".split()},
       **{r: "Negativa" for r in "R12 R17".split()},
       **{r: "Neutra/descritiva" for r in "R02 R10 R18 R22".split()},
       **{r: "Sem relato" for r in "R07 R16".split()}}
CATS2 = {  # questão aberta 2 (apontamentos adicionais)
    "Qualidade depende do contexto/prompt fornecido": ["R01"],
    "Expertise humana continua essencial (risco de 'novos legados')": ["R14", "R26"],
    "Falhas lógicas sutis passam despercebidas no code review": ["R25"],
    "Intensificação do trabalho e troca constante de contexto": ["R22"],
    "Pressão e métricas corporativas de uso de IA": ["R09"],
    "Rápida evolução das ferramentas": ["R10"],
    "Reconfiguração do papel: IA lendo artefatos de IA, humano como orquestrador": ["R26"],
    "Sugestões de temas (gestão de projetos, impactos sociais, cognição, visão das empresas)": ["R04", "R06", "R18", "R24"],
}
QUAL = pd.DataFrame({"ID": d["ID"], "Experiência marcante (aberta 1)": d[C["aberta1"]].astype(str).str.strip(),
                     "Apontamentos (aberta 2)": d[C["aberta2"]].astype(str).str.strip()})
QUAL["Polaridade (aberta 1)"] = QUAL["ID"].map(POL)
QUAL["Categorias (aberta 1)"] = QUAL["ID"].map(lambda r: "; ".join(k[3:] for k, v in CATS.items() if r in v))
QUAL["Categorias (aberta 2)"] = QUAL["ID"].map(lambda r: "; ".join(k for k, v in CATS2.items() if r in v))
CAT_T = pd.DataFrame([{"Tipo": {"P+": "Benefício", "N-": "Desafio", "O ": "Outro"}[k[:2]], "Categoria": k[3:], "n": len(v),
                       "% dos relatos válidos": round(len(v) / 28 * 100, 1), "Respondentes": ", ".join(v)} for k, v in CATS.items()])
POL_T = freq(pd.Categorical(QUAL["Polaridade (aberta 1)"], categories=["Positiva", "Mista", "Negativa", "Neutra/descritiva", "Sem relato"]))
assert QUAL["Polaridade (aberta 1)"].notna().all()

# --------------------------------------------------------------------------------------
# Gráficos
# --------------------------------------------------------------------------------------
FIGS = []  # (arquivo, legenda)

def estilo(ax, eixo="x"):
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.spines["left" if eixo == "x" else "bottom"].set_color(BASE)
    ax.spines["bottom" if eixo == "x" else "left"].set_visible(False)
    ax.grid(axis=eixo, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.tick_params(length=0)

def salvar(fig, nome, legenda):
    fig.savefig(G / f"{nome}.png"); plt.close(fig); FIGS.append((f"{nome}.png", legenda))

def wrap(t, w=42):
    import textwrap; return "\n".join(textwrap.wrap(t, w))

def barras(t, nome, legenda, pct_col, w=48, ordenar=False):
    t = t.copy()
    if ordenar: t = t.sort_values("n")
    else: t = t.iloc[::-1]
    h = 0.42 * len(t) + 0.5
    fig, ax = plt.subplots(figsize=(6.3, h))
    y = np.arange(len(t))
    ax.barh(y, t["n"], height=0.62, color=SEQ)
    ax.set_yticks(y, [wrap(str(i), w) for i in t.index])
    mx = t["n"].max()
    for yi, (n, p) in enumerate(zip(t["n"], t[pct_col])):
        ax.text(n + mx * 0.015, yi, f"{n} ({p:.1f}%)".replace(".", ","), va="center", color=INK, fontsize=8.5)
    ax.set_xlim(0, mx * 1.22); ax.set_xlabel("Número de respondentes")
    estilo(ax); salvar(fig, nome, legenda)

def likert_div(chaves, nome, legenda, rotulos=None, escala=("Discordo totalmente", "Discordo", "Neutro", "Concordo", "Concordo totalmente"), cores=DIV5):
    rows = []
    for k in chaves:
        x = V[k].dropna() if not isinstance(k, tuple) else k[1]
        rows.append([(x == i).mean() * 100 for i in range(1, 6)])
    P = np.array(rows)
    labels = rotulos or [LIKERT[k][1] for k in chaves]
    ordem = np.argsort(P[:, 3] + P[:, 4])  # mais concordância no topo
    P = P[ordem]; labels = [labels[i] for i in ordem]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(labels) + 1.1))
    y = np.arange(len(labels))
    left = -(P[:, 0] + P[:, 1] + P[:, 2] / 2)
    for j in range(5):
        ax.barh(y, P[:, j], left=left, height=0.64, color=cores[j], edgecolor=SURF, linewidth=1.2, label=escala[j])
        for yi in range(len(y)):
            if P[yi, j] >= 9:
                cor = SURF if j in (0, 4) else INK
                ax.text(left[yi] + P[yi, j] / 2, yi, f"{P[yi, j]:.0f}%", ha="center", va="center", fontsize=7.5, color=cor)
        left = left + P[:, j]
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, [wrap(l, 46) for l in labels])
    ext = max((P[:, 0] + P[:, 1] + P[:, 2] / 2).max(), (P[:, 3] + P[:, 4] + P[:, 2] / 2).max())
    lim = np.ceil((ext + 5) / 10) * 10
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{abs(v):.0f}%"))
    estilo(ax)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.4, 1.0), frameon=False, fontsize=7.5, handlelength=1, columnspacing=1)
    salvar(fig, nome, legenda)

def agrupado(grupo, chaves, nome, legenda):
    gs = list(V[grupo].cat.categories)
    ns = [int((V[grupo] == g).sum()) for g in gs]
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(chaves) + 1.2))
    y = np.arange(len(chaves))[::-1]; hb = 0.24
    for j, g in enumerate(gs):
        # percentual sem arredondamento prévio, para o rótulo ser arredondado uma única vez
        vals = [(V.loc[V[grupo] == g, k].dropna() >= 4).mean() * 100 for k in chaves]
        ax.barh(y + (1 - j) * hb, vals, height=hb - 0.02, color=CAT[j], label=f"{g} (n={ns[j]})")
        for yi, v in zip(y, vals):
            ax.text(v + 1, yi + (1 - j) * hb, f"{v:.0f}%", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, [wrap(LIKERT[k][1], 44) for k in chaves]); ax.set_xlim(0, 112)
    ax.set_xlabel("% de concordância (respostas 4 e 5)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    estilo(ax)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.35, 1.0), frameon=False, fontsize=8)
    salvar(fig, nome, legenda)

def empilhado100(lin, grupo, nome, legenda, cores):
    t = pd.crosstab(V[grupo], V[lin]); t = t.loc[:, t.sum() > 0]
    pct = t.div(t.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(pct) + 1.4))
    y = np.arange(len(pct))[::-1]; left = np.zeros(len(pct))
    for j, c in enumerate(pct.columns):
        ax.barh(y, pct[c], left=left, height=0.6, color=cores[j], edgecolor=SURF, linewidth=1.2, label=c)
        for yi, v, l in zip(y, pct[c], left):
            if v >= 9: ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", fontsize=7.5, color=SURF if j in (0,) else INK)
        left += pct[c].values
    ax.set_yticks(y, [f"{g} (n={t.loc[g].sum()})" for g in pct.index]); ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    estilo(ax)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.4, 1.0), frameon=False, fontsize=7.5)
    salvar(fig, nome, legenda)

FONTE = "Fonte: dados da pesquisa (2026)."
TAB = {}  # tabelas para o Excel
perfil = ["Atuação", "Gênero", "Senioridade", "Tempo de experiência", "Porte da empresa", "Modelo de trabalho"]
for i, v in enumerate(perfil, 1):
    t = freq(V[v]); TAB[f"Perfil - {v}"] = t
    barras(t, f"G{i:02d}_perfil_{['atuacao', 'genero', 'senioridade', 'experiencia', 'porte', 'modelo_trabalho'][i - 1]}", f"Distribuição dos respondentes por {v.lower()} (n = {N})", "%")

for v, nome in [("Ferramentas utilizadas", "G07_ferramentas_utilizadas"), ("Ferramentas homologadas", "G08_ferramentas_homologadas"),
                ("Modelo de acesso", "G09_modelo_acesso")]:
    t = freq_ms(MS[v]); TAB[v] = t
    barras(t, nome, f"{v} (múltipla seleção; % sobre n = {N})", "% dos respondentes", ordenar=True)
t = freq(V["Frequência de uso"]); TAB["Frequência de uso"] = t
barras(t, "G10_frequencia_uso", f"Frequência de uso de assistentes de IAG (n = {N})", "%")
t = freq_ms(MS["Atividades do SDLC"]); TAB["Atividades do SDLC"] = t
barras(t, "G11_atividades_sdlc", f"Atividades do ciclo de desenvolvimento apoiadas por IAG (múltipla seleção; % sobre n = {N})", "% dos respondentes", ordenar=True)

likert_div([k for k in LIKERT if LIKERT[k][2] == "Práticas de trabalho"], "G12_likert_praticas",
           f"Percepção sobre impactos nas práticas de trabalho (n = {N})")
# tempo: reaproveita a função com séries codificadas (1=diminuiu muito ... 5=aumentou muito)
for k in TEMPO:
    V["_t_" + k] = pd.Series(V["tempo: " + k].cat.codes, dtype=float).replace(-1, np.nan) + 1
likert_div(["_t_" + k for k in TEMPO], "G13_tempo_atividades",
           f"Percepção de alteração do tempo gasto por atividade (n = {N})", rotulos=list(TEMPO), escala=ESCALA_TEMPO, cores=DIV5[::-1])
t = freq(V["Frequência de ajustes no código da IA"]); TAB["Ajustes no código da IA"] = t
barras(t, "G14_ajustes_codigo", f"Frequência de ajustes no código gerado pela IA antes da integração (n = {N})", "%")
likert_div([k for k in LIKERT if LIKERT[k][2] == "Produtividade, qualidade e autonomia"], "G15_likert_produtividade",
           f"Percepção sobre produtividade, qualidade e autonomia (n = {N})")
for v, nome in [("Posicionamento da empresa", "G16_posicionamento"), ("Treinamento", "G17_treinamento")]:
    t = freq(V[v]); TAB[v] = t
    barras(t, nome, f"{'Posicionamento da empresa quanto ao uso de IAG' if v.startswith('Pos') else 'Oferta de treinamento sobre IAG pela empresa'} (n = {N})", "%")
t = freq_ms(MS["Medidas de segurança"]); TAB["Medidas de segurança"] = t
barras(t, "G18_seguranca", f"Medidas de segurança da informação adotadas para uso de IAG (múltipla seleção; % sobre n = {N})", "% dos respondentes", ordenar=True)
likert_div([k for k in LIKERT if LIKERT[k][2] == "Cultura organizacional"], "G19_likert_cultura",
           f"Percepção sobre cultura organizacional e uso de IAG (n = {N})")

# mesmo conjunto de afirmações nos dois gráficos, para permitir a comparação entre eles
CHAVE_BIV = ["rotina", "velocidade", "qualidade", "controle", "compreensao", "depuracao", "dependencia", "lideranca"]
agrupado("Grupo senioridade", CHAVE_BIV, "G20_concordancia_senioridade",
         "Percentual de concordância com as afirmações, por grupo de senioridade (n = 30)")
n_porte = int(V["Grupo porte"].notna().sum())
agrupado("Grupo porte", CHAVE_BIV, "G21_concordancia_porte",
         f"Percentual de concordância com as afirmações, por porte da empresa (n = {n_porte})")
empilhado100("Posicionamento da empresa", "Grupo porte", "G22_posicionamento_porte",
             f"Posicionamento da empresa quanto ao uso de IAG, por porte (n = {n_porte})", ["#1c5cab", "#86b6ef", "#d5d4cf"])
empilhado100("Treinamento", "Grupo porte", "G23_treinamento_porte",
             f"Oferta de treinamento sobre IAG, por porte da empresa (n = {n_porte})", ["#1c5cab", "#86b6ef", "#f09a99", "#c4302f"])

# Heatmap Spearman (diverging azul-vermelho, células significativas anotadas)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("div", ["#c4302f", "#f09a99", "#f0efec", "#86b6ef", "#1c5cab"])
CURTO = {"rotina": "Rotina alterada", "prompts": "Fluxo mudou p/ prompts", "compreensao": "Compreendo menos", "depuracao": "Depuração + esforço",
         "dependencia": "Dependência", "testes": "Valida por testes", "velocidade": "Velocidade", "simples": "Ganho só no simples",
         "qualidade": "Qualidade atende", "falhas": "Falhas sutis", "controle": "Controle total", "lideranca": "Liderança incentiva",
         "confortavel": "Confortável compartilhar"}
fig, ax = plt.subplots(figsize=(7.2, 6.2))
M = rho.values.astype(float).copy(); mask = np.triu(np.ones_like(M, bool))
M, P_ = M[1:, :-1], pv.values[1:, :-1]; mask = np.triu(np.ones_like(M, bool), k=1)
im = ax.imshow(np.ma.array(M, mask=mask), cmap=cmap, vmin=-1, vmax=1)
for i in range(len(M)):
    for j in range(i + 1):
        if P_[i, j] < 0.05:
            ax.text(j, i, f"{M[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7,
                    color=SURF if abs(M[i, j]) > 0.62 else INK, fontweight="bold")
ax.set_xticks(range(len(keys) - 1), [CURTO[k] for k in keys[:-1]], rotation=45, ha="right")
ax.set_yticks(range(len(keys) - 1), [CURTO[k] for k in keys[1:]])
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.outline.set_visible(False); cb.set_label("ρ de Spearman", color=INK2)
salvar(fig, "A1_matriz_spearman", f"Matriz completa de correlação de Spearman entre as afirmações (n = {N}; valores exibidos apenas para p < 0,05)")

# Gráfico simples: apenas os pares confirmados após o ajuste FDR
sig = PARES[PARES["p ajustado (FDR)"] < 0.05].sort_values("ρ de Spearman")
fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(sig) + 0.9))
y = np.arange(len(sig))
# ρ sem arredondamento prévio, para o rótulo ser arredondado uma única vez
rho_sig = [rho.loc[a, b] for a, b in zip(sig["kA"], sig["kB"])]
ax.barh(y, rho_sig, height=0.6, color=SEQ)
ax.set_yticks(y, [f"{CURTO[a]}  ×  {CURTO[b]}" for a, b in zip(sig["kA"], sig["kB"])])
for yi, r_ in zip(y, rho_sig):
    ax.text(r_ + 0.015, yi, f"ρ = {r_:.2f}".replace(".", ","), va="center", fontsize=8.5, color=INK)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.set_xlim(0, 1); ax.set_xlabel("Força da relação (ρ de Spearman: 0 = nenhuma relação; 1 = relação perfeita)")
estilo(ax)
salvar(fig, "G24_correlacoes_confirmadas", f"Pares de afirmações com relação estatisticamente confirmada (correlação de Spearman, n = {N})")

# Qualitativo
ct = CAT_T.copy(); ct.index = [("(+) " if t == "Benefício" else "(−) " if t == "Desafio" else "") + c for t, c in zip(ct["Tipo"], ct["Categoria"])]
fig, ax = plt.subplots(figsize=(7.2, 0.4 * len(ct) + 0.6))
ct = ct.sort_values("n"); y = np.arange(len(ct))
cores = [CAT[0] if t == "Benefício" else CAT[1] if t == "Desafio" else "#b4b2a9" for t in ct["Tipo"]]
ax.barh(y, ct["n"], height=0.62, color=cores)
ax.set_yticks(y, [wrap(c, 52) for c in ct.index])
for yi, n in enumerate(ct["n"]): ax.text(n + 0.1, yi, str(n), va="center", fontsize=8.5)
ax.set_xlabel("Número de relatos (um relato pode ter mais de uma categoria)"); ax.set_xlim(0, ct["n"].max() + 1.2)
ax.legend(handles=[Patch(color=CAT[0], label="Benefício"), Patch(color=CAT[1], label="Desafio"), Patch(color="#b4b2a9", label="Outro")],
          ncol=3, loc="lower center", bbox_to_anchor=(0.3, 1.0), frameon=False, fontsize=8)
estilo(ax); salvar(fig, "G25_categorias_qualitativas", "Categorias temáticas identificadas nos relatos de experiência (28 relatos válidos)")
barras(POL_T, "G26_polaridade_relatos", f"Polaridade dos relatos de experiência com IAG (n = {N})", "%")

# --------------------------------------------------------------------------------------
# Exportação
# --------------------------------------------------------------------------------------
xl = OUT / "tabelas_resultados.xlsx"
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    pd.DataFrame(list(fluxo.items()), columns=["Etapa", "n"]).to_excel(w, sheet_name="0 Fluxo da amostra", index=False)
    CLASS = pd.DataFrame([
        ("Atuação, Gênero, Modelo de trabalho, Posicionamento da empresa", "Qualitativa nominal", "Frequência absoluta e relativa"),
        ("Ferramentas utilizadas/homologadas, Modelo de acesso, Atividades do SDLC, Medidas de segurança", "Qualitativa nominal (múltipla seleção)", "Frequência; % sobre o total de respondentes"),
        ("Senioridade, Tempo de experiência, Porte, Frequência de uso, Ajustes no código, Treinamento, Alteração do tempo por atividade", "Qualitativa ordinal", "Frequência; mediana quando aplicável"),
        ("13 afirmações em escala Likert de 5 pontos", "Ordinal (itens analisados individualmente)", "Mediana, moda, Q1-Q3, % concordância/neutro/discordância; média e DP complementares"),
        ("Duas questões abertas", "Qualitativa textual", "Análise de conteúdo / codificação aberta"),
    ], columns=["Variáveis", "Classificação", "Tratamento"])
    CLASS.to_excel(w, sheet_name="1 Classificação", index=False)
    r = 0
    for nome, t in TAB.items():
        pd.DataFrame([[nome]]).to_excel(w, sheet_name="2 Frequências", startrow=r, index=False, header=False)
        t.to_excel(w, sheet_name="2 Frequências", startrow=r + 1); r += len(t) + 4
    for nome, o in OUTRAS.items():
        pd.DataFrame([[f"'Outras' em {nome}: " + ", ".join(o)]]).to_excel(w, sheet_name="2 Frequências", startrow=r, index=False, header=False); r += 1
    LIK.to_excel(w, sheet_name="3 Likert descritiva", index=False)
    TEMPO_T.to_excel(w, sheet_name="4 Tempo por atividade", index=False)
    BIV_SEN.to_excel(w, sheet_name="5 Likert x Senioridade", index=False)
    BIV_PORTE.to_excel(w, sheet_name="6 Likert x Porte", index=False)
    r = 0
    for nome, t in CROSS.items():
        pd.DataFrame([[nome]]).to_excel(w, sheet_name="7 Tabelas cruzadas", startrow=r, index=False, header=False)
        t.to_excel(w, sheet_name="7 Tabelas cruzadas", startrow=r + 1); r += len(t) + 4
    KW_EXTRA.to_excel(w, sheet_name="7 Tabelas cruzadas", startrow=r + 1, index=False)
    PARES.to_excel(w, sheet_name="8 Spearman pares", index=False)
    rho.rename(index=CURTO, columns=CURTO).round(3).to_excel(w, sheet_name="9 Spearman matriz")
    CAT_T.to_excel(w, sheet_name="10 Categorias qualitativas", index=False)
    QUAL.to_excel(w, sheet_name="11 Codificação respostas", index=False)
    pd.DataFrame(FIGS, columns=["Arquivo", "Legenda"]).assign(Fonte=FONTE).to_excel(w, sheet_name="12 Lista de gráficos", index=False)

# base anonimizada (sem carimbo de data/hora)
anon = V.drop(columns=[c for c in V.columns if c.startswith("_t_")]).copy()
for nome, m in MS.items():
    for c in m.columns: anon[f"{nome}: {c}"] = m[c].values.astype(int)
anon.to_excel(OUT / "base_anonimizada.xlsx", index=False)

json.dump({"N": N, "fluxo": fluxo, "outras": OUTRAS, "figs": FIGS,
           "lik": LIK.to_dict("records"), "tempo": TEMPO_T.to_dict("records"),
           "biv_sen": BIV_SEN.to_dict("records"), "biv_porte": BIV_PORTE.to_dict("records"),
           "pares_sig": PARES[PARES["p"] < .05].to_dict("records"), "kw_extra": KW_EXTRA.to_dict("records"),
           "tab": {k: t.reset_index().to_dict("records") for k, t in TAB.items()},
           "cross": {k: t.reset_index().to_dict("records") for k, t in CROSS.items()},
           "cat": CAT_T.to_dict("records"), "pol": POL_T.reset_index().to_dict("records")},
          open(OUT / "_resumo.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("OK", len(FIGS), "gráficos")
