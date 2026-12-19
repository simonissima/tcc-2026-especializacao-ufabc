# Scripts de análise do TCC

Adoção de ferramentas de IA generativa por equipes de desenvolvimento em empresas brasileiras.
Simone Shiozawa, UFABC, 2026.

- `analise.py`: limpeza, anonimização, estatística descritiva, Kruskal-Wallis, Spearman, ajuste de Benjamini-Hochberg, codificação qualitativa e gráficos.
- `sensibilidade.py`: ajuste dos testes complementares, análise sem o respondente freelancer, permutação e indicador de ferramentas não homologadas.
- `requirements.txt`: bibliotecas utilizadas e versões.

## Como executar

```
pip install -r requirements.txt
python analise.py respostas.xlsx saida
python sensibilidade.py saida
```

`respostas.xlsx` é a planilha exportada do Google Formulários. As respostas não estão neste repositório, para preservar o anonimato dos participantes.

Os scripts foram elaborados com apoio de IA generativa (Claude, Anthropic), conforme declarado no trabalho.
