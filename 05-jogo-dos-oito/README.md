# Trabalho Prático 05 — Jogo dos Oito (Métodos de Busca)

Jogo dos Oito em Python com interface gráfica (tkinter), resolvido por **busca em amplitude (BFS)**
e por **A\*** com a Distância de Manhattan como heurística. Objetivo do tabuleiro: `1 2 3 / 8 _ 4 / 7 6 5`.

![Interface](gui_captura.png)

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `jogo_oito.py` | estados, movimentos, regra de solubilidade, BFS e A* |
| `interface.py` | interface gráfica: Novo Jogo, Embaralhar, Resolver com BFS/A*, Anterior e Próximo |
| `testes_desempenho.py` | comparação das duas buscas em 30 estados sorteados (semente 42) |
| `relatorio.pdf` | relatório do trabalho |
| `apresentacao_jogo_oito.pptx` | slides da apresentação |

## Como executar

```bash
python interface.py             # jogo
python testes_desempenho.py     # comparação BFS x A*
```

Requer Python 3 com tkinter. Sem bibliotecas externas.

## Resultados (30 estados)

| | BFS | A* |
|---|---|---|
| Nós expandidos (média) | 99.577 | 1.333 |
| Redução média de nós | | 98,85% |
| Speedup médio (tempo) | | 48,0x |

As duas buscas encontram solução com o mesmo número de movimentos (ótima); o A* chega nela
examinando muito menos estados.
