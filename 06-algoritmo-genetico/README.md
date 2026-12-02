# Trabalho Prático 06: Algoritmo Genético

Algoritmo Genético (AG) em Python que maximiza **f(x) = x · sen(10πx) + 2** em [−1, 2].
Cromossomo binário de 22 bits, seleção por roleta, cruzamento de um ponto, mutação bit a bit,
elitismo e parada por número de gerações, por meta de aptidão ou por convergência.

![Evolução da aptidão](grafico_evolucao_cor.png)

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `algoritmo_genetico.py` | o AG (só biblioteca padrão) e uma execução de exemplo |
| `experimentos.py` | influência dos parâmetros (50 execuções por configuração) e gráficos |
| `relatorio.pdf` | relatório do trabalho |
| `apresentacao_algoritmo_genetico.pptx` | slides da apresentação |

## Como executar

```bash
python algoritmo_genetico.py    # evolução da aptidão (semente 42)
python experimentos.py          # tabelas dos parâmetros e gráficos (requer numpy e matplotlib)
```

## Resultados

Com população 50, cruzamento 0,8, mutação 0,01 e 100 gerações, o AG chega a x = 1,850548 e
f(x) = 3,850274, o máximo global da função.

| Parâmetro | Efeito no acerto (50 execuções) |
|---|---|
| População | 46% com 10 indivíduos, 100% com 100 |
| Mutação | 62% sem mutação, 100% com 0,05 |
| Cruzamento | efeito pequeno; acelera a convergência |
