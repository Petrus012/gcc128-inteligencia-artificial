"""
Jogo dos Oito: comparacao de desempenho entre BFS e A*.

Para cada estado inicial soluvel sorteado, roda as duas buscas e mede:
  - nos expandidos (nos cujos sucessores foram gerados);
  - tempo de execucao em segundos;
  - reducao percentual de nos do A* sobre o BFS;
  - speedup (tempo do BFS dividido pelo tempo do A*).

Execute com:  python testes_desempenho.py [quantidade_de_estados]
"""
import random
import statistics
import sys
from itertools import permutations

from jogo_oito import (OBJETIVO, eh_soluvel, sucessores, busca_amplitude,
                       busca_a_estrela, solucao_valida)

SEMENTE = 42
QUANTIDADE = 30       # estados iniciais sorteados
REPETICOES = 3        # cada busca e cronometrada varias vezes (vale o menor tempo)


def verificar_regra_de_solubilidade():
    """Confere a regra da paridade de inversoes: gera por busca exaustiva todos
    os estados alcancaveis a partir do objetivo e compara com eh_soluvel em
    cada uma das 9! permutacoes."""
    alcancaveis = {OBJETIVO}
    fronteira = [OBJETIVO]
    while fronteira:
        nova = []
        for estado in fronteira:
            for _, vizinho in sucessores(estado):
                if vizinho not in alcancaveis:
                    alcancaveis.add(vizinho)
                    nova.append(vizinho)
        fronteira = nova
    total = 0
    for permutacao in permutations(range(9)):
        total += 1
        assert (permutacao in alcancaveis) == eh_soluvel(permutacao), permutacao
    print(f"Regra de solubilidade (paridade das inversoes): confere nas {total} "
          f"permutacoes; {len(alcancaveis)} estados alcancaveis.\n")


def sortear_estados(quantidade, semente):
    """Sorteia permutacoes aleatorias ate juntar `quantidade` estados que
    realmente levam ao objetivo (paridade de inversoes correta) e que nao
    sejam o proprio objetivo."""
    rng = random.Random(semente)
    estados = []
    while len(estados) < quantidade:
        pecas = list(range(9))
        rng.shuffle(pecas)
        estado = tuple(pecas)
        if estado != OBJETIVO and eh_soluvel(estado):
            estados.append(estado)
    return estados


def medir(busca, inicial, repeticoes):
    """Roda a busca varias vezes. Os nos expandidos nao mudam entre as
    execucoes; do tempo fica o menor valor, que sofre menos interferencia."""
    resultados = [busca(inicial) for _ in range(repeticoes)]
    melhor = min(resultados, key=lambda r: r.tempo)
    return melhor


def main():
    quantidade = int(sys.argv[1]) if len(sys.argv) > 1 else QUANTIDADE
    verificar_regra_de_solubilidade()
    estados = sortear_estados(quantidade, SEMENTE)

    # Aquecimento: a primeira chamada de qualquer funcao e mais lenta.
    busca_amplitude(estados[0])
    busca_a_estrela(estados[0])

    print(f"Estado objetivo: {OBJETIVO}")
    print(f"{quantidade} estados iniciais soluveis (semente {SEMENTE}), "
          f"{REPETICOES} repeticoes por busca\n")
    cabecalho = (f"{'#':>3} {'passos':>6} | {'nos BFS':>8} {'nos A*':>7} | "
                 f"{'tempo BFS':>10} {'tempo A*':>9} | {'reducao':>8} {'speedup':>8}")
    print(cabecalho)
    print("-" * len(cabecalho))

    linhas = []
    for numero, inicial in enumerate(estados, start=1):
        bfs = medir(busca_amplitude, inicial, REPETICOES)
        astar = medir(busca_a_estrela, inicial, REPETICOES)

        # Corretude: as duas solucoes precisam ser validas e de mesmo tamanho
        # (BFS e A* com heuristica admissivel devolvem solucao otima).
        assert solucao_valida(bfs, inicial), f"BFS invalido no estado {inicial}"
        assert solucao_valida(astar, inicial), f"A* invalido no estado {inicial}"
        assert bfs.passos == astar.passos, f"tamanhos diferentes em {inicial}"

        reducao = (1 - astar.expandidos / bfs.expandidos) * 100
        speedup = bfs.tempo / astar.tempo
        linhas.append((bfs.passos, bfs.expandidos, astar.expandidos,
                       bfs.tempo, astar.tempo, reducao, speedup))
        print(f"{numero:>3} {bfs.passos:>6} | {bfs.expandidos:>8} {astar.expandidos:>7} | "
              f"{bfs.tempo:>9.4f}s {astar.tempo:>8.4f}s | "
              f"{reducao:>7.2f}% {speedup:>7.1f}x")

    colunas = list(zip(*linhas))
    passos, nos_bfs, nos_astar, t_bfs, t_astar, reducoes, speedups = colunas

    print("\nResumo")
    print(f"  Solucoes validas e de mesmo tamanho nos dois metodos: {quantidade}/{quantidade}")
    print(f"  Passos da solucao:   media {statistics.mean(passos):.1f}  "
          f"(min {min(passos)}, max {max(passos)})")
    print(f"  Nos expandidos BFS:  media {statistics.mean(nos_bfs):.0f}  "
          f"mediana {statistics.median(nos_bfs):.0f}")
    print(f"  Nos expandidos A*:   media {statistics.mean(nos_astar):.0f}  "
          f"mediana {statistics.median(nos_astar):.0f}")
    print(f"  Tempo BFS:           media {statistics.mean(t_bfs):.4f} s  "
          f"mediana {statistics.median(t_bfs):.4f} s")
    print(f"  Tempo A*:            media {statistics.mean(t_astar):.4f} s  "
          f"mediana {statistics.median(t_astar):.4f} s")
    print(f"  Reducao de nos:      media {statistics.mean(reducoes):.2f}%  "
          f"(min {min(reducoes):.2f}%, max {max(reducoes):.2f}%)")
    print(f"  Speedup do A*:       media {statistics.mean(speedups):.1f}x  "
          f"mediana {statistics.median(speedups):.1f}x  "
          f"(min {min(speedups):.1f}x, max {max(speedups):.1f}x)")
    print(f"  Totais:              reducao {(1 - sum(nos_astar) / sum(nos_bfs)) * 100:.2f}%  "
          f"speedup {sum(t_bfs) / sum(t_astar):.1f}x")


if __name__ == "__main__":
    main()
