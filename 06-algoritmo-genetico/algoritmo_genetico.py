"""TP06 - Algoritmo Genetico (GCC128 - Inteligencia Artificial, UFLA).

Maximiza f(x) = x * sin(10 * pi * x) + 2 no intervalo [-1, 2] com um AG de
codificacao binaria. Operadores: selecao por roleta, cruzamento de um ponto,
mutacao bit a bit e elitismo. Parada por numero de geracoes, por meta de aptidao
(atingida por varias geracoes seguidas) ou por convergencia (a melhor aptidao deixa
de melhorar por varias geracoes seguidas).

Uso:  python algoritmo_genetico.py
"""
import math
import random

# ----------------------------------------------------------- problema
X_MIN, X_MAX = -1.0, 2.0
N_BITS = 22                      # 2**22 pontos no intervalo: precisao de ~7e-7


def f(x):
    """Funcao a ser maximizada (varios maximos locais, um global)."""
    return x * math.sin(10 * math.pi * x) + 2.0


# ------------------------------------------------------- codificacao
def decodificar(cromossomo):
    """Lista de bits -> numero real em [X_MIN, X_MAX]."""
    inteiro = 0
    for bit in cromossomo:
        inteiro = (inteiro << 1) | bit
    return X_MIN + inteiro * (X_MAX - X_MIN) / (2 ** len(cromossomo) - 1)


def aptidao(cromossomo):
    """Aptidao = valor da funcao no ponto decodificado.

    Como o problema e de maximizacao e f(x) > 0 em todo o intervalo, a propria
    f serve de aptidao (e pode ser usada direto na roleta)."""
    return f(decodificar(cromossomo))


# ------------------------------------------------ populacao e operadores
def populacao_inicial(tamanho, rng):
    return [[rng.randint(0, 1) for _ in range(N_BITS)] for _ in range(tamanho)]


def selecao_roleta(populacao, aptidoes, rng):
    """Escolhe um individuo com probabilidade proporcional a aptidao."""
    total = sum(aptidoes)
    ponto = rng.uniform(0, total)
    acumulado = 0.0
    for individuo, apt in zip(populacao, aptidoes):
        acumulado += apt
        if acumulado >= ponto:
            return individuo
    return populacao[-1]


def cruzamento(pai1, pai2, taxa, rng):
    """Cruzamento de um ponto, aplicado com probabilidade `taxa`."""
    if rng.random() < taxa:
        corte = rng.randint(1, N_BITS - 1)
        return pai1[:corte] + pai2[corte:], pai2[:corte] + pai1[corte:]
    return pai1[:], pai2[:]


def mutacao(cromossomo, taxa, rng):
    """Inverte cada bit com probabilidade `taxa`."""
    return [1 - bit if rng.random() < taxa else bit for bit in cromossomo]


# -------------------------------------------------------- algoritmo
def executar(tamanho=50, taxa_cruz=0.8, taxa_mut=0.01, geracoes=100,
             paciencia=None, meta=None, geracoes_meta=3, semente=None):
    """Roda o AG e devolve o historico geracao a geracao.

    paciencia: se informada, o AG para quando a melhor aptidao nao melhora
    (mais que 1e-6) durante esse numero de geracoes seguidas (convergencia).
    meta: se informada, o AG para quando a melhor aptidao fica >= meta durante
    `geracoes_meta` geracoes seguidas (por padrao 3).
    Retorna um dicionario com 'melhor', 'media' (por geracao), 'melhor_x',
    'melhor_aptidao', 'populacoes' (primeira, intermediaria e ultima) e
    'geracoes_executadas'.
    """
    rng = random.Random(semente)
    pop = populacao_inicial(tamanho, rng)
    historico_melhor, historico_media = [], []
    melhor_global, referencia, sem_melhora, na_meta = None, None, 0, 0
    instantaneos = {}

    for g in range(geracoes + 1):
        apts = [aptidao(c) for c in pop]
        i_melhor = max(range(len(pop)), key=lambda i: apts[i])
        historico_melhor.append(apts[i_melhor])
        historico_media.append(sum(apts) / len(apts))
        if g in (0, geracoes // 4, geracoes):
            instantaneos[g] = [decodificar(c) for c in pop]

        # melhor individuo ja visto e criterio de convergencia
        if melhor_global is None or apts[i_melhor] > melhor_global[0]:
            melhor_global = (apts[i_melhor], pop[i_melhor][:])
        if referencia is None or apts[i_melhor] > referencia + 1e-6:
            referencia, sem_melhora = apts[i_melhor], 0
        else:
            sem_melhora += 1
        na_meta = na_meta + 1 if meta is not None and apts[i_melhor] >= meta else 0
        if (g == geracoes or (paciencia is not None and sem_melhora >= paciencia)
                or (meta is not None and na_meta >= geracoes_meta)):
            geracoes_executadas = g
            instantaneos.setdefault(g, [decodificar(c) for c in pop])
            break

        # nova geracao: selecao -> cruzamento -> mutacao
        filhos = []
        while len(filhos) < tamanho:
            p1 = selecao_roleta(pop, apts, rng)
            p2 = selecao_roleta(pop, apts, rng)
            c1, c2 = cruzamento(p1, p2, taxa_cruz, rng)
            filhos.append(mutacao(c1, taxa_mut, rng))
            filhos.append(mutacao(c2, taxa_mut, rng))
        filhos = filhos[:tamanho]

        # elitismo: o melhor pai substitui um filho escolhido ao acaso
        filhos[rng.randrange(tamanho)] = pop[i_melhor][:]
        pop = filhos

    return {
        "melhor": historico_melhor,
        "media": historico_media,
        "melhor_x": decodificar(melhor_global[1]),
        "melhor_aptidao": melhor_global[0],
        "instantaneos": instantaneos,
        "geracoes_executadas": geracoes_executadas,
    }


def otimo_global(passos=3_000_000):
    """Maximo global de f por varredura fina (so para comparar resultados)."""
    return max(f(X_MIN + i * (X_MAX - X_MIN) / passos) for i in range(passos + 1))


# ------------------------------------------------------------- main
if __name__ == "__main__":
    PARAMS = dict(tamanho=50, taxa_cruz=0.8, taxa_mut=0.01, geracoes=100)
    res = executar(**PARAMS, semente=42)
    print("AG para f(x) = x*sin(10*pi*x) + 2 em [-1, 2]")
    print(f"Parametros: populacao={PARAMS['tamanho']}, cruzamento="
          f"{PARAMS['taxa_cruz']}, mutacao={PARAMS['taxa_mut']}, "
          f"geracoes={PARAMS['geracoes']}, bits={N_BITS}, semente=42\n")
    print("geracao | melhor aptidao | aptidao media")
    for g in list(range(0, 10)) + list(range(10, PARAMS["geracoes"] + 1, 10)):
        print(f"{g:7d} | {res['melhor'][g]:14.6f} | {res['media'][g]:13.6f}")
    print(f"\nMelhor individuo: x = {res['melhor_x']:.6f}, "
          f"f(x) = {res['melhor_aptidao']:.6f}")
    print(f"Maximo global (varredura fina): {otimo_global():.6f}")
    # parada por meta: aptidao >= 3,85 durante 3 geracoes seguidas
    r2 = executar(**PARAMS, meta=3.85, semente=42)
    print(f"Parada por meta (aptidao >= 3.85 por 3 geracoes seguidas): "
          f"parou na geracao {r2['geracoes_executadas']} com f = {r2['melhor_aptidao']:.6f}")
