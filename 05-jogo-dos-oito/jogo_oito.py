"""
Jogo dos Oito (8-Puzzle): logica do jogo e algoritmos de busca.

Estado: tupla de 9 inteiros (0 a 8) lida linha por linha; 0 e o espaco vazio.
Indices do tabuleiro:   0 1 2
                        3 4 5
                        6 7 8
"""
import heapq
import random
from collections import deque

OBJETIVO = (1, 2, 3, 8, 0, 4, 7, 6, 5)

# Deslocamento do indice do espaco vazio para cada movimento do ESPACO.
MOVIMENTOS = {"Cima": -3, "Baixo": 3, "Esquerda": -1, "Direita": 1}

# Posicao (linha, coluna) de cada peca no estado objetivo, usada pela heuristica.
POSICAO_OBJETIVO = {peca: divmod(i, 3) for i, peca in enumerate(OBJETIVO)}


# ----------------------------------------------------------------------
# Logica do jogo
# ----------------------------------------------------------------------
def movimento_valido(estado, movimento):
    """Diz se o espaco vazio pode andar na direcao indicada."""
    i = estado.index(0)
    linha, coluna = divmod(i, 3)
    if movimento == "Cima":
        return linha > 0
    if movimento == "Baixo":
        return linha < 2
    if movimento == "Esquerda":
        return coluna > 0
    if movimento == "Direita":
        return coluna < 2
    return False


def mover(estado, movimento):
    """Devolve o novo estado apos mover o espaco vazio, ou None se invalido."""
    if not movimento_valido(estado, movimento):
        return None
    i = estado.index(0)
    j = i + MOVIMENTOS[movimento]
    novo = list(estado)
    novo[i], novo[j] = novo[j], novo[i]
    return tuple(novo)


def sucessores(estado):
    """Lista de (movimento, novo_estado) para todos os movimentos validos."""
    resultado = []
    for movimento in MOVIMENTOS:
        novo = mover(estado, movimento)
        if novo is not None:
            resultado.append((movimento, novo))
    return resultado


def mover_peca(estado, indice_peca):
    """Move a peca na posicao `indice_peca` para o espaco vazio, se ela for
    adjacente a ele (jogada manual). Devolve o novo estado ou None."""
    i = estado.index(0)
    for movimento, deslocamento in MOVIMENTOS.items():
        if movimento_valido(estado, movimento) and i + deslocamento == indice_peca:
            return mover(estado, movimento)
    return None


def inversoes(estado):
    """Numero de pares de pecas (sem contar o 0) fora de ordem."""
    pecas = [p for p in estado if p != 0]
    return sum(1 for a in range(len(pecas)) for b in range(a + 1, len(pecas))
               if pecas[a] > pecas[b])


def eh_soluvel(estado, objetivo=OBJETIVO):
    """Em tabuleiro 3x3, um estado chega ao objetivo se, e somente se, tem a
    mesma paridade de inversoes que o objetivo."""
    return inversoes(estado) % 2 == inversoes(objetivo) % 2


def embaralhar(estado, passos=40, rng=random):
    """Aplica `passos` movimentos validos aleatorios (sem desfazer o anterior).
    O resultado e sempre soluvel, pois so usa movimentos legais."""
    anterior = None
    contrario = {"Cima": "Baixo", "Baixo": "Cima",
                 "Esquerda": "Direita", "Direita": "Esquerda"}
    for _ in range(passos):
        opcoes = [(m, e) for m, e in sucessores(estado)
                  if m != contrario.get(anterior)]
        anterior, estado = rng.choice(opcoes)
    return estado


# ----------------------------------------------------------------------
# Heuristica
# ----------------------------------------------------------------------
def manhattan(estado):
    """Soma das distancias de Manhattan de cada peca (exceto o 0) ate sua
    posicao no estado objetivo."""
    total = 0
    for i, peca in enumerate(estado):
        if peca == 0:
            continue
        linha, coluna = divmod(i, 3)
        linha_obj, coluna_obj = POSICAO_OBJETIVO[peca]
        total += abs(linha - linha_obj) + abs(coluna - coluna_obj)
    return total


# ----------------------------------------------------------------------
# Resultado das buscas
# ----------------------------------------------------------------------
class Resultado:
    """Guarda o que uma busca devolveu.

    caminho:    lista de estados do inicial ao objetivo (None se nao achou)
    movimentos: lista de movimentos do espaco vazio entre os estados
    expandidos: quantos nos tiveram os sucessores gerados
    tempo:      segundos gastos na busca
    """

    def __init__(self, caminho, movimentos, expandidos, tempo):
        self.caminho = caminho
        self.movimentos = movimentos
        self.expandidos = expandidos
        self.tempo = tempo

    @property
    def passos(self):
        return None if self.caminho is None else len(self.caminho) - 1


def _reconstruir(pais, estado):
    """Sobe pelos pais ate o estado inicial e devolve (caminho, movimentos)."""
    caminho, movimentos = [estado], []
    while pais[estado] is not None:
        estado, movimento = pais[estado]
        caminho.append(estado)
        movimentos.append(movimento)
    caminho.reverse()
    movimentos.reverse()
    return caminho, movimentos


# ----------------------------------------------------------------------
# Busca em Amplitude (BFS)
# ----------------------------------------------------------------------
def busca_amplitude(inicial, objetivo=OBJETIVO):
    """Busca cega em largura. Os nos sao expandidos nivel por nivel, usando
    uma fila FIFO, e o conjunto `visitados` evita repetir estados (loops)."""
    from time import perf_counter
    t0 = perf_counter()
    fila = deque([inicial])
    pais = {inicial: None}          # tambem funciona como conjunto de visitados
    expandidos = 0

    while fila:
        atual = fila.popleft()
        if atual == objetivo:
            caminho, movimentos = _reconstruir(pais, atual)
            return Resultado(caminho, movimentos, expandidos, perf_counter() - t0)
        expandidos += 1
        for movimento, vizinho in sucessores(atual):
            if vizinho not in pais:
                pais[vizinho] = (atual, movimento)
                fila.append(vizinho)

    return Resultado(None, None, expandidos, perf_counter() - t0)


# ----------------------------------------------------------------------
# Busca A* (A-Star)
# ----------------------------------------------------------------------
def busca_a_estrela(inicial, objetivo=OBJETIVO):
    """Busca informada. A fila de prioridade (heapq) ordena os nos por
    f(n) = g(n) + h(n), com g = profundidade do no e h = soma das distancias
    de Manhattan. O contador desempata nos de mesmo f em ordem de insercao."""
    from time import perf_counter
    t0 = perf_counter()
    contador = 0
    fila = [(manhattan(inicial), contador, 0, inicial)]   # (f, desempate, g, estado)
    pais = {inicial: None}
    melhor_g = {inicial: 0}
    fechados = set()
    expandidos = 0

    while fila:
        _, _, g, atual = heapq.heappop(fila)
        if atual in fechados:
            continue                    # entrada antiga, ja havia um caminho melhor
        if atual == objetivo:
            caminho, movimentos = _reconstruir(pais, atual)
            return Resultado(caminho, movimentos, expandidos, perf_counter() - t0)
        fechados.add(atual)
        expandidos += 1
        for movimento, vizinho in sucessores(atual):
            novo_g = g + 1
            if vizinho in fechados or novo_g >= melhor_g.get(vizinho, float("inf")):
                continue
            melhor_g[vizinho] = novo_g
            pais[vizinho] = (atual, movimento)
            contador += 1
            heapq.heappush(fila, (novo_g + manhattan(vizinho), contador, novo_g, vizinho))

    return Resultado(None, None, expandidos, perf_counter() - t0)


def solucao_valida(resultado, inicial, objetivo=OBJETIVO):
    """Confere passo a passo se o caminho devolvido usa so movimentos legais,
    comeca no estado inicial e termina no objetivo."""
    if resultado.caminho is None:
        return False
    if resultado.caminho[0] != inicial or resultado.caminho[-1] != objetivo:
        return False
    for estado, movimento, proximo in zip(resultado.caminho,
                                          resultado.movimentos,
                                          resultado.caminho[1:]):
        if mover(estado, movimento) != proximo:
            return False
    return True
