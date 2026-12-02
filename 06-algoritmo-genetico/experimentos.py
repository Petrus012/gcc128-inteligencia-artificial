"""TP06 - Experimentos: evolucao da aptidao e influencia dos parametros.

Gera as tabelas (terminal), os graficos PNG e o arquivo resultados.json.
Uso:  python experimentos.py
"""
import json
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import algoritmo_genetico as ag

BASE = dict(tamanho=50, taxa_cruz=0.8, taxa_mut=0.01, geracoes=100)
EXECUCOES = 50                       # repeticoes por configuracao (sementes 0..49)
TOLERANCIA = 0.01                    # "acertou" = ficou a menos de 0,01 do otimo
G_MAX = 200
OTIMO = ag.otimo_global()

VARIACOES = {
    "tamanho":  [10, 20, 50, 100, 200],
    "taxa_cruz": [0.0, 0.3, 0.6, 0.8, 1.0],
    "taxa_mut": [0.0, 0.001, 0.01, 0.05, 0.2],
}
ROTULOS = {"tamanho": "tamanho da população", "taxa_cruz": "taxa de cruzamento",
           "taxa_mut": "taxa de mutação"}
GERACOES = [10, 25, 50, 100, 200]


def primeira_geracao_ok(melhor):
    for g, v in enumerate(melhor):
        if v >= OTIMO - TOLERANCIA:
            return g
    return None


def repetir(**params):
    """Roda EXECUCOES vezes (G_MAX geracoes) e devolve as curvas de melhor aptidao."""
    p = dict(BASE)
    p.update(params)
    p["geracoes"] = G_MAX
    return [ag.executar(**p, semente=s)["melhor"] for s in range(EXECUCOES)]


def resumo(curvas, g):
    """Estatisticas na geracao g (o elitismo torna a curva nao decrescente,
    entao a execucao com G geracoes e o prefixo da execucao com G_MAX)."""
    finais = [c[g] for c in curvas]
    acertos = [primeira_geracao_ok(c[:g + 1]) for c in curvas]
    ok = [a for a in acertos if a is not None]
    return {
        "media": st.mean(finais), "desvio": st.pstdev(finais),
        "taxa_acerto": 100 * len(ok) / len(curvas),
        "gen_media": st.mean(ok) if ok else None,
    }


def formatar(r):
    gm = "-" if r["gen_media"] is None else f"{r['gen_media']:.1f}"
    return (f"{r['media']:.4f} | {r['desvio']:.4f} | "
            f"{r['taxa_acerto']:5.1f}% | {gm:>5}")


if __name__ == "__main__":
    print(f"Maximo global de f: {OTIMO:.6f}  |  {EXECUCOES} execucoes por "
          f"configuracao  |  acerto = erro < {TOLERANCIA}")
    print(f"Base: populacao={BASE['tamanho']}, cruzamento={BASE['taxa_cruz']}, "
          f"mutacao={BASE['taxa_mut']}, geracoes={BASE['geracoes']}\n")

    dados = {"otimo": OTIMO, "execucoes": EXECUCOES, "tolerancia": TOLERANCIA,
             "base": BASE, "variacoes": {}, "geracoes": {}, "curvas_medias": {}}
    cabecalho = "valor | melhor aptidao media | desvio | acerto | gen. media"

    # --- influencia de cada parametro (variando um por vez, na geracao base)
    for nome, valores in VARIACOES.items():
        print(f"== {ROTULOS[nome]} ==\n{cabecalho}")
        dados["variacoes"][nome], dados["curvas_medias"][nome] = {}, {}
        for v in valores:
            curvas = repetir(**{nome: v})
            r = resumo(curvas, BASE["geracoes"])
            dados["variacoes"][nome][str(v)] = r
            dados["curvas_medias"][nome][str(v)] = list(
                np.mean(curvas, axis=0)[:BASE["geracoes"] + 1])
            print(f"{v} | {formatar(r)}")
        print()

    # --- influencia do numero de geracoes (parametros base)
    curvas_base = repetir()
    print(f"== numero de geracoes ==\n{cabecalho}")
    for g in GERACOES:
        r = resumo(curvas_base, g)
        dados["geracoes"][str(g)] = r
        print(f"{g} | {formatar(r)}")
    dados["curva_media_base"] = list(np.mean(curvas_base, axis=0))

    # --- criterio de convergencia (paciencia = 30 geracoes sem melhora)
    paradas = [ag.executar(**{**BASE, "geracoes": G_MAX}, paciencia=30,
                           semente=s)["geracoes_executadas"]
               for s in range(EXECUCOES)]
    dados["parada_convergencia"] = {"media": st.mean(paradas), "min": min(paradas),
                                    "max": max(paradas)}
    print(f"\nParada por convergencia (paciencia 30, ate {G_MAX} geracoes): "
          f"media {st.mean(paradas):.1f}, min {min(paradas)}, max {max(paradas)}")

    # --- execucao de referencia (semente 42) para os graficos
    ref = ag.executar(**BASE, semente=42)
    dados["referencia"] = {"melhor": ref["melhor"], "media": ref["media"],
                           "melhor_x": ref["melhor_x"],
                           "melhor_aptidao": ref["melhor_aptidao"]}
    json.dump(dados, open("resultados.json", "w"), indent=1)

    # ------------------------------------------------------- graficos
    xs = np.linspace(ag.X_MIN, ag.X_MAX, 2000)
    fx = np.array([ag.f(x) for x in xs])
    for estilo in ("cor", "pb"):
        if estilo == "cor":
            c = dict(a="#2B1B47", b="#7FA88C", c="#D99A3E", cinza="#8E7DB0")
            ls = ["-", "-", "-", "-", "-"]
            fundo = "#FFFFFF"
        else:
            c = dict(a="black", b="#555555", c="#999999", cinza="#777777")
            ls = ["-", "--", ":", "-.", (0, (5, 1))]
            fundo = "white"
        plt.rcParams.update({"font.family": "serif", "font.size": 10,
                             "axes.facecolor": fundo, "figure.facecolor": fundo})

        # 1) evolucao da melhor aptidao (execucao de referencia)
        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        ax.plot(ref["melhor"], color=c["a"], lw=2, label="melhor aptidão")
        ax.plot(ref["media"], color=c["c"], lw=1.6, ls="--", label="aptidão média")
        ax.axhline(OTIMO, color=c["cinza"], lw=1, ls=":", label="máximo global")
        ax.set_xlabel("geração"); ax.set_ylabel("aptidão")
        ax.legend(frameon=False, loc="lower right"); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(f"grafico_evolucao_{estilo}.png", dpi=200)
        plt.close(fig)

        # 2) funcao com a populacao em tres momentos
        fig, axs = plt.subplots(1, 3, figsize=(9, 2.6), sharey=True)
        for ax, g in zip(axs, sorted(ref["instantaneos"])):
            pts = ref["instantaneos"][g]
            ax.plot(xs, fx, color=c["cinza"], lw=1)
            ax.scatter(pts, [ag.f(x) for x in pts], s=16, color=c["a"], zorder=3)
            ax.set_title(f"geração {g}", fontsize=10); ax.set_xlabel("x")
        axs[0].set_ylabel("f(x)")
        fig.tight_layout(); fig.savefig(f"grafico_populacao_{estilo}.png", dpi=200)
        plt.close(fig)

        # 3) influencia dos parametros (curva media de 50 execucoes)
        fig, axs = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=True)
        cores = [c["a"], c["b"], c["c"], c["cinza"], "#B5483F" if estilo == "cor" else "black"]
        for ax, (nome, valores) in zip(axs, VARIACOES.items()):
            for i, v in enumerate(valores):
                ax.plot(dados["curvas_medias"][nome][str(v)], color=cores[i],
                        ls=ls[i], lw=1.6, label=str(v))
            ax.set_title(ROTULOS[nome], fontsize=10); ax.set_xlabel("geração")
            ax.legend(frameon=False, fontsize=8, loc="lower right"); ax.grid(alpha=.25)
        axs[0].set_ylabel("melhor aptidão (média)")
        fig.tight_layout(); fig.savefig(f"grafico_parametros_{estilo}.png", dpi=200)
        plt.close(fig)
    print("\nGraficos e resultados.json gerados.")
