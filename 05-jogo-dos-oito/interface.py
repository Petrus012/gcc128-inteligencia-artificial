"""
Jogo dos Oito: interface grafica (tkinter).

Execute com:  python interface.py
"""
import tkinter as tk
from tkinter import font as tkfont

from jogo_oito import (OBJETIVO, embaralhar, mover_peca, busca_amplitude,
                       busca_a_estrela, solucao_valida)

COR_FUNDO = "#F4F1EA"
COR_PECA = "#FFFFFF"
COR_PECA_MOVEL = "#F2DDA4"      # pecas adjacentes ao vazio (podem ser clicadas)
COR_VAZIO = "#B9B4A8"
COR_TEXTO = "#222222"
PASSOS_EMBARALHAR = 40


class Aplicativo(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Jogo dos Oito")
        self.configure(bg=COR_FUNDO)
        self.resizable(False, False)

        self.estado = OBJETIVO
        self.jogadas = 0
        self.resultado = None       # ultimo Resultado de busca exibido
        self.nome_busca = ""
        self.indice = 0             # posicao atual dentro da solucao

        self._criar_widgets()
        self._atualizar()

    # ------------------------------------------------------------------
    # Construcao da janela
    # ------------------------------------------------------------------
    def _criar_widgets(self):
        fonte_peca = tkfont.Font(family="Helvetica", size=30, weight="bold")
        fonte_botao = tkfont.Font(family="Helvetica", size=11)
        fonte_info = tkfont.Font(family="Helvetica", size=11)

        # Grade 3x3
        tabuleiro = tk.Frame(self, bg=COR_FUNDO)
        tabuleiro.grid(row=0, column=0, padx=(20, 10), pady=20)
        self.casas = []
        for i in range(9):
            quadro = tk.Frame(tabuleiro, width=96, height=96, bg=COR_FUNDO)
            quadro.grid(row=i // 3, column=i % 3, padx=3, pady=3)
            quadro.pack_propagate(False)
            botao = tk.Button(quadro, font=fonte_peca, fg=COR_TEXTO, relief="raised",
                              bd=2, command=lambda k=i: self._clicou_peca(k))
            botao.pack(fill="both", expand=True)
            self.casas.append(botao)

        # Controles
        painel = tk.Frame(self, bg=COR_FUNDO)
        painel.grid(row=0, column=1, padx=(10, 20), pady=20, sticky="n")
        opcoes = {"font": fonte_botao, "width": 18, "pady": 4}
        self.btn_novo = tk.Button(painel, text="Novo Jogo", command=self.novo_jogo, **opcoes)
        self.btn_embaralhar = tk.Button(painel, text="Embaralhar Estado",
                                        command=self.embaralhar_estado, **opcoes)
        self.btn_bfs = tk.Button(painel, text="Resolver com BFS",
                                 command=lambda: self.resolver("BFS"), **opcoes)
        self.btn_astar = tk.Button(painel, text="Resolver com A*",
                                   command=lambda: self.resolver("A*"), **opcoes)
        for botao in (self.btn_novo, self.btn_embaralhar, self.btn_bfs, self.btn_astar):
            botao.pack(pady=4)

        tk.Label(painel, text="Solução", font=fonte_botao, bg=COR_FUNDO,
                 fg=COR_TEXTO).pack(pady=(18, 2))
        navegacao = tk.Frame(painel, bg=COR_FUNDO)
        navegacao.pack()
        self.btn_anterior = tk.Button(navegacao, text="Anterior", font=fonte_botao,
                                      width=9, command=self.anterior)
        self.btn_proximo = tk.Button(navegacao, text="Próximo", font=fonte_botao,
                                     width=9, command=self.proximo)
        self.btn_anterior.grid(row=0, column=0, padx=2)
        self.btn_proximo.grid(row=0, column=1, padx=2)
        self.lbl_passo = tk.Label(painel, text="", font=fonte_info, bg=COR_FUNDO,
                                  fg=COR_TEXTO)
        self.lbl_passo.pack(pady=(6, 0))

        # Informacoes
        rodape = tk.Frame(self, bg=COR_FUNDO)
        rodape.grid(row=1, column=0, columnspan=2, sticky="we", padx=20, pady=(0, 16))
        self.lbl_jogadas = tk.Label(rodape, text="", font=fonte_info, bg=COR_FUNDO,
                                    fg=COR_TEXTO, anchor="w")
        self.lbl_jogadas.pack(fill="x")
        self.lbl_estatisticas = tk.Label(rodape, text="", font=fonte_info, bg=COR_FUNDO,
                                         fg=COR_TEXTO, anchor="w", justify="left")
        self.lbl_estatisticas.pack(fill="x")
        self.lbl_status = tk.Label(rodape, text="", font=fonte_info, bg=COR_FUNDO,
                                   fg="#5B3E8E", anchor="w", wraplength=420,
                                   justify="left")
        self.lbl_status.pack(fill="x", pady=(4, 0))

    # ------------------------------------------------------------------
    # Atualizacao da tela
    # ------------------------------------------------------------------
    def _atualizar(self):
        for i, botao in enumerate(self.casas):
            peca = self.estado[i]
            if peca == 0:
                botao.config(text="", bg=COR_VAZIO, activebackground=COR_VAZIO,
                             state="disabled", relief="sunken")
                continue
            adjacente = mover_peca(self.estado, i) is not None
            cor = COR_PECA_MOVEL if adjacente else COR_PECA
            botao.config(text=str(peca), bg=cor, activebackground=cor,
                         state="normal", relief="raised")

        self.lbl_jogadas.config(text=f"Jogadas manuais: {self.jogadas}")

        tem_solucao = self.resultado is not None and self.resultado.caminho is not None
        if tem_solucao:
            total = self.resultado.passos
            self.lbl_passo.config(text=f"Passo {self.indice} de {total}")
            self.btn_anterior.config(state="normal" if self.indice > 0 else "disabled")
            self.btn_proximo.config(state="normal" if self.indice < total else "disabled")
            r = self.resultado
            self.lbl_estatisticas.config(
                text=f"{self.nome_busca}: {r.passos} movimentos | "
                     f"{r.expandidos} nós expandidos | {r.tempo:.4f} s")
        else:
            self.lbl_passo.config(text="")
            self.btn_anterior.config(state="disabled")
            self.btn_proximo.config(state="disabled")
            self.lbl_estatisticas.config(text="")

    def _status(self, texto):
        self.lbl_status.config(text=texto)

    def _descartar_solucao(self):
        self.resultado = None
        self.indice = 0

    # ------------------------------------------------------------------
    # Acoes
    # ------------------------------------------------------------------
    def _clicou_peca(self, indice):
        novo = mover_peca(self.estado, indice)
        if novo is None:
            return
        if self.resultado is not None:
            self._descartar_solucao()
            self._status("Solução descartada. Você voltou a jogar manualmente.")
        else:
            self._status("")
        self.estado = novo
        self.jogadas += 1
        if self.estado == OBJETIVO:
            self._status(f"Resolvido em {self.jogadas} jogadas. Parabéns!")
        self._atualizar()

    def novo_jogo(self):
        """Volta ao estado objetivo e zera o contador de jogadas."""
        self.estado = OBJETIVO
        self.jogadas = 0
        self._descartar_solucao()
        self._status("Novo jogo: tabuleiro no estado objetivo. "
                     "Use Embaralhar Estado para começar.")
        self._atualizar()

    def embaralhar_estado(self):
        """Embaralha o tabuleiro atual com movimentos validos (sempre soluvel)."""
        novo = embaralhar(self.estado, PASSOS_EMBARALHAR)
        while novo == OBJETIVO:
            novo = embaralhar(self.estado, PASSOS_EMBARALHAR)
        self.estado = novo
        self.jogadas = 0
        self._descartar_solucao()
        self._status("Estado embaralhado. Jogue clicando nas peças destacadas "
                     "ou peça uma solução.")
        self._atualizar()

    def resolver(self, metodo):
        if self.estado == OBJETIVO:
            self._status("O tabuleiro já está no estado objetivo.")
            return
        self._status(f"Calculando com {metodo}...")
        for botao in (self.btn_bfs, self.btn_astar, self.btn_novo, self.btn_embaralhar):
            botao.config(state="disabled")
        self.update_idletasks()

        inicial = self.estado
        busca = busca_amplitude if metodo == "BFS" else busca_a_estrela
        resultado = busca(inicial)

        for botao in (self.btn_bfs, self.btn_astar, self.btn_novo, self.btn_embaralhar):
            botao.config(state="normal")

        if not solucao_valida(resultado, inicial):
            self._status("Não foi possível encontrar uma solução para este estado.")
            return
        self.resultado = resultado
        self.nome_busca = metodo
        self.indice = 0
        self._status(f"Solução encontrada. Use Anterior e Próximo para percorrer "
                     f"os {resultado.passos} movimentos.")
        self._atualizar()

    def proximo(self):
        if self.resultado is None or self.indice >= self.resultado.passos:
            return
        self.indice += 1
        self.estado = self.resultado.caminho[self.indice]
        self._atualizar()

    def anterior(self):
        if self.resultado is None or self.indice <= 0:
            return
        self.indice -= 1
        self.estado = self.resultado.caminho[self.indice]
        self._atualizar()


if __name__ == "__main__":
    Aplicativo().mainloop()
