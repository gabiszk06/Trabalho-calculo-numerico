import tkinter as tk
from tkinter import messagebox
import math
import re
from math import fabs
from metodos import (
    gauss_sem_pivoteamento,
    fatoracao_LU,
    gauss_pivoteamento_parcial,
    gauss_pivoteamento_completo,
    fatoracao_cholesky,
    gauss_seidel,
    gauss_jacobi,
    eh_diagonalmente_dominante,
    criterio_sassenfeld,
    tornar_diagonalmente_dominante,
)

def converter(expr, x):
    expr = expr.replace('^', '**')
    expr = expr.replace('e', 'math.e')
    expr = expr.replace('cos', 'math.cos')
    expr = expr.replace('sin', 'math.sin')
    expr = expr.replace('tan', 'math.tan')
    expr = re.sub(r'\blog10\b', 'math.log10', expr)
    expr = re.sub(r'\blog\b', 'math.log10', expr)
    expr = re.sub(r'\bln\b', 'math.log', expr)
    expr = expr.replace('exp', 'math.exp')
    expr = expr.replace('sqrt', 'math.sqrt')
    return eval(expr)

def Bisseccao(f, a, b, delta, n):
    resultados = ["--- BISSECÇÃO ---", "Iteração\tAprox.\t\tf(x)"]
    try:
        if a is None or b is None:
            return ["Erro: informe a e b."]
        if f(a) * f(b) > 0:
            return ["Erro: O intervalo não possui mudança de sinal."]
    except Exception as e:
        return [f"Erro avaliando f(a) ou f(b): {e}"]

    k = 0
    meio = None
    while k < n:
        k += 1
        meio = (a + b) / 2.0
        try:
            fmeio = f(meio)
        except Exception as e:
            return [f"Erro avaliando f(meio): {e}"]
        resultados.append(f"{k}\t{meio:.6f}\t{fmeio:.6f}")
        if fabs(b - a) < delta:
            break
        if f(a) * fmeio < 0:
            b = meio
        else:
            a = meio
    if meio is None:
        return ["Sem iterações"]
    resultados.append(f"\nRaiz aproximada: {meio:.6f}")
    return resultados

def Newton(f, df, a, b, delta, n):
    resultados = ["--- NEWTON ---", "Iteração\tAprox.\t\tf(x)"]
    if df is None:
        return ["Newton precisa da derivada!"]
    # chute inicial
    x0 = (a + b) / 2.0 if (a is not None and b is not None) else 0.0
    try:
        fx = f(x0)
        dfx = df(x0)
    except Exception as e:
        return [f"Erro avaliando f ou f' no chute inicial: {e}"]
    if abs(dfx) < 1e-12:
        return ["Derivada muito pequena."]
    k = 0
    x1 = x0
    while abs(fx) > delta and k < n:
        k += 1
        try:
            x1 = x0 - fx / dfx
        except Exception as e:
            resultados.append(f"Erro na iteração {k}: {e}")
            break
        try:
            fx = f(x1)
            dfx = df(x1)
        except Exception as e:
            resultados.append(f"Erro avaliando f ou f' em iteração {k}: {e}")
            break
        resultados.append(f"{k}\t{x1:.6f}\t{fx:.6f}")
        if abs(fx) < delta:
            break
        x0 = x1
    resultados.append(f"\nRaiz aproximada: {x1:.6f}")
    return resultados

def MIL(f, phi, x0, delta, n):
    resultados = ["--- PONTO FIXO ---", "Iteração\tAprox.\t\tf(x)"]
    if phi is None:
        return ["Ponto Fixo precisa de φ(x)!"]
    if x0 is None:
        return ["Ponto Fixo precisa de x0!"]
    k = 0
    x1 = x0
    while k < n:
        k += 1
        try:
            x1 = phi(x0)
            fx = f(x1)
        except Exception as e:
            return [f"Erro no ponto fixo iteração {k}: {e}"]
        resultados.append(f"{k}\t{x1:.6f}\t{fx:.6f}")
        if abs(fx) < delta or abs(x1 - x0) < delta:
            break
        x0 = x1
    resultados.append(f"\nRaiz aproximada: {x1:.6f}")
    return resultados

def Secante(f, x0, x1, delta, n):
    resultados = ["--- SECANTE ---", "Iteração\tAprox.\t\tf(x)"]
    if x0 is None or x1 is None:
        return ["Secante precisa de x0 e x1!"]
    try:
        f0 = f(x0)
        f1 = f(x1)
    except Exception as e:
        return [f"Erro avaliando f nos chutes iniciais: {e}"]
    k = 0
    while abs(f1) > delta and abs(x1 - x0) > delta and k < n:
        if abs(f1 - f0) < 1e-15:
            resultados.append("Parada: denominador muito pequeno na fórmula da secante.")
            break
        k += 1
        try:
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            f2 = f(x2)
        except Exception as e:
            resultados.append(f"Erro na iteração {k} da secante: {e}")
            break
        resultados.append(f"{k}\t{x2:.6f}\t{f2:.6f}")
        x0, x1 = x1, x2
        f0, f1 = f1, f2
    resultados.append(f"\nRaiz aproximada (último): {x1:.6f}")
    return resultados

def RegulaFalsi(f, a, b, delta, n):
    resultados = ["--- REGULA FALSI ---", "Iteração\tAprox.\t\tf(x)"]
    if a is None or b is None:
        return ["Erro: informe a e b."]
    try:
        fa = f(a); fb = f(b)
    except Exception as e:
        return [f"Erro avaliando f(a) ou f(b): {e}"]
    if fa * fb > 0:
        return ["Erro: Não há mudança de sinal."]
    k = 0
    x = a
    while fabs(b - a) > delta and k < n:
        k += 1
        try:
            x = (a * fb - b * fa) / (fb - fa)
            fx = f(x)
        except Exception as e:
            resultados.append(f"Erro na iteração {k} da Regula Falsi: {e}")
            break
        resultados.append(f"{k}\t{x:.6f}\t{fx:.6f}")
        if fabs(fx) < delta:
            break
        if fa * fx < 0:
            b = x; fb = fx
        else:
            a = x; fa = fx
    resultados.append(f"\nRaiz aproximada: {x:.6f}")
    return resultados


root = tk.Tk()
root.title("Métodos Numéricos")
root.geometry("880x700")


menu = tk.Frame(root)
menu.pack(side="top", fill="x", padx=6, pady=6)

frame_zeros = tk.Frame(root)
frame_sistemas = tk.Frame(root)


def mostrar_zeros():
    frame_sistemas.pack_forget()
    frame_zeros.pack(fill="both", expand=True)

def mostrar_sistemas():
    frame_zeros.pack_forget()
    frame_sistemas.pack(fill="both", expand=True)


tk.Button(menu, text="Zeros de Funções", command=mostrar_zeros).pack(side="left", padx=6)
tk.Button(menu, text="Sistemas Lineares", command=mostrar_sistemas).pack(side="left", padx=6)


tk.Label(frame_zeros, text="f(x):").grid(row=0, column=0, sticky="e")
ent_f = tk.Entry(frame_zeros, width=50); ent_f.grid(row=0, column=1, padx=6, pady=2)

tk.Label(frame_zeros, text="f'(x):").grid(row=1, column=0, sticky="e")
ent_df = tk.Entry(frame_zeros, width=50); ent_df.grid(row=1, column=1, padx=6, pady=2)

tk.Label(frame_zeros, text="φ(x):").grid(row=2, column=0, sticky="e")
ent_phi = tk.Entry(frame_zeros, width=50); ent_phi.grid(row=2, column=1, padx=6, pady=2)

tk.Label(frame_zeros, text="a:").grid(row=3, column=0, sticky="e")
ent_a = tk.Entry(frame_zeros, width=15); ent_a.grid(row=3, column=1, sticky="w", padx=6)

tk.Label(frame_zeros, text="b:").grid(row=4, column=0, sticky="e")
ent_b = tk.Entry(frame_zeros, width=15); ent_b.grid(row=4, column=1, sticky="w", padx=6)

tk.Label(frame_zeros, text="x0:").grid(row=5, column=0, sticky="e")
ent_x0 = tk.Entry(frame_zeros, width=15); ent_x0.grid(row=5, column=1, sticky="w", padx=6)

tk.Label(frame_zeros, text="x1:").grid(row=6, column=0, sticky="e")
ent_x1 = tk.Entry(frame_zeros, width=15); ent_x1.grid(row=6, column=1, sticky="w", padx=6)

tk.Label(frame_zeros, text="Tolerância:").grid(row=7, column=0, sticky="e")
ent_tol = tk.Entry(frame_zeros, width=15); ent_tol.insert(0, "1e-4"); ent_tol.grid(row=7, column=1, sticky="w", padx=6)

tk.Label(frame_zeros, text="Máx Iterações:").grid(row=8, column=0, sticky="e")
ent_nmax = tk.Entry(frame_zeros, width=15); ent_nmax.insert(0, "100"); ent_nmax.grid(row=8, column=1, sticky="w", padx=6)

txt_saida = tk.Text(frame_zeros, width=100, height=24)
txt_saida.grid(row=10, column=0, columnspan=3, pady=10, padx=6)


def executar_todos():
    txt_saida.delete("1.0", tk.END)

    expr_f = ent_f.get().strip()
    expr_df = ent_df.get().strip()
    expr_phi = ent_phi.get().strip()

    if expr_f == "":
        txt_saida.insert(tk.END, "ERRO: a função f(x) deve ser informada.\n")
        return

    try:

        f = lambda x: converter(expr_f, x)
        df = (lambda x: converter(expr_df, x)) if expr_df else None
        phi = (lambda x: converter(expr_phi, x)) if expr_phi else None

        # parse dos numéricos (aceita campos vazios para a,b,x0,x1)
        a = float(ent_a.get()) if ent_a.get().strip() else None
        b = float(ent_b.get()) if ent_b.get().strip() else None
        x0 = float(ent_x0.get()) if ent_x0.get().strip() else None
        x1 = float(ent_x1.get()) if ent_x1.get().strip() else None
        tol = float(ent_tol.get())
        nmax = int(ent_nmax.get())
    except Exception as e:
        txt_saida.insert(tk.END, f"ERRO lendo entradas: {e}\n")
        return

    # executar todos os métodos e concatenar resultados
    resultados = []
    try:
        resultados += Bisseccao(f, a, b, tol, nmax) if (a is not None and b is not None) else ["--- BISSECÇÃO ---", "Parâmetros ausentes"]
        resultados += Newton(f, df, a, b, tol, nmax) if (df is not None) else ["", "--- NEWTON ---", "Derivada não informada"]
        resultados += MIL(f, phi, x0, tol, nmax) if (phi is not None and x0 is not None) else ["", "--- PONTO FIXO ---", "Parâmetros ausentes"]
        resultados += Secante(f, x0, x1, tol, nmax) if (x0 is not None and x1 is not None) else ["", "--- SECANTE ---", "Parâmetros ausentes"]
        resultados += RegulaFalsi(f, a, b, tol, nmax) if (a is not None and b is not None) else ["", "--- REGULA FALSI ---", "Parâmetros ausentes"]
    except Exception as e:
        txt_saida.insert(tk.END, f"Erro executando métodos: {e}\n")
        return

    for linha in resultados:
        txt_saida.insert(tk.END, linha + "\n")

tk.Button(frame_zeros, text="EXECUTAR TODOS", command=executar_todos, bg="#4CAF50", fg="white").grid(row=9, column=0, columnspan=2, pady=8)

# ---------- Frame Sistemas (App) ----------
class App:
    def __init__(self, master):  # master é frame_sistemas
        self.master = master

        tk.Label(self.master, text="Tamanho da matriz (n):").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.n_entry = tk.Entry(self.master, width=6); self.n_entry.grid(row=0, column=1, sticky="w")
        tk.Button(self.master, text="Gerar Matrizes", command=self.gerar_matrizes).grid(row=0, column=2, padx=6)

        tk.Label(self.master, text="Método:").grid(row=1, column=0, sticky="w", padx=4, pady=2)
        self.metodo_var = tk.StringVar(value="Gauss")
        self.metodo_menu = tk.OptionMenu(self.master, self.metodo_var, "Gauss", "LU", "Gauss Parcial", "Gauss Completo", "Cholesky", "Seidel", "Jacobi")
        self.metodo_menu.grid(row=1, column=1, sticky="w")

        tk.Label(self.master, text="Tolerância:").grid(row=1, column=2, sticky="e")
        self.tol_entry = tk.Entry(self.master, width=10); self.tol_entry.insert(0, "1e-6"); self.tol_entry.grid(row=1, column=3, sticky="w")

        tk.Label(self.master, text="Máx. Iterações:").grid(row=2, column=2, sticky="e")
        self.max_iter_entry = tk.Entry(self.master, width=10); self.max_iter_entry.insert(0, "100"); self.max_iter_entry.grid(row=2, column=3, sticky="w")

        self.frame_matriz = tk.Frame(self.master, relief="groove", bd=1)
        self.frame_matriz.grid(row=3, column=0, columnspan=4, pady=8, padx=4, sticky="w")

        tk.Button(self.master, text="Resolver", command=self.resolver).grid(row=4, column=0, columnspan=2, pady=6)
        self.resultado_text = tk.Text(self.master, height=12, width=60)
        self.resultado_text.grid(row=5, column=0, columnspan=4, padx=6, pady=6)

    def gerar_matrizes(self):
        for widget in self.frame_matriz.winfo_children():
            widget.destroy()
        try:
            self.n = int(self.n_entry.get())
            if self.n <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Erro", "Informe um número inteiro positivo para o tamanho da matriz")
            return
        tk.Label(self.frame_matriz, text="Matriz A:").grid(row=0, column=0, columnspan=self.n)
        self.entries_A = []
        for i in range(self.n):
            linha = []
            for j in range(self.n):
                e = tk.Entry(self.frame_matriz, width=6)
                e.grid(row=i+1, column=j, padx=2, pady=2)
                linha.append(e)
            self.entries_A.append(linha)
        tk.Label(self.frame_matriz, text="Vetor b:").grid(row=0, column=self.n+1)
        self.entries_b = []
        for i in range(self.n):
            e = tk.Entry(self.frame_matriz, width=6)
            e.grid(row=i+1, column=self.n+1, padx=6, pady=2)
            self.entries_b.append(e)

    def resolver(self):
        try:
            A = [[float(self.entries_A[i][j].get()) for j in range(self.n)] for i in range(self.n)]
            b = [float(self.entries_b[i].get()) for i in range(self.n)]
        except Exception:
            messagebox.showerror("Erro", "Preencha todos os campos com números válidos")
            return
        try:
            tol = float(self.tol_entry.get())
            max_iter = int(self.max_iter_entry.get())
        except Exception:
            messagebox.showerror("Erro", "Tolerância e máximo de iterações devem ser números válidos")
            return
        metodo = self.metodo_var.get()
        try:
            if metodo == "Gauss":
                x, tempo = gauss_sem_pivoteamento(A, b)
                resultado = f"Solução: {x}\nTempo de execução: {tempo:.6f} s"
            elif metodo == "LU":
                x, tempo, L, U = fatoracao_LU(A, b)
                resultado = f"Solução: {x}\nTempo de execução: {tempo:.6f} s\n\nL={L}\nU={U}"
            elif metodo == "Gauss Parcial":
                x, tempo = gauss_pivoteamento_parcial(A, b)
                resultado = f"Solução: {x}\nTempo de execução: {tempo:.6f} s"
            elif metodo == "Gauss Completo":
                x, tempo = gauss_pivoteamento_completo(A, b)
                resultado = f"Solução: {x}\nTempo de execução: {tempo:.6f} s"
            elif metodo == "Cholesky":
                x, tempo, L = fatoracao_cholesky(A, b)
                resultado = f"Solução: {x}\nTempo de execução: {tempo:.6f} s\n\nL={L}"
            elif metodo == "Jacobi":
                A2, b2, ok = tornar_diagonalmente_dominante(A, b)
                if not ok:
                    messagebox.showwarning("Aviso de Convergência", "⚠ A matriz NÃO é diagonalmente dominante, mesmo após tentar reorganizar as linhas.\nJacobi pode NÃO convergir.")
                x, it, tempo = gauss_jacobi(A2, b2, tol, max_iter)
                resultado = f"Solução: {x}\nIterações: {it}\nTempo: {tempo:.6f} s"
            elif metodo == "Seidel":
                A2, b2, ok = tornar_diagonalmente_dominante(A, b)
                if not ok:
                    messagebox.showwarning("Aviso de Convergência", "⚠ A matriz NÃO é diagonalmente dominante, mesmo após reorganizar as linhas.\nGauss-Seidel pode NÃO convergir.")
                x, it, tempo = gauss_seidel(A2, b2, tol, max_iter)
                resultado = f"Solução: {x}\nIterações: {it}\nTempo: {tempo:.6f} s"
            else:
                resultado = "Método não implementado."
            self.resultado_text.delete("1.0", tk.END)
            self.resultado_text.insert(tk.END, resultado)
        except ValueError as e:
            messagebox.showerror("Erro", str(e))

# instanciar App dentro do frame_sistemas e mostrar Zeros por padrão
app = App(frame_sistemas)
frame_zeros.pack(fill="both", expand=True)
# frame_sistemas ficará oculto até o usuário clicar em "Sistemas Lineares"

root.mainloop()
