import tkinter as tk
from tkinter import messagebox
from tkinter import ttk
import math
import re
from math import fabs
from metodos import gauss_sem_pivoteamento
from metodos import fatoracao_LU
from metodos import gauss_pivoteamento_parcial
from metodos import gauss_pivoteamento_completo
from metodos import fatoracao_cholesky
from metodos import gauss_seidel
from metodos import gauss_jacobi
from metodos import eh_diagonalmente_dominante, criterio_sassenfeld
from metodos import tornar_diagonalmente_dominante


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
    k = 0
    resultados = ["\n--- BISSECÇÃO ---\nIteração\tAprox.\t\tf(x)"]
    if f(a) * f(b) > 0:
        return ["Erro: O intervalo não possui mudança de sinal."]

    while k < n:
        k += 1
        meio = (a + b) / 2
        fmeio = f(meio)
        resultados.append(f"{k}\t{meio:.6f}\t{fmeio:.6f}")

        if fabs(b - a) < delta:
            break

        if f(a) * fmeio < 0:
            b = meio
        else:
            a = meio

    return resultados


def Newton(f, df, a, b, delta, n):
    resultados = ["\n--- NEWTON ---\nIteração\tAprox.\t\tf(x)"]

    if df is None:
        return ["Newton precisa da derivada!"]

    x0 = (a + b) / 2
    fx = f(x0)
    dfx = df(x0)
    k = 0

    if abs(dfx) < 1e-12:
        return ["Derivada muito pequena."]

    while abs(fx) > delta and k < n:
        k += 1
        x1 = x0 - fx / dfx
        fx = f(x1)
        dfx = df(x1)

        resultados.append(f"{k}\t{x1:.6f}\t{fx:.6f}")

        if abs(fx) < delta:
            break

        x0 = x1

    return resultados


def MIL(f, phi, x0, delta, n):
    resultados = ["\n--- PONTO FIXO ---\nIteração\tAprox.\t\tf(x)"]

    if phi is None:
        return ["Ponto Fixo precisa de φ(x)!"]

    fx = f(x0)
    k = 0

    while k < n:
        k += 1
        x1 = phi(x0)
        fx = f(x1)
        resultados.append(f"{k}\t{x1:.6f}\t{fx:.6f}")

        if abs(fx) < delta or abs(x1 - x0) < delta:
            break

        x0 = x1

    return resultados


def Secante(f, x0, x1, delta, n):
    resultados = ["\n--- SECANTE ---\nIteração\tAprox.\t\tf(x)"]

    f0 = f(x0)
    f1 = f(x1)
    k = 0

    while abs(f1) > delta and abs(x1 - x0) > delta and k < n:
        k += 1
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        f2 = f(x2)
        resultados.append(f"{k}\t{x2:.6f}\t{f2:.6f}")
        x0, x1 = x1, x2
        f0, f1 = f1, f2

    return resultados


def RegulaFalsi(f, a, b, delta, n):
    resultados = ["\n--- REGULA FALSI ---\nIteração\tAprox.\t\tf(x)"]

    fa = f(a)
    fb = f(b)
    k = 0

    if fa * fb > 0:
        return ["Erro: Não há mudança de sinal."]

    while fabs(b - a) > delta and k < n:
        k += 1
        x = (a * fb - b * fa) / (fb - fa)
        fx = f(x)
        resultados.append(f"{k}\t{x:.6f}\t{fx:.6f}")

        if fabs(fx) < delta:
            break

        if fa * fx < 0:
            b = x
            fb = fx
        else:
            a = x
            fa = fx

    return resultados


root = tk.Tk()
root.title("Métodos Numéricos")
root.geometry("700x550")

frame_zeros = tk.Frame(root)
frame_sistemas = tk.Frame(root)

def mostrar_zeros():
    frame_sistemas.pack_forget()
    frame_zeros.pack(fill="both", expand=True)

def mostrar_sistemas():
    frame_zeros.pack_forget()
    frame_sistemas.pack(fill="both", expand=True)

menu = tk.Frame(root)
menu.pack(side="top", fill="x")

tk.Button(menu, text="Zeros", command=mostrar_zeros).pack(side="left", padx=5, pady=5)
tk.Button(menu, text="Sistemas", command=mostrar_sistemas).pack(side="left", padx=5, pady=5)


# Campos
tk.Label(frame_zeros, text="f(x):").grid(row=0, column=0, sticky="e")
ent_f = tk.Entry(frame_zeros, width=35)
ent_f.grid(row=0, column=1)

tk.Label(frame_zeros, text="f'(x):").grid(row=1, column=0, sticky="e")
ent_df = tk.Entry(frame_zeros, width=35)
ent_df.grid(row=1, column=1)

tk.Label(frame_zeros, text="φ(x):").grid(row=2, column=0, sticky="e")
ent_phi = tk.Entry(frame_zeros, width=35)
ent_phi.grid(row=2, column=1)

tk.Label(frame_zeros, text="a:").grid(row=3, column=0, sticky="e")
ent_a = tk.Entry(frame_zeros, width=10)
ent_a.grid(row=3, column=1)

tk.Label(frame_zeros, text="b:").grid(row=4, column=0, sticky="e")
ent_b = tk.Entry(frame_zeros, width=10)
ent_b.grid(row=4, column=1)

tk.Label(frame_zeros, text="x0:").grid(row=5, column=0, sticky="e")
ent_x0 = tk.Entry(frame_zeros, width=10)
ent_x0.grid(row=5, column=1)

tk.Label(frame_zeros, text="x1:").grid(row=6, column=0, sticky="e")
ent_x1 = tk.Entry(frame_zeros, width=10)
ent_x1.grid(row=6, column=1)

tk.Label(frame_zeros, text="Tolerância:").grid(row=7, column=0, sticky="e")
ent_tol = tk.Entry(frame_zeros, width=10)
ent_tol.insert(0, "0.0001")
ent_tol.grid(row=7, column=1)

tk.Label(frame_zeros, text="Máx Iterações:").grid(row=8, column=0, sticky="e")
ent_nmax = tk.Entry(frame_zeros, width=10)
ent_nmax.insert(0, "100")
ent_nmax.grid(row=8, column=1)

# Área de saída
txt_saida = tk.Text(frame_zeros, width=80, height=18)
txt_saida.grid(row=10, column=0, columnspan=3, pady=10)

# Botão
def executar_todos():
    txt_saida.delete("1.0", tk.END)

    f = lambda x: converter(ent_f.get(), x)
    df = (lambda x: converter(ent_df.get(), x)) if ent_df.get() else None
    phi = (lambda x: converter(ent_phi.get(), x)) if ent_phi.get() else None

    a = float(ent_a.get())
    b = float(ent_b.get())
    x0 = float(ent_x0.get())
    x1 = float(ent_x1.get())
    tol = float(ent_tol.get())
    nmax = int(ent_nmax.get())

    metodos = [
        Bisseccao(f, a, b, tol, nmax),
        Newton(f, df, a, b, tol, nmax),
        MIL(f, phi, x0, tol, nmax),
        Secante(f, x0, x1, tol, nmax),
        RegulaFalsi(f, a, b, tol, nmax)
    ]

    for r in metodos:
        for linha in r:
            txt_saida.insert(tk.END, linha + "\n")

tk.Button(frame_zeros, text="EXECUTAR TODOS", command=executar_todos,
          bg="#4CAF50", fg="white").grid(row=9, column=0, columnspan=2, pady=10)


















class App:
    def __init__(self, master):
        self.master = master
        master.title("Sistemas Lineares - Cálculo Numérico")

        tk.Label(self.master, text="Tolerância:").grid(row=1, column=2)
        self.tol_entry = tk.Entry(self.master, width=10)
        self.tol_entry.insert(0, "1e-6")
        self.tol_entry.grid(row=1, column=3)

        tk.Label(self.master, text="Máx. Iterações:").grid(row=2, column=2)
        self.max_iter_entry = tk.Entry(self.master, width=10)
        self.max_iter_entry.insert(0, "100")
        self.max_iter_entry.grid(row=2, column=3)

        tk.Label(master, text="Método:").grid(row=1, column=0)
        self.metodo_var = tk.StringVar(value="Metodos")  # valor padrão
        self.metodo_menu = tk.OptionMenu(self.master, self.metodo_var, "Gauss", "LU", "Gauss Parcial", "Gauss Completo", "Cholesky", "Seidel", "Jacobi")
        self.metodo_menu.grid(row=1, column=1)

        # Entrada do tamanho da matriz
        tk.Label(master, text="Tamanho da matriz (n):").grid(row=0, column=0)
        self.n_entry = tk.Entry(master)
        self.n_entry.grid(row=0, column=1)

        tk.Button(master, text="Gerar Matrizes", command=self.gerar_matrizes).grid(row=0, column=2)

        # Frame para matriz e vetor b
        self.frame_matriz = tk.Frame(master)
        self.frame_matriz.grid(row=1, column=0, columnspan=3)

        # Botão para resolver
        tk.Button(master, text="Resolver", command=self.resolver).grid(row=2, column=0, columnspan=3)

        # Saída
        self.resultado_text = tk.Text(master, height=10, width=50)
        self.resultado_text.grid(row=3, column=0, columnspan=3)

    def gerar_matrizes(self):
        try:
            self.n = int(self.n_entry.get())
            if self.n <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Erro", "Informe um número inteiro positivo para o tamanho da matriz")
            return

        # Limpa frame anterior
        for widget in self.frame_matriz.winfo_children():
            widget.destroy()

        # Entradas da matriz A
        self.entries_A = []
        tk.Label(self.frame_matriz, text="Matriz A:").grid(row=0, column=0, columnspan=self.n)
        for i in range(self.n):
            linha = []
            for j in range(self.n):
                e = tk.Entry(self.frame_matriz, width=5)
                e.grid(row=i+1, column=j)
                linha.append(e)
            self.entries_A.append(linha)

        # Entradas do vetor b
        self.entries_b = []
        tk.Label(self.frame_matriz, text="Vetor b:").grid(row=0, column=self.n+1)
        for i in range(self.n):
            e = tk.Entry(self.frame_matriz, width=5)
            e.grid(row=i+1, column=self.n+1)
            self.entries_b.append(e)

    def resolver(self):
    # Ler os valores da matriz e do vetor b
        try:
            A = [[float(self.entries_A[i][j].get()) for j in range(self.n)] for i in range(self.n)]
            b = [float(self.entries_b[i].get()) for i in range(self.n)]
        except ValueError:
            messagebox.showerror("Erro", "Preencha todos os campos com números válidos")
            return

        try:
            tol = float(self.tol_entry.get())
            max_iter = int(self.max_iter_entry.get())
        except ValueError:
            messagebox.showerror("Erro", "Tolerância e máximo de iterações devem ser números válidos")
            return

    # Verificar qual método foi selecionado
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
                    messagebox.showwarning(
                        "Aviso de Convergência",
                        "⚠ A matriz NÃO é diagonalmente dominante, mesmo após tentar reorganizar as linhas.\n"
                        "Jacobi pode NÃO convergir."
                    )

                x, it, tempo = gauss_jacobi(A2, b2, tol, max_iter)
                resultado = f"Solução: {x}\nIterações: {it}\nTempo: {tempo:.6f} s"
            elif metodo == "Seidel":
                A2, b2, ok = tornar_diagonalmente_dominante(A, b)

                if not ok:
                    messagebox.showwarning(
                        "Aviso de Convergência",
                        "⚠ A matriz NÃO é diagonalmente dominante, mesmo após reorganizar as linhas.\n"
                        "Gauss-Seidel pode NÃO convergir."
                    )

                x, it, tempo = gauss_seidel(A2, b2, tol, max_iter)
                resultado = f"Solução: {x}\nIterações: {it}\nTempo: {tempo:.6f} s"
            else:
                resultado = "Método não implementado."

        # Mostrar resultado na interface
            self.resultado_text.delete("1.0", tk.END)
            self.resultado_text.insert(tk.END, resultado)

        except ValueError as e:
            messagebox.showerror("Erro", str(e))


app = App(root)

root.mainloop()
