import time
import math

def tornar_diagonalmente_dominante(A, b):
    n = len(A)
    A = [linha[:] for linha in A]
    b = b[:]

    for i in range(n):
        # índice da linha com maior |A[k][i]| a partir de i
        melhor_linha = max(range(i, n), key=lambda k: abs(A[k][i]))

        # se o maior elemento naquela coluna for zero → sem chance
        if abs(A[melhor_linha][i]) == 0:
            return A, b, False

        # troca as linhas
        if melhor_linha != i:
            A[i], A[melhor_linha] = A[melhor_linha], A[i]
            b[i], b[melhor_linha] = b[melhor_linha], b[i]

    # verificar se ficou diagonalmente dominante
    for i in range(n):
        diag = abs(A[i][i])
        soma = sum(abs(A[i][j]) for j in range(n) if j != i)
        if diag < soma:
            return A, b, False

    return A, b, True


def eh_diagonalmente_dominante(A):
    n = len(A)
    for i in range(n):
        diag = abs(A[i][i])
        soma = sum(abs(A[i][j]) for j in range(n) if j != i)
        if diag < soma:
            return False
    return True


def criterio_sassenfeld(A):
    n = len(A)
    beta = [0]*n

    for i in range(n):
        soma = 0
        for j in range(n):
            if j < i:
                soma += abs(A[i][j]) * beta[j]
            elif j > i:
                soma += abs(A[i][j])
        beta[i] = soma / abs(A[i][i])

    return max(beta)


def gauss_sem_pivoteamento(A, b, mostrar_passos=False):
    """
    Resolve o sistema Ax = b usando eliminação de Gauss sem pivoteamento.
    Retorna x (solução) e o tempo de execução.
    """
    start_time = time.time()
    
    n = len(A)
    # Cria uma cópia para não alterar os dados originais
    A = [row[:] for row in A]
    b = b[:]

    # Eliminação
    for i in range(n):
        if A[i][i] == 0:
            raise ValueError(f"Pivô zero na linha {i}. Método sem pivoteamento não pode continuar.")
        for j in range(i+1, n):
            fator = A[j][i] / A[i][i]
            for k in range(i, n):
                A[j][k] -= fator * A[i][k]
            b[j] -= fator * b[i]
            if mostrar_passos:
                print(f"Passo i={i}, j={j}: A={A}, b={b}")

    # Retro-substituição
    x = [0 for _ in range(n)]
    for i in range(n-1, -1, -1):
        soma = sum(A[i][j] * x[j] for j in range(i+1, n))
        x[i] = (b[i] - soma) / A[i][i]

    end_time = time.time()
    tempo = end_time - start_time

    return x, tempo




def fatoracao_LU(A, b, mostrar_passos=False):
    """
    Resolve o sistema Ax = b usando fatoração LU.
    Retorna x (solução) e o tempo de execução.
    """
    start_time = time.time()
    
    n = len(A)
    # Cria cópia para não alterar a matriz original
    A = [row[:] for row in A]
    b = b[:]

    # Inicializa L e U
    L = [[0.0]*n for _ in range(n)]
    U = [[0.0]*n for _ in range(n)]

    for i in range(n):
        # Calcula U
        for k in range(i, n):
            soma = sum(L[i][j]*U[j][k] for j in range(i))
            U[i][k] = A[i][k] - soma

        # Calcula L
        for k in range(i, n):
            if i == k:
                L[i][i] = 1.0  # diagonal de L = 1
            else:
                if U[i][i] == 0:
                    raise ValueError(f"Pivô zero na linha {i}. LU não pode continuar sem pivoteamento.")
                soma = sum(L[k][j]*U[j][i] for j in range(i))
                L[k][i] = (A[k][i] - soma) / U[i][i]

        if mostrar_passos:
            print(f"Passo i={i}")
            print("L =", L)
            print("U =", U)

    # Resolve Ly = b (substituição para frente)
    y = [0]*n
    for i in range(n):
        soma = sum(L[i][j]*y[j] for j in range(i))
        y[i] = b[i] - soma

    # Resolve Ux = y (retro-substituição)
    x = [0]*n
    for i in range(n-1, -1, -1):
        soma = sum(U[i][j]*x[j] for j in range(i+1, n))
        if U[i][i] == 0:
            raise ValueError(f"Pivô zero na linha {i}. Não é possível resolver.")
        x[i] = (y[i] - soma)/U[i][i]

    end_time = time.time()
    tempo = end_time - start_time

    return x, tempo, L, U




def gauss_pivoteamento_parcial(A, b, mostrar_passos=False):
    """
    Resolve o sistema Ax = b usando eliminação de Gauss com pivoteamento parcial.
    Retorna x (solução) e o tempo de execução.
    """
    start_time = time.time()
    
    n = len(A)
    # Cria cópias para não alterar os originais
    A = [row[:] for row in A]
    b = b[:]

    for i in range(n):
        # Encontrar o maior pivô na coluna i
        max_row = max(range(i, n), key=lambda r: abs(A[r][i]))
        if A[max_row][i] == 0:
            raise ValueError(f"Matriz singular detectada na coluna {i}")
        # Trocar linhas
        if max_row != i:
            A[i], A[max_row] = A[max_row], A[i]
            b[i], b[max_row] = b[max_row], b[i]
            if mostrar_passos:
                print(f"Trocando linha {i} com linha {max_row}")

        # Eliminação
        for j in range(i+1, n):
            fator = A[j][i] / A[i][i]
            for k in range(i, n):
                A[j][k] -= fator * A[i][k]
            b[j] -= fator * b[i]

            if mostrar_passos:
                print(f"Passo i={i}, j={j}: A={A}, b={b}")

    # Retro-substituição
    x = [0 for _ in range(n)]
    for i in range(n-1, -1, -1):
        soma = sum(A[i][j]*x[j] for j in range(i+1, n))
        x[i] = (b[i] - soma)/A[i][i]

    end_time = time.time()
    tempo = end_time - start_time

    return x, tempo




def gauss_pivoteamento_completo(A, b, mostrar_passos=False):
    """
    Resolve o sistema Ax = b usando eliminação de Gauss com pivoteamento completo.
    Retorna x (solução) e o tempo de execução.
    """
    start_time = time.time()
    
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]

    # Permutação das colunas
    col_perm = list(range(n))

    for i in range(n):
        # Encontrar o maior pivô na submatriz A[i:n][i:n]
        max_val = 0
        max_row, max_col = i, i
        for r in range(i, n):
            for c in range(i, n):
                if abs(A[r][c]) > max_val:
                    max_val = abs(A[r][c])
                    max_row, max_col = r, c

        if max_val == 0:
            raise ValueError("Matriz singular detectada")

        # Trocar linhas
        if max_row != i:
            A[i], A[max_row] = A[max_row], A[i]
            b[i], b[max_row] = b[max_row], b[i]
            if mostrar_passos:
                print(f"Trocando linha {i} com linha {max_row}")

        # Trocar colunas
        if max_col != i:
            for row in A:
                row[i], row[max_col] = row[max_col], row[i]
            col_perm[i], col_perm[max_col] = col_perm[max_col], col_perm[i]
            if mostrar_passos:
                print(f"Trocando coluna {i} com coluna {max_col}")

        # Eliminação
        for j in range(i+1, n):
            fator = A[j][i]/A[i][i]
            for k in range(i, n):
                A[j][k] -= fator*A[i][k]
            b[j] -= fator*b[i]

            if mostrar_passos:
                print(f"Passo i={i}, j={j}: A={A}, b={b}")

    # Retro-substituição
    x = [0]*n
    for i in range(n-1, -1, -1):
        soma = sum(A[i][j]*x[j] for j in range(i+1, n))
        x[i] = (b[i] - soma)/A[i][i]

    # Reorganizar x de acordo com a permutação de colunas
    x_final = [0]*n
    for i in range(n):
        x_final[col_perm[i]] = x[i]

    end_time = time.time()
    tempo = end_time - start_time

    return x_final, tempo




def fatoracao_cholesky(A, b, mostrar_passos=False):
    """
    Resolve o sistema Ax = b usando fatoração de Cholesky.
    Retorna x (solução), tempo de execução e matriz L (triangular inferior)
    """
    start_time = time.time()
    
    n = len(A)
    A = [row[:] for row in A]
    b = b[:]
    
    # Inicializa L
    L = [[0.0]*n for _ in range(n)]

    for i in range(n):
        for j in range(i+1):
            soma = sum(L[i][k]*L[j][k] for k in range(j))
            if i == j:
                val = A[i][i] - soma
                if val <= 0:
                    raise ValueError("Matriz não positiva definida, Cholesky não aplicável")
                L[i][j] = math.sqrt(val)
            else:
                if L[j][j] == 0:
                    raise ValueError(f"Pivô zero na linha {j}, não é possível continuar")
                L[i][j] = (A[i][j] - soma)/L[j][j]

        if mostrar_passos:
            print(f"Passo i={i}: L = {L}")

    # Resolver Ly = b (substituição para frente)
    y = [0]*n
    for i in range(n):
        soma = sum(L[i][j]*y[j] for j in range(i))
        y[i] = b[i] - soma

    # Resolver L^T x = y (retro-substituição)
    x = [0]*n
    for i in range(n-1, -1, -1):
        soma = sum(L[j][i]*x[j] for j in range(i+1, n))
        x[i] = (y[i] - soma)/L[i][i]

    end_time = time.time()
    tempo = end_time - start_time

    return x, tempo, L




def gauss_jacobi(A, b, tol=1e-6, max_iter=100, mostrar_passos=False): 
    """
    Método iterativo de Gauss–Jacobi para resolver Ax = b.
    """
    if not eh_diagonalmente_dominante(A):
        print(" Aviso: A matriz NÃO é diagonalmente dominante. Jacobi pode divergir.")

    start_time = time.time()
    n = len(A)
    x = [0.0]*n  # inicialização com x0 = 0
    x_new = x[:]

    for it in range(1, max_iter+1):
        for i in range(n):
            soma = sum(A[i][j]*x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - soma)/A[i][i]

        # Critério de parada
        erro = max(abs(x_new[i]-x[i]) for i in range(n))
        if mostrar_passos:
            print(f"Iteração {it}: x={x_new}, erro={erro}")
        if erro < tol:
            end_time = time.time()
            return x_new, it, end_time-start_time

        x = x_new[:]

    end_time = time.time()
    raise ValueError(f"Não convergiu em {max_iter} iterações")




def gauss_seidel(A, b, tol=1e-6, max_iter=100, mostrar_passos=False):
    """
    Método iterativo de Gauss–Seidel para resolver Ax = b.
    """
    if not eh_diagonalmente_dominante(A):
        print(" Aviso: matriz NÃO é diagonalmente dominante — Seidel pode divergir.")

    beta = criterio_sassenfeld(A)
    if beta >= 1:
        print(f" Critério de Sassenfeld = {beta:.4f} ≥ 1 — Seidel provavelmente não converge.")

    start_time = time.time()
    n = len(A)
    x = [0.0]*n

    for it in range(1, max_iter+1):
        x_old = x[:]
        for i in range(n):
            soma = sum(A[i][j]*x[j] for j in range(i)) + sum(A[i][j]*x_old[j] for j in range(i+1, n))
            x[i] = (b[i] - soma)/A[i][i]

        erro = max(abs(x[i]-x_old[i]) for i in range(n))
        if mostrar_passos:
            print(f"Iteração {it}: x={x}, erro={erro}")
        if erro < tol:
            end_time = time.time()
            return x, it, end_time-start_time

    end_time = time.time()
    raise ValueError(f"Não convergiu em {max_iter} iterações")
