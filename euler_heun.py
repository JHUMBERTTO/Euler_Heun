"""
Aproximación numérica de PVI de primer orden con Euler simple, Euler modificado (Heun),
Runge-Kutta de 2° orden (punto medio) y Runge-Kutta de 4° orden.

        dy/dx = f(x, y),     y(x0) = y0,     x en [x0, xf]

Ambos métodos salen de truncar la serie de Taylor de y alrededor de x_n:

        y(x_n + h) = y(x_n) + h y'(x_n) + (h^2/2) y''(x_n) + O(h^3)

  * Euler simple  : conserva solo el término lineal              -> error global O(h)
  * Heun          : aproxima el término cuadrático promediando
                    la pendiente al inicio y al final del paso   -> error global O(h^2)
  * RK2 (p. medio): usa la pendiente a la mitad del paso         -> error global O(h^2)
  * RK4           : promedio ponderado de 4 pendientes            -> error global O(h^4)

Uso:          python euler_heun.py
Requisitos:   pip install sympy numpy pandas matplotlib tabulate
"""

import os
import re
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
from tabulate import tabulate

x, y = sp.symbols("x y", real=True)

# Permiten escribir "3x^2", "2x - y", "e^(x^2/2)" sin '*' ni '**'
TRANSFORMACIONES = standard_transformations + (implicit_multiplication_application, convert_xor)
LOCALES = {
    "x": x, "y": y,
    "e": sp.E, "E": sp.E, "pi": sp.pi,
    "exp": sp.exp, "ln": sp.log, "log": sp.log, "sqrt": sp.sqrt,
    "sin": sp.sin, "sen": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "abs": sp.Abs,
}

TOL = 1e-9
CARPETA_GRAFICAS = "graficas"
MAX_FILAS = 25      # tablas más largas se recortan a las primeras y últimas FILAS_EXTREMO filas
FILAS_EXTREMO = 10

# "claro" para documentos con fondo blanco, "oscuro" para fondos oscuros
TEMA = "claro"

if TEMA == "oscuro":
    FONDO = "#1e1e1e"
    plt.rcParams.update({
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
        "axes.edgecolor": "#8a8a8a", "axes.labelcolor": "#e6e6e6", "axes.titlecolor": "#ffffff",
        "xtick.color": "#cfcfcf", "ytick.color": "#cfcfcf", "text.color": "#e6e6e6",
        "grid.color": "#5a5a5a", "grid.linestyle": "--", "grid.alpha": 0.5,
        "legend.facecolor": "#2a2a2a", "legend.edgecolor": "#5a5a5a",
    })
    COLOR_EXACTA, COLOR_EULER, COLOR_HEUN = "#f2f2f2", "#ff7b6b", "#4fc3f7"
    COLOR_RK2, COLOR_RK4 = "#81c784", "#ce93d8"
    MAPA_H = (plt.cm.plasma, 0.35, 0.95)   # colormap y rango usados para distinguir los h
else:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "grid.color": "#b0b0b0", "grid.linestyle": "--", "grid.alpha": 0.6,
    })
    COLOR_EXACTA, COLOR_EULER, COLOR_HEUN = "#111111", "#d62728", "#1f77b4"
    COLOR_RK2, COLOR_RK4 = "#2ca02c", "#9467bd"
    MAPA_H = (plt.cm.viridis, 0.0, 0.85)

# (f(x, y), y_exacta(x), x0, y0, xf, [h])
EJERCICIOS_TABLA = [
    ("3*x**2 - 6*x + 2", "x**3 - 3*x**2 + 2*x + 1", 0.0, 1.0, 3.0, [1.0, 0.5, 0.3, 0.15, 0.05]),
    ("x*y",              "exp(x**2/2)",             0.0, 1.0, 2.0, [0.5, 0.25, 0.2, 0.1, 0.05]),
    ("4 - 2*y",          "2 - 3/2*exp(-2*x)",       0.0, 0.5, 2.0, [0.5, 0.25, 0.2, 0.1, 0.05]),
    ("2*x - y + 1",      "2*x - 1 + 3*exp(-x)",     0.0, 2.0, 2.0, [0.5, 0.4, 0.25, 0.1, 0.05]),
]


class ValidacionError(Exception):
    """Entrada inválida, función no analítica en el intervalo o solución inconsistente con la ED."""


# --- Lectura de datos -------------------------------------------------------

def a_expresion(texto, permitidas, nombre):
    """Convierte el texto del usuario en una expresión de SymPy.

    Solo acepta los símbolos de `permitidas` (x, y para la ED; x para la solución),
    así un error de tecleo como 'z' se detecta aquí y no a mitad del cálculo.
    """
    texto = re.sub(r"^\s*(dy\s*/\s*dx|y'|y)\s*=\s*", "", texto.strip())  # quita "dy/dx =" o "y ="
    if not texto:
        raise ValidacionError(f"{nombre}: la expresión está vacía.")
    try:
        expr = parse_expr(texto, local_dict=LOCALES, transformations=TRANSFORMACIONES)
    except Exception as e:
        raise ValidacionError(f"{nombre}: no se pudo interpretar '{texto}' ({e}).")
    if not isinstance(expr, sp.Expr):
        raise ValidacionError(f"{nombre}: '{texto}' no es una expresión matemática.")

    extras = expr.free_symbols - set(permitidas)
    if extras:
        nombres = ", ".join(sorted(str(s) for s in extras))
        validas = ", ".join(str(s) for s in permitidas)
        raise ValidacionError(f"{nombre}: símbolos no permitidos ({nombres}). Solo se acepta: {validas}.")
    return expr


def pedir(prompt, convertir):
    """Repite la pregunta hasta que `convertir` acepte la respuesta."""
    while True:
        try:
            return convertir(input(prompt))
        except ValidacionError as e:
            print(f"  ✗ {e}")


def a_numero(texto):
    """Acepta números y expresiones constantes como 'pi/2' o '1/3'."""
    try:
        valor = float(sp.sympify(texto.strip().replace("^", "**"), locals=LOCALES))
    except Exception:
        raise ValidacionError(f"'{texto}' no es un número válido.")
    if not np.isfinite(valor):
        raise ValidacionError("El valor debe ser finito.")
    return valor


def a_lista_pasos(texto):
    """Lee uno o varios h separados por coma, espacio o punto y coma."""
    partes = [p for p in re.split(r"[,\s;]+", texto.strip()) if p]
    if not partes:
        raise ValidacionError("Ingresa al menos un valor de h.")
    pasos = [a_numero(p) for p in partes]
    if any(h <= 0 for h in pasos):
        raise ValidacionError("Todos los h deben ser positivos.")
    return pasos


def leer_problema():
    print("\nEjemplos de sintaxis:  3x^2 - 6x + 2   |   x*y   |   e^(x^2/2)   |   2 - 3/2*exp(-2x)")
    f = pedir("  Ecuación diferencial  dy/dx = ", lambda t: a_expresion(t, (x, y), "Ecuación diferencial"))
    ye = pedir("  Solución analítica exacta  y(x) = ", lambda t: a_expresion(t, (x,), "Solución exacta"))
    x0 = pedir("  Valor inicial x0 = ", a_numero)
    y0 = pedir("  Valor inicial y0 = y(x0) = ", a_numero)
    xf = pedir("  Valor final del intervalo xf = ", a_numero)
    pasos = pedir("  Tamaño(s) de paso h (separados por coma) = ", a_lista_pasos)
    return f, ye, x0, y0, xf, pasos


# --- Validaciones -----------------------------------------------------------

def evaluar_en_malla(expr, xs, ys=None):
    """Evalúa `expr` en arreglos de numpy y regresa valores complejos.

    Se usa dtype complejo para poder detectar si la expresión sale de los reales
    (p. ej. sqrt o log de un negativo) en lugar de que numpy devuelva nan en silencio.
    """
    with np.errstate(all="ignore"):
        if ys is None:
            vals = np.asarray(sp.lambdify(x, expr, "numpy")(xs), dtype=complex)
        else:
            vals = np.asarray(sp.lambdify((x, y), expr, "numpy")(xs, ys), dtype=complex)
    if vals.shape != xs.shape:  # una expresión constante regresa un escalar
        vals = np.full(xs.shape, complex(vals))
    return vals


def validar_problema(f, ye, x0, y0, xf, pasos):
    """Revisa que el PVI tenga sentido antes de aproximarlo; lanza ValidacionError si no.

    1. Intervalo válido y cada h divide [x0, xf] (el último paso debe caer en xf).
    2. y(x) continua, real y finita en [x0, xf] (sin singularidades).
    3. f y ∂f/∂y finitas sobre la curva solución: hipótesis del teorema de
       existencia y unicidad, y lo que necesitan Euler/Heun para converger.
    4. La solución satisface la ED: y'(x) - f(x, y(x)) ≡ 0.
    5. La solución cumple la condición inicial y(x0) = y0.
    """
    if xf <= x0:
        raise ValidacionError(f"El intervalo es inválido: xf = {xf} debe ser mayor que x0 = {x0}.")
    largo = xf - x0
    for h in pasos:
        if h > largo + TOL:
            raise ValidacionError(f"h = {h} es mayor que el largo del intervalo ({largo}).")
        n = largo / h
        if abs(n - round(n)) > 1e-6:
            raise ValidacionError(
                f"h = {h} no divide exactamente [{x0}, {xf}] ({n:.4f} pasos); no se llegaría a xf.")

    # (2) Primero de forma simbólica; si SymPy no puede decidir, la revisión numérica lo cubre
    intervalo = sp.Interval(sp.nsimplify(x0), sp.nsimplify(xf))
    try:
        dominio = continuous_domain(ye, x, intervalo)
        if not intervalo.is_subset(dominio):
            raise ValidacionError(
                f"La solución exacta y(x) = {ye} no es continua/analítica en todo [{x0:g}, {xf:g}]: "
                f"hay una singularidad o discontinuidad (dominio continuo: {dominio}).")
    except (NotImplementedError, TypeError):
        pass

    malla = np.linspace(x0, xf, 401)
    y_malla = evaluar_en_malla(ye, malla)
    if not np.all(np.isfinite(y_malla)) or np.max(np.abs(y_malla.imag)) > TOL:
        raise ValidacionError(f"y(x) = {ye} no es real y finita en todo [{x0}, {xf}].")
    y_malla = y_malla.real

    # (3)
    for expr, nombre in ((f, "f(x, y)"), (sp.diff(f, y), "∂f/∂y")):
        vals = evaluar_en_malla(expr, malla, y_malla)
        if not np.all(np.isfinite(vals)) or np.max(np.abs(vals.imag)) > TOL:
            raise ValidacionError(
                f"{nombre} = {expr} no es finita/real a lo largo de la solución en [{x0}, {xf}]; "
                "no se garantiza solución única ni convergencia del método.")

    # (4) simplify no siempre reduce a 0 una identidad verdadera (p. ej. con logs o raíces),
    #     así que si no da 0 se confirma numéricamente antes de rechazar
    residuo = sp.simplify(sp.diff(ye, x) - f.subs(y, ye))
    if residuo != 0:
        r = evaluar_en_malla(residuo, malla)
        if not np.all(np.isfinite(r)) or np.max(np.abs(r)) > 1e-7 * (1 + np.max(np.abs(y_malla))):
            raise ValidacionError(
                "La solución exacta NO satisface la ecuación diferencial.\n"
                f"    d/dx[{ye}] = {sp.simplify(sp.diff(ye, x))}\n"
                f"    f(x, y(x)) = {sp.simplify(f.subs(y, ye))}\n"
                f"    residuo    = {residuo}")

    # (5)
    y_en_x0 = float(ye.subs(x, x0))
    if abs(y_en_x0 - y0) > 1e-8 * (1 + abs(y0)):
        raise ValidacionError(
            f"La solución exacta no cumple la condición inicial: y({x0}) = {y_en_x0:g}, pero y0 = {y0:g}.")


# --- Métodos numéricos ------------------------------------------------------

def euler_simple(f_num, x0, y0, h, N):
    """Euler simple: avanza h en la dirección de la pendiente en el punto actual.

        y_{n+1} = y_n + h f(x_n, y_n)

    Regresa los arreglos (x_n, y_n), n = 0..N.
    """
    xs = np.empty(N + 1)
    ys = np.empty(N + 1)
    xs[0], ys[0] = x0, y0
    for n in range(N):
        ys[n + 1] = ys[n] + h * f_num(xs[n], ys[n])
        # x_n = x0 + n h en vez de xs[n] + h: sumar h repetidamente acumula error de
        # redondeo y el último punto podría no caer exactamente en xf
        xs[n + 1] = x0 + (n + 1) * h
    return xs, ys


def euler_modificado(f_num, x0, y0, h, N):
    """Euler modificado (Heun): método predictor-corrector.

        k1      = f(x_n, y_n)                  pendiente al inicio del paso
        y*      = y_n + h k1                   predictor: un paso de Euler
        k2      = f(x_{n+1}, y*)               pendiente estimada al final del paso
        y_{n+1} = y_n + (h/2)(k1 + k2)         corrector: avanza con el promedio

    Regresa los arreglos (x_n, y_n), n = 0..N.
    """
    xs = np.empty(N + 1)
    ys = np.empty(N + 1)
    xs[0], ys[0] = x0, y0
    for n in range(N):
        xs[n + 1] = x0 + (n + 1) * h
        k1 = f_num(xs[n], ys[n])
        y_pred = ys[n] + h * k1
        k2 = f_num(xs[n + 1], y_pred)
        ys[n + 1] = ys[n] + (h / 2) * (k1 + k2)
    return xs, ys


def rk2_punto_medio(f_num, x0, y0, h, N):
    """Runge-Kutta de 2° orden, variante del punto medio.

        k1      = f(x_n, y_n)                    pendiente al inicio del paso
        k2      = f(x_n + h/2, y_n + (h/2) k1)   pendiente a la mitad del paso
        y_{n+1} = y_n + h k2                     avanza con la pendiente media

    Regresa los arreglos (x_n, y_n), n = 0..N.
    """
    xs = np.empty(N + 1)
    ys = np.empty(N + 1)
    xs[0], ys[0] = x0, y0
    for n in range(N):
        xs[n + 1] = x0 + (n + 1) * h
        k1 = f_num(xs[n], ys[n])
        k2 = f_num(xs[n] + h / 2, ys[n] + (h / 2) * k1)
        ys[n + 1] = ys[n] + h * k2
    return xs, ys


def rk4(f_num, x0, y0, h, N):
    """Runge-Kutta clásico de 4° orden.

        k1      = f(x_n,       y_n)
        k2      = f(x_n + h/2, y_n + (h/2) k1)
        k3      = f(x_n + h/2, y_n + (h/2) k2)
        k4      = f(x_n + h,   y_n + h k3)
        y_{n+1} = y_n + (h/6)(k1 + 2 k2 + 2 k3 + k4)

    Regresa los arreglos (x_n, y_n), n = 0..N.
    """
    xs = np.empty(N + 1)
    ys = np.empty(N + 1)
    xs[0], ys[0] = x0, y0
    for n in range(N):
        xs[n + 1] = x0 + (n + 1) * h
        k1 = f_num(xs[n], ys[n])
        k2 = f_num(xs[n] + h / 2, ys[n] + (h / 2) * k1)
        k3 = f_num(xs[n] + h / 2, ys[n] + (h / 2) * k2)
        k4 = f_num(xs[n + 1], ys[n] + h * k3)
        ys[n + 1] = ys[n] + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return xs, ys


# Columna -> función; este orden se usa en tablas, gráficas y resumen
METODOS = {
    "Euler Simple": euler_simple,
    "Heun": euler_modificado,
    "RK2": rk2_punto_medio,
    "RK4": rk4,
}


def resolver(f, ye, x0, y0, xf, h):
    """Aplica cada método de METODOS con un h; regresa la tabla de resultados y errores."""
    f_num = sp.lambdify((x, y), f, "math")
    ye_num = sp.lambdify(x, ye, "math")
    N = int(round((xf - x0) / h))
    aproximaciones = {}
    try:
        for nombre, metodo in METODOS.items():
            xs, aproximaciones[nombre] = metodo(f_num, x0, y0, h, N)
        y_exacta = np.array([float(ye_num(xi)) for xi in xs])
    except (ArithmeticError, ValueError) as e:
        raise ValidacionError(f"Falló la evaluación numérica con h = {h}: {e}")
    for nombre, ys in aproximaciones.items():
        if not np.all(np.isfinite(ys)):
            raise ValidacionError(
                f"La aproximación de {nombre} diverge (valores no finitos) con h = {h}.")

    # "Euler Simple" -> "Error Euler"; los demás conservan su nombre ("Error Heun", ...)
    errores = {f"Error {nombre.split()[0]}": np.abs(y_exacta - ys)
               for nombre, ys in aproximaciones.items()}
    return pd.DataFrame({"Paso": np.arange(N + 1), "x": xs, **aproximaciones,
                         "Solución Exacta": y_exacta, **errores})


# --- Salida: tablas y gráficas ----------------------------------------------

FORMATOS = {"Paso": "{:d}", "x": "{:.4f}", "Euler Simple": "{:.6f}", "Heun": "{:.6f}",
            "RK2": "{:.6f}", "RK4": "{:.6f}", "Solución Exacta": "{:.6f}",
            "Error Euler": "{:.3e}", "Error Heun": "{:.3e}", "Error RK2": "{:.3e}", "Error RK4": "{:.3e}"}

# Estilo de cada método en las gráficas: (color, marcador, línea, etiqueta en la leyenda)
ESTILOS = {
    "Euler Simple": (COLOR_EULER, "o", "--", "Euler Simple"),
    "Heun": (COLOR_HEUN, "s", ":", "Euler Modificado (Heun)"),
    "RK2": (COLOR_RK2, "^", "-.", "RK2 (punto medio)"),
    "RK4": (COLOR_RK4, "D", "-", "RK4"),
}


def imprimir_tabla(df, h):
    """Imprime la tabla de un h; si tiene más de MAX_FILAS filas muestra solo los extremos.

    Los números se formatean aquí a texto porque la fila "..." convierte las columnas
    en texto y tabulate dejaría de aplicar el formato numérico.
    """
    print(f"\n  h = {h:g}   ({len(df) - 1} pasos, {len(df)} filas)")
    filas = [[FORMATOS[c].format(fila[c]) for c in df.columns] for fila in df.to_dict("records")]
    if len(filas) > MAX_FILAS:
        filas = filas[:FILAS_EXTREMO] + [["..."] * len(df.columns)] + filas[-FILAS_EXTREMO:]
    print(tabulate(filas, headers=list(df.columns), tablefmt="fancy_grid",
                   disable_numparse=True, stralign="right"))


def graficar(df, f, ye, h, num_ec):
    """Genera y guarda la figura de un h: solución exacta continua y los puntos de cada método."""
    x_fino = np.linspace(df["x"].iloc[0], df["x"].iloc[-1], 500)
    df_continua = pd.DataFrame({"x": x_fino, "Solución analítica": evaluar_en_malla(ye, x_fino).real})

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    # Marcadores más chicos cuando hay muchos puntos para que no tapen la curva exacta
    tam = 5 if len(df) <= 25 else 3.5
    df_continua.plot(x="x", y="Solución analítica", ax=ax, color=COLOR_EXACTA, linewidth=2)
    for metodo, (color, marcador, linea, etiqueta) in ESTILOS.items():
        df.plot(x="x", y=metodo, ax=ax, color=color, marker=marcador, linestyle=linea,
                linewidth=1, markersize=tam, label=etiqueta)

    ax.set_title(rf"Ecuación {num_ec}:  $\frac{{dy}}{{dx}} = {sp.latex(f)}$,   h = {h:g}", fontsize=13)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

    os.makedirs(CARPETA_GRAFICAS, exist_ok=True)
    ruta = os.path.join(CARPETA_GRAFICAS, f"ec{num_ec}_h{h:g}".replace(".", "p") + ".png")
    try:
        fig.savefig(ruta, dpi=130)
    except ValueError:
        # mathtext de matplotlib no soporta todo el LaTeX que genera SymPy: título en texto plano
        ax.set_title(f"Ecuación {num_ec}:  dy/dx = {f},   h = {h:g}", fontsize=13)
        fig.savefig(ruta, dpi=130)
    return fig, ruta


def graficar_convergencia(resultados, f, ye, num_ec):
    """Superpone todos los h de una ecuación para comparar la convergencia.

    Un panel por método (cuadrícula 2x2) con la misma escala en y; el color va de
    tenue (h grande) a intenso (h pequeño) para que se vea cómo cada método se
    acerca a la solución analítica al refinar la malla.
    """
    pasos = sorted(resultados, reverse=True)
    mapa, inicio, fin = MAPA_H
    colores = mapa(np.linspace(inicio, fin, len(pasos)))
    x_fino = np.linspace(resultados[pasos[0]]["x"].iloc[0], resultados[pasos[0]]["x"].iloc[-1], 500)
    df_continua = pd.DataFrame({"x": x_fino, "Solución analítica": evaluar_en_malla(ye, x_fino).real})

    fig, ejes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    for ax, metodo in zip(ejes.flat, METODOS):
        titulo = ESTILOS[metodo][3]
        df_continua.plot(x="x", y="Solución analítica", ax=ax, color=COLOR_EXACTA, linewidth=2.2, zorder=10)
        for h, color in zip(pasos, colores):
            df = resultados[h]
            df.plot(x="x", y=metodo, ax=ax, color=color, marker="o", markersize=3 if len(df) > 25 else 4,
                    linewidth=1.2, label=f"h = {h:g}")
        ax.set_title(titulo)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(True)
        ax.legend()

    ruta = os.path.join(CARPETA_GRAFICAS, f"ec{num_ec}_convergencia.png")
    try:
        fig.suptitle(rf"Ecuación {num_ec}:  $\frac{{dy}}{{dx}} = {sp.latex(f)}$  —  convergencia al reducir h",
                     fontsize=14)
        fig.tight_layout()
        fig.savefig(ruta, dpi=130)
    except ValueError:
        fig.suptitle(f"Ecuación {num_ec}:  dy/dx = {f}  —  convergencia al reducir h", fontsize=14)
        fig.savefig(ruta, dpi=130)
    return fig, ruta


def procesar(num_ec, f, ye, x0, y0, xf, pasos):
    """Corre todos los h de una ecuación: tabla y gráfica por h, y al final un resumen de errores."""
    print("\n" + "=" * 100)
    print(f"ECUACIÓN {num_ec}:  dy/dx = {f}    y({x0:g}) = {y0:g}    x ∈ [{x0:g}, {xf:g}]")
    print(f"Solución exacta:  y(x) = {ye}")
    print("=" * 100)

    resumen = []
    figuras = []
    resultados = {}
    for h in pasos:
        df = resolver(f, ye, x0, y0, xf, h)
        resultados[h] = df
        imprimir_tabla(df, h)
        fig, ruta = graficar(df, f, ye, h, num_ec)
        figuras.append(fig)
        print(f"  Gráfica guardada en: {ruta}")
        columnas_error = [c for c in df.columns if c.startswith("Error")]
        resumen.append({"h": h, "N": len(df) - 1,
                        **{f"{c} máx.": df[c].max() for c in columnas_error},
                        **{f"{c} en xf": df[c].iloc[-1] for c in columnas_error}})

    fig, ruta = graficar_convergencia(resultados, f, ye, num_ec)
    figuras.append(fig)
    print(f"\n  Gráfica comparativa de convergencia: {ruta}")

    # Al reducir h a la mitad, el error debería bajar ~1/2 (Euler), ~1/4 (Heun, RK2) y ~1/16 (RK4)
    print(f"\n  Resumen de errores — Ecuación {num_ec}")
    print(tabulate(resumen, headers="keys", tablefmt="fancy_grid",
                   showindex=False, floatfmt=("g", "d") + (".3e",) * 8))
    return figuras


# --- Programa principal -----------------------------------------------------

def construir_problema(f_txt, ye_txt, x0, y0, xf, pasos):
    f = a_expresion(f_txt, (x, y), "Ecuación diferencial")
    ye = a_expresion(ye_txt, (x,), "Solución exacta")
    validar_problema(f, ye, x0, y0, xf, pasos)
    return f, ye, x0, y0, xf, pasos


def main():
    print("MÉTODOS DE EULER SIMPLE, EULER MODIFICADO (HEUN), RK2 Y RK4")
    print("  1) Ingresar ecuaciones manualmente")
    print("  2) Cargar los 4 ejercicios de la tabla")
    opcion = input("Opción [1/2]: ").strip()

    problemas = []
    if opcion == "2":
        for datos in EJERCICIOS_TABLA:
            try:
                problemas.append(construir_problema(*datos))
            except ValidacionError as e:
                print(f"  ✗ Ejercicio '{datos[0]}' descartado: {e}")
    else:
        while True:
            try:
                problema = leer_problema()
                validar_problema(*problema)
                problemas.append(problema)
                print("  ✓ Problema validado: la solución satisface la ED y la condición inicial.")
            except ValidacionError as e:
                print(f"\n  ✗ ERROR DE VALIDACIÓN: {e}\n  Vuelve a ingresar el problema.")
                continue
            if input("\n¿Agregar otra ecuación? (s/n): ").strip().lower() not in ("s", "si", "sí"):
                break

    figuras = []
    for i, problema in enumerate(problemas, start=1):
        try:
            figuras += procesar(i, *problema)
        except ValidacionError as e:
            print(f"\n  ✗ Ecuación {i}: {e}")

    print(f"\nSe generaron {len(figuras)} gráficas en la carpeta '{CARPETA_GRAFICAS}/'.")
    # Con backend no interactivo (Agg) no hay ventana que abrir
    if figuras and "agg" not in matplotlib.get_backend().lower():
        if input("¿Mostrarlas en pantalla? (s/n): ").strip().lower() in ("s", "si", "sí"):
            plt.show()
    plt.close("all")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nPrograma terminado por el usuario.")
        sys.exit(0)
