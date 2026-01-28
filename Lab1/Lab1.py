import numpy as np
import matplotlib.pyplot as plt
from math import *

x = np.linspace(-5,5,1001)

plt.title("Wykres funkcji f(x)")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.ticklabel_format(axis='both', style='plain')

def wykres():
    match input("Podaj funkcję: "):
        case "1":
            func = lambda x: tanh(x)
        case "2":
            func = lambda x: (exp(x)-exp(-x))/(exp(x)+exp(-x))
        case "3":
            func = lambda x: 1/(1+exp(-x))
        case "4":
            func = lambda x: x if x > 0 else 0
        case "5":
            func = lambda x: x if x > 0 else exp(x)-1
        case _:
            print("Nie ma takiej funkcji")
            return
    y = [func(xi) for xi in x]
    plt.plot(x,y)
    plt.show()

wykres()
while input("Czy chcesz zobaczyć wykres innej funkcji? (T/n)\n")!="n":
    wykres()
    
