# Cálculo Numérico (DIM0404): Sistemas Lineares e Interpolação Polinomial

Trabalho da Unidade 02 de Cálculo Numérico (UFRN). O repositório tem as implementações de:

- **Sistemas lineares:** Eliminação de Gauss (com pivoteamento parcial), Fatoração LU, Gauss-Jacobi e Gauss-Seidel.
- **Interpolação polinomial:** via sistema linear (matriz de Vandermonde), Lagrange e diferenças divididas (Newton).

Os algoritmos foram implementados pelo grupo. O NumPy é usado só para guardar vetores e matrizes e para operações elementares, e o SciPy só para ler e gravar arquivos `.mtx`.

**Integrantes:** André Lucas Gonçalves Gomes, Andriel Vinicius de Medeiros Fernandes, María Paz Marcato.

## Requisitos

- Python 3.14
- [uv](https://docs.astral.sh/uv/) para gerenciar o ambiente e as dependências (as versões ficam fixadas em `uv.lock`)

## Como executar

```bash
uv sync          # cria o ambiente e instala as dependências
uv run main      # executa os experimentos
```

Em `main.py`, a função `main()` escolhe quais questões rodar:

- `questao_1()`: resolve os sistemas das matrizes do MatrixMarket com os 4 métodos e imprime o resíduo máximo e o tempo médio (5 execuções) de cada um. Atenção: as matrizes `bcsstk23` e `bcsstk24` têm cerca de 3.500 × 3.500, e a execução completa pode demorar vários minutos.
- `questao_2()`: roda os itens 2.2, 2.3, 2.4.b e 2.4.c e salva as tabelas em `resultados_questao2/`.

Os parâmetros dos experimentos (intervalos, graus, pontos de teste, semente do vetor `b`, etc.) estão no começo de `main.py`.

## Estrutura

```
matrizes_alvo/            matrizes A (bcsstk22, bcsstk23, bcsstk24) no formato MatrixMarket
matrizes_b/               vetores b gerados para cada matriz (aleatórios em [-50, 50], semente 67)
resultados_questao2/      tabelas geradas pelos experimentos de interpolação (.md)
fluxogramas/              fluxogramas dos três métodos de interpolação
src/cnum_interpolation_and_linear_systems/
├── main.py                       ponto de entrada e configurações dos experimentos
├── pipeline.py                   leitura das matrizes, geração de b, execução e resíduo (Questão 1)
├── experimentos_interpolacao.py  experimentos dos itens 2.2, 2.3 e 2.4
└── ls/
    ├── gauss_elim.py               Eliminação de Gauss com pivoteamento parcial
    ├── lu.py                       Fatoração LU
    ├── gauss_jacobi.py             Método de Gauss-Jacobi
    ├── gauss_seidel.py             Método de Gauss-Seidel
    ├── utils.py                    substituições (à frente e retroativa) e distâncias entre vetores
    ├── interpolacao_sist_linear.py interpolação via sistema linear (Vandermonde) e Horner
    ├── interpolacao_lagrange.py    interpolação de Lagrange
    └── interpolacao_newton.py      interpolação por diferenças divididas (Newton)
```

## Métodos

### Sistemas lineares (`ls/`)

Todos recebem `a` (matriz `n × n`, `np.ndarray`) e `b` (vetor de tamanho `n`) e retornam o vetor solução `x`.

| Função | Tipo | Observações |
|---|---|---|
| `gauss_elim(a, b)` | direto | pivoteamento parcial + retrossubstituição |
| `lu(a, b)` | direto | decompõe `A = LU`, resolve `Ly = b` e depois `Ux = y`; erro se houver pivô nulo |
| `gauss_jacobi(a, b, epsilon=1e-6)` | iterativo | erro se a diagonal tiver zero; para quando o critério de distância é satisfeito ou quando há divergência (NaN/Inf) |
| `gauss_seidel(a, b, epsilon=1e-6)` | iterativo | igual ao Jacobi, mas usa os valores já atualizados na mesma iteração |

A qualidade da solução é medida pelo resíduo máximo `max |b - A x|` (`residuo_maximo` em `pipeline.py`).

### Interpolação (`ls/`)

Os métodos recebem o tabelamento como dois vetores `xs` e `ys` com `n + 1` pontos e `xs` distintos (`validar_pontos` faz essa checagem).

| Função | Saída |
|---|---|
| `interpolacao_sist_linear(xs, ys)` | coeficientes `[a_0, ..., a_n]` de `P(x) = a_0 + a_1 x + ... + a_n x^n`; o sistema de Vandermonde é resolvido com `gauss_elim` |
| `avaliar_polinomio(coefs, x)` | valor de `P(x)` pelo método de Horner |
| `lagrange(xs, ys, x)` | valor do polinômio de Lagrange em `x` |
| `coeficientes_newton(xs, ys)` | coeficientes das diferenças divididas |
| `newton(xs, ys, x)` | valor do polinômio de Newton em `x` |

## Experimentos

- **Questão 1:** matrizes `bcsstk22`, `bcsstk23` e `bcsstk24` do [MatrixMarket](https://math.nist.gov/MatrixMarket/), com `b` aleatório em `[-50, 50]` e precisão `1e-6` nos métodos iterativos.
- **2.2:** `f(x) = e^x` em `[1, 3]`, graus 3, 4, 5 e 10, pelos três métodos.
- **2.3:** `f(x) = 1/(1 + 25x²)` em `[0, 4]`, graus 4, 10 e 15, via sistema linear.
- **2.4:** concentração de CO₂ (NOAA): estimativa para 2008 com graus 2 e 3, e ano em que a concentração chegou a 350 ppm (polinômio de grau 2 + bissecção).

O relatório completo, com pseudocódigos, fluxogramas e análise dos resultados, foi entregue em separado.
