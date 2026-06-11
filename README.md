<h1 align="center">
  <img src="assets/logo_asymmetric.png" width="300" />
</h1>

![Python](https://img.shields.io/badge/python-3.9%2B-black) ![Status](https://img.shields.io/badge/status-research-FF4757)

<br>

<p style="font-size: 2em;">/ˈɪ.diˌoʊ/</p>

`idio` is a package for computational and theoretical linguistics designed for use by academics, engineers, language learners and philosophers.


## overview

![idio class hierarchy](src/graph/idio_uml_simple.png)

- **Stratified linguistic architecture** | models language across domain, each implemented as a Python class hierarchy grounded in a philosophically materialist framework.
- **Data-driven setup** | a `Language` is constructed from CSV files specifying syntactic and semantic rules.
- **Dynamic semantics engine** | an `InformationState` built on a semantic `Model` tracks propositional content and topic-focus across successive state transitions, unified into a full discourse by a `Program`.

<br>

**Requires** `pandas` · `nltk` · `phonetic_manipulation` · `anytree` · `numpy` · `ipython`

---
<br>

## acknowledgments

The logic module (`src/utils/logic.py`) is adapted from materials accompanying:

> Gonczarowski, Y. A. & Nisan, N. (2022). *Mathematical Logic through Python*. Cambridge University Press. **[www.LogicThruPython.org](http://www.LogicThruPython.org)**

Implementations within that module are based a **[solution set](https://github.com/hjbolus/Mathematical-Logic-Through-Python)** by Harris J. Bolus.
