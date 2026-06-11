# CLAUDE.md — idio

**idio** /ˈɪ.diˌoʊ/ is a minimalist Python package for computational and theoretical linguistics, grounded in a philosophically materialist framework. It is a graduate research project formalizing materialist linguistic theory computationally.

---

## Project layout

```
src/
  idio.py              # Primary source (~2600+ lines). All core classes live here.
  utils/
    logic.py           # Propositional + predicate logic engine
    tools.py           # Utilities: @frozen, memoization, list/string helpers
  graph/
    idio_uml.html      # Interactive Cytoscape.js UML class diagram (open in browser)
language/
  demo/
    struct/
      grammar.csv      # Grammar rules (marker, syntax rule, semantic rule)
      mediolect.csv    # Shared syntactic rule formulae
      idiolect.csv     # Individual semantic rule formulae
    models/
      socrates.json    # Example semantic model
_dev/                  # Jupyter notebooks for development and demos
requirements.txt
```

---

## Linguistic layers modeled

The package models language across six stacked layers:

| Layer | Classes |
|---|---|
| Semiotics | `PublicObject`, `Sign`, `Letter`, `Alphabet` |
| Phonology | `Phoneme`, `SpeechAct` |
| Morphosyntax | `Feature`, `SyntacticObject`, `Morpheme`, `Word`, `Lexeme`, `PhraseStructure`, `Sentence`, `SentenceFragment` |
| Rules | `SemanticRule`, `SyntheticRule`, `SyntaxRule`, `ConstructionRule`, `GrammarRule` |
| Language | `Language` |
| Update semantics | `Proposition`, `Update`, `InformationState`, `Program` |

---

## Key design decisions

### `@frozen` immutability decorator
Defined in `src/utils/tools.py`. Wraps `__setattr__`/`__init__` to make objects immutable after construction. Used on `PropositionalFormula`, `Term`, and `Formula` in `logic.py`. **Do not apply `@frozen` twice in an inheritance chain** — nested `mutable_ids` closures will prevent attribute assignment at runtime.

### Import ordering for `Expression`
Both `utils.logic` and `nltk.sem.logic` define a class named `Expression`. The collision is resolved by import order:
```python
from utils.logic import I, VAR_SEQ, Term, Formula, Model
from nltk.sem.logic import Expression as NLTKExpression  # pinned alias first
from nltk.sem.logic import *                              # wildcard may override Expression
from utils.logic import Expression                        # re-imported last to own bare name
```
`Expression` always refers to `utils.logic.Expression`. `NLTKExpression` always refers to `nltk.sem.logic.Expression`. Do not change this ordering.

### CSV-driven `Language`
The `Language` class reads three CSV files at construction time:
- `grammar.csv` — maps grammar markers to syntax/semantic rule pairs
- `mediolect.csv` — syntactic rule formulae (shared, convention-governed)
- `idiolect.csv` — semantic rule formulae (individual, meaning-constituting)

Empirical linguistic data is kept strictly separated from code.

### Logic layer (`src/utils/logic.py`)
Adapted from Gonczarowski & Nisan, *Mathematical Logic through Python* (Cambridge University Press), with solutions by Harris J. Bolus.

Class hierarchy:
```
Expression          # Abstract base (added by idio)
├── PropositionalFormula
├── Term
└── Formula
```
`PropositionalFormula` and `Formula` are **distinct logical systems** — propositional vs. first-order predicate logic. `PropositionalFormula` is not a subtype of `Formula` and should not be made one.

`Model` holds a universe, constant interpretations, relation interpretations, and function interpretations. It is the semantic backbone of `InformationState`.

### Update semantics layer
Heim/Veltman/Groenendijk & Stokhof style dynamic semantics. Core classes:

- **`Proposition`** — wraps a `utils.logic.Expression`, `nltk.sem.logic.Expression`, or callable. Runtime check uses `callable()` (not `typing.Callable`, which cannot be used in `isinstance`).
- **`Update`** (δ) — bears meaningful content (`Proposition | Expression | None`). Represents a single update step on an information state.
- **`InformationState`** (σ) — subjective domain of logical entities and propositional content at time *t*. Built from a `Model`. Has `attend()`, `propositions()`, `evaluate()`, `interpret()`, and a stub `update()`.
- **`Program`** (Π) — a rule-governed sequence of updates. Holds `InformationSpace: List[InformationState]` and `FunctionSpace: List[Update]`.

### Rule hierarchy
```
SyntheticRule       # Abstract base for structure-building rules
├── SyntaxRule      # Syntactic merge rules (marker, formula, constituents, head, operation)
└── ConstructionRule  # Form-meaning construction pairings (stub)

GrammarRule         # Pairs a SyntheticRule (F) with a SemanticRule (G); drives merge()
SemanticRule        # Lambda-calculus semantic rule using NLTK sem.logic
```
`GrammarRule.__init__` accepts `F: SyntheticRule` (not `SyntaxRule` directly) to allow `ConstructionRule` to be passed as well.

### NLTK sem.logic
`nltk.sem.logic.Expression` has 18 subclasses. The ones of primary interest:
- `AbstractVariableExpression` — variables and predicates
- `ApplicationExpression` — function application `P(x)`
- `LambdaExpression` — lambda abstraction `\x.P(x)` (subclass of `VariableBinderExpression`)
- `QuantifiedExpression` — `exists x.P(x)`, `all x.P(x)` (subclass of `VariableBinderExpression`)
- `NegatedExpression`, `BinaryExpression`

See https://www.nltk.org/howto/logic.html for full documentation.

---

## UML diagram (`src/graph/idio_uml.html`)

Interactive Cytoscape.js diagram with cytoscape-dagre layout and KaTeX math annotations.

### Adding a node
Use the `node()` helper:
```javascript
node(id, layer, attrs, methods, parent=null, label=null)
// attrs and methods are '|'-separated strings
```

### Adding a LaTeX annotation to a node
1. Add an entry to the `annotations` object: `'NodeId': '\\latex_string'`
2. Add the node ID to the height selector (`node[id="..."]`) so the node gets extra vertical space for the glyph

### Color layers
```javascript
const C = {
  semiotics, ortho, feature, phonology, syntax, rules, exception, language, discourse, logic, nltk
}
```

### Current LaTeX annotations
| Node | Annotation |
|---|---|
| `Language` | $\mathcal{L}$ |
| `InformationState` | $\sigma$ |
| `Model` | $M$ |
| `Expression` (logic) | $\varphi$ |
| `Expression` (nltk) | $\varphi$ |
| `Update` | $\delta$ |
| `Program` | $\Pi$ |

### Compound package nodes
- `logic_pkg` — groups `utils.logic` classes (slate/dashed border)
- `nltk_pkg` — groups `nltk.sem.logic` classes (teal/dashed border)

Assign a node to a package by passing its id as the `parent` argument to `node()`.

### Preview server
```
python -m http.server 8765 --directory src/graph
# then open http://localhost:8765/idio_uml.html
```
Or use the configured launch target `idio-uml` in `.claude/launch.json`.

---

## Git conventions

- **Always target `develop`** as the base branch when creating pull requests. Never open a PR against `main`.
  ```
  gh pr create --base develop ...
  ```
- **`_dev/`, `_archive/`, and `CLAUDE.md` must never reach `main`.** These live only on `develop` and feature branches. Never include changes to any of them in a PR targeting `main`. A GitHub Actions check (`.github/workflows/protect-dev.yml`) enforces this automatically.

---

## Development conventions

- All core classes are in `src/idio.py`. Do not split into submodules without discussion.
- Docstrings follow the existing attribute/method table style.
- `Union` type hints throughout; `typing` is already fully imported on line 9.
- `memoized_parameterless_method` from `utils.tools` is used for `__repr__` methods that are expensive to compute.
- When editing `idio_uml.html`, always update both the node definition **and** any affected edges, height selector, and annotations object together.
- `language/demo/` contains the canonical demo language (English fragment). Do not modify demo CSVs without considering downstream notebook compatibility.
- Notebooks live in `dev/` and are not part of the core package.
- **Always `Read` `dev/notebooks/user_guide.ipynb` immediately before any `NotebookEdit` call to it.** The user makes frequent manual edits between sessions; never assume the previously seen state is current.
