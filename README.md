# delivery-act

Run all commands from the project root.

## Setup

Install all dependencies, including development tools:
```bash
uv sync
```

## Code Formatting and Linting (Ruff)

Check for errors and style issues:
```bash
uv run ruff check .
```

Automatically fix simple issues and sort imports:
```bash
uv run ruff check --fix .
```

Format the code:
```bash
uv run ruff format .
```

## Type Checking (mypy)

Mypy checks type annotations without running the code. It catches issues such as
wrong argument types, missing attributes and invalid imports.

```bash
uv run mypy src api
```

## Tests (pytest)

Run all tests:
```bash
uv run pytest
```

Run a single test file:
```bash
uv run pytest tests/test_aco_solver.py
```

Run tests with a coverage report:
```bash
uv run pytest --cov=delivery_act --cov=api --cov-report=term-missing
```

## Mutation Testing (mutmut)

Mutmut makes small changes (mutants) to the code in `src/delivery_act/core/` and
checks whether the tests fail. A mutant that survives may point to a gap in the tests.

Run mutation testing:
```bash
uv run mutmut run
```

Run it for a single module:
```bash
uv run mutmut run "delivery_act.core.aco_solver*"
```

List mutants that were not killed:
```bash
uv run mutmut results
```

Show the change made by a specific mutant:
```bash
uv run mutmut show <mutant_name>
```

## Continuous Integration

GitHub Actions runs Ruff, mypy and pytest on every pull request to `main` and on
every push to `main`. Mutation testing is run manually.
