# Contributing to `epanet-ident`

Contributions, bug reports, mathematical improvements, and documentation updates are warmly welcome!

## Development Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Code Quality & Testing Standards

All pull requests must pass linting, strict static type checking, and both analytical and EPANET 2.2 integration tests:

```bash
ruff check src tests examples
mypy src
pytest -v
python examples/quickstart_identifiability.py
```

## Scientific & Engineering Guidelines

1. **Explicit SI units everywhere:** Never introduce silent unit conversions. All internal WNTR/EPANET quantities remain in SI (`m` for head/pressure/length/diameter, `m^3/s` for flow and demand, dimensionless Hazen-Williams `C`).
2. **Test mathematical invariants analytically first:** Every linear-algebra, experimental-design, or statistical estimator should have exact closed-form tests via `CallableForwardModel` in addition to real EPANET 2.2 integration tests.
3. **Never mutate user network models:** All builders and simulators must operate on deep copies and clean up temporary EPANET files via `tempfile.TemporaryDirectory()`.
4. **No third-party proprietary `.inp` fixtures:** Use programmatic synthetic networks via `epanet_ident.synthetic` (or minimal inline WNTR models) in tests and examples so every fixture has clear MIT provenance.

## License

By contributing to `epanet-ident`, you agree that your contributions will be licensed under the MIT License.
