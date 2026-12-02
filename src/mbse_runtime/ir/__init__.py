# SPDX-License-Identifier: Apache-2.0
"""The IR: `model.json`, the model as data, and how the runtime loads it.

- `schema.json`: the contract (JSON Schema 2020-12, `ir_version: 1`). Producers of model.json can generate their records from it.
- `load.load(package)`: validate and compile `<package>/model.json` into a `program.Manifest`.
- `values`: ValueRefs (`key` / `lit` / `expr`) compiled into callables.
- `code`: the user-code provider (live imports or scripted answers).
"""

from mbse_runtime.ir.load import IR_VERSION, IrError, build, check, load

__all__ = ["IR_VERSION", "IrError", "build", "check", "load"]
