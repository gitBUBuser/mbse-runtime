# SPDX-License-Identifier: Apache-2.0
"""The runtime's version. An export asks for its minor series (`mbse-runtime>=X.Y,<X.Y+1`); model.json carries the IR version it checks.
Tools read it from this file with a regex: keep the line as it is."""

__version__ = "0.2.0"
