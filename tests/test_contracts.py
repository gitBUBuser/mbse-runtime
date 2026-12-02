# SPDX-License-Identifier: Apache-2.0
"""The semantics contract suite's named cases (`contracts/`): one test per case."""

from __future__ import annotations

import pytest

from contracts.case import problems, run_case
from contracts.catalog import all_cases

CASES = all_cases()


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_contract(case):
    found = problems(case, run_case(case))
    assert not found, f"{case.id}\nrule: {case.rule}\n" + "\n".join(found)


from contracts.graph import ALLOWED, REFUSED  # noqa: E402
from contracts.support import Probe  # noqa: E402


@pytest.mark.parametrize("refused", REFUSED, ids=[r.id for r in REFUSED])
def test_a_description_with_an_implicit_node_is_refused(refused):
    with pytest.raises(ValueError, match=refused.message):
        refused.build(Probe())


@pytest.mark.parametrize("name", list(ALLOWED))
def test_a_description_with_only_explicit_nodes_builds(name):
    ALLOWED[name](Probe())
