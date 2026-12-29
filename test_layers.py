# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
from layers import bc, gate, order
def test_bc(): assert bc(2)>bc(0)*5
def test_gate(): assert not gate(False,True,0.99) and gate(True,True,0.1)
def test_order(): assert order(5,2)>order(5,0)
