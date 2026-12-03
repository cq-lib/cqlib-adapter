# This code is part of cqlib.
#
# Copyright (C) 2025-2026 China Telecom Quantum Group.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Qiskit primitive support built on the Tianyan BackendV2."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from qiskit import QuantumCircuit
from qiskit.primitives import BackendSamplerV2

from cqlib_adapter.common import AdapterConversionError

from .backend import TianyanBackend


def _validate_contiguous_cregs(pub: Any) -> None:
    if isinstance(pub, Sequence) and not isinstance(pub, str | bytes) and pub:
        circuit = pub[0]
    else:
        circuit = getattr(pub, "circuit", pub)
    if not isinstance(circuit, QuantumCircuit):
        return
    for creg in circuit.cregs:
        if creg.size == 0:
            continue
        indices = [circuit.find_bit(bit).index for bit in creg]
        expected = list(range(indices[0], indices[0] + creg.size))
        if indices != expected:
            raise AdapterConversionError(
                f"ClassicalRegister {creg.name!r} has non-contiguous bit indices {indices}; "
                "TianyanSampler requires contiguous classical registers"
            )


class TianyanSampler(BackendSamplerV2):
    """Qiskit BackendSamplerV2 pre-bound to a TianyanBackend."""

    def __init__(
        self,
        backend: TianyanBackend,
        *,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(backend=backend, options=options)

    def run(
        self,
        pubs: Iterable[Any],
        *,
        shots: int | None = None,
    ) -> Any:
        pub_list = list(pubs)
        for pub in pub_list:
            _validate_contiguous_cregs(pub)
        return super().run(pub_list, shots=shots)


__all__ = ["TianyanSampler"]
