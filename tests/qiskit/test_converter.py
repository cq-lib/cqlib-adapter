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

from __future__ import annotations

from math import pi

import pytest

pytest.importorskip("qiskit")
pytest.importorskip("cqlib")
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate, Parameter

from cqlib_adapter.common import (
    AdapterConversionError,
    CompilationOptions,
    MeasurementMetadata,
    MeasurementSlot,
    TranslationMetadata,
)
from cqlib_adapter.qiskit import (
    FSimGate,
    RXYGate,
    X2PGate,
    XY2MGate,
    XY2PGate,
    XYGate,
    compile_qiskit_circuit,
    cqlib_to_qiskit,
    qiskit_to_cqlib,
)

pytestmark = pytest.mark.qiskit

NATIVE_BASIS = (
    "RZ",
    "X2P",
    "X2M",
    "Y2P",
    "Y2M",
    "XY2P",
    "XY2M",
    "CZ",
    "GPHASE",
)


def operation_names(circuit: object) -> list[str]:
    return [
        operation.instruction.instruction.name  # type: ignore[attr-defined]
        for operation in circuit.operations  # type: ignore[attr-defined]
    ]


def test_qiskit_to_real_cqlib_preserves_gates_parameters_and_measurements() -> None:
    qreg = QuantumRegister(2, "q")
    left = ClassicalRegister(1, "left")
    right = ClassicalRegister(1, "right")
    circuit = QuantumCircuit(qreg, left, right, name="native-mix")
    circuit.append(X2PGate(), [qreg[0]])
    circuit.rz(pi / 3, qreg[0])
    circuit.append(RXYGate(pi / 5, pi / 7), [qreg[1]])
    circuit.cz(qreg[0], qreg[1])
    circuit.measure(qreg[0], right[0])
    circuit.measure(qreg[1], left[0])

    bundle = qiskit_to_cqlib(circuit)

    assert operation_names(bundle.circuit) == [
        "X2P",
        "RZ",
        "RXY",
        "CZ",
        "measure_bit",
        "measure_bit",
    ]
    assert bundle.metadata.circuit_name == "native-mix"
    assert bundle.metadata.measurements.register_sizes == {"left": 1, "right": 1}
    assert [slot.classical_bit for slot in bundle.metadata.measurements.slots] == [1, 0]
    assert [slot.key for slot in bundle.metadata.measurements.slots] == ["right", "left"]


def test_bell_circuit_compiles_through_real_cqlib_to_qcis() -> None:
    circuit = QuantumCircuit(2, 2, name="bell")
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.measure([0, 1], [0, 1])

    artifact = compile_qiskit_circuit(
        circuit,
        options=CompilationOptions(target_basis=NATIVE_BASIS),
    )

    assert "CZ Q0 Q1" in artifact.qcis
    assert sum(line.startswith("M ") for line in artifact.qcis.splitlines()) == 2
    assert [(item.physical_qubit, item.classical_bit) for item in artifact.measurements] == [
        (0, 0),
        (1, 1),
    ]
    allowed = set(NATIVE_BASIS) | {"measure_bit"}
    assert set(operation_names(artifact.circuit)) <= allowed


def test_supported_cqlib_circuit_converts_back_to_qiskit() -> None:
    source = QuantumCircuit(2, 2, name="round-trip")
    source.h(0)
    source.cx(0, 1)
    source.measure([0, 1], [0, 1])
    bundle = qiskit_to_cqlib(source)

    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert restored.name == "round-trip"
    assert [item.operation.name for item in restored.data] == ["h", "cx", "measure", "measure"]
    assert restored.num_qubits == 2
    assert restored.num_clbits == 2


@pytest.mark.parametrize(
    ("instructions", "expected_qubits"),
    [
        pytest.param((), (), id="no-measurements"),
        pytest.param((("measure", (2,)),), (2,), id="single-measure"),
        pytest.param((("measure_bits", (2,)),), (2,), id="singleton-measure-bits"),
        pytest.param(
            (("measure", (0,)), ("measure", (1,)), ("measure", (2,))),
            (0, 1, 2),
            id="separate-measurements",
        ),
        pytest.param((("measure_bits", (0, 1, 2)),), (0, 1, 2), id="multi-qubit"),
        pytest.param(
            (("measure", (0,)), ("measure_bits", (2, 1))),
            (0, 2, 1),
            id="single-then-group",
        ),
        pytest.param(
            (("measure_bits", (2, 0)), ("measure", (1,))),
            (2, 0, 1),
            id="group-then-single",
        ),
        pytest.param(
            (("measure_bits", (0, 2)), ("measure_bits", (1, 0))),
            (0, 2, 1, 0),
            id="multiple-groups-repeated-qubit",
        ),
        pytest.param((("measure_bits", (2, 0)),), (2, 0), id="nonascending-subset"),
    ],
)
def test_reverse_measurements_allocate_classical_bits_without_metadata(
    instructions: tuple[tuple[str, tuple[int, ...]], ...],
    expected_qubits: tuple[int, ...],
) -> None:
    from cqlib import Circuit

    circuit = Circuit(3)
    for name, qubits in instructions:
        if name == "measure":
            circuit.measure(qubits[0])
        else:
            circuit.measure_bits(list(qubits))

    restored = cqlib_to_qiskit(circuit)

    assert restored.num_qubits == 3
    assert restored.num_clbits == len(expected_qubits)
    assert [item.operation.name for item in restored.data] == ["measure"] * len(expected_qubits)
    assert [
        (restored.find_bit(item.qubits[0]).index, restored.find_bit(item.clbits[0]).index)
        for item in restored.data
    ] == [(qubit, classical) for classical, qubit in enumerate(expected_qubits)]


@pytest.mark.parametrize(
    "register_sizes",
    [
        pytest.param({}, id="without-registers"),
        pytest.param({"left": 1, "right": 3}, id="with-registers"),
    ],
)
def test_reverse_mixed_measurements_preserve_metadata_layout(
    register_sizes: dict[str, int],
) -> None:
    from cqlib import Circuit

    circuit = Circuit(3)
    circuit.measure_bits([2, 0])
    circuit.measure(1)
    metadata = TranslationMetadata(
        framework="qiskit",
        qubits=("q0", "q1", "q2"),
        measurements=MeasurementMetadata(
            slots=(
                MeasurementSlot("q2", 3),
                MeasurementSlot("q0", 0),
                MeasurementSlot("q1", 2),
            ),
            num_classical_bits=4,
            register_sizes=register_sizes,
        ),
    )

    restored = cqlib_to_qiskit(circuit, metadata=metadata)

    assert restored.num_qubits == 3
    assert restored.num_clbits == 4
    assert [item.operation.name for item in restored.data] == ["measure", "measure", "measure"]
    assert [
        (restored.find_bit(item.qubits[0]).index, restored.find_bit(item.clbits[0]).index)
        for item in restored.data
    ] == [(2, 3), (0, 0), (1, 2)]
    if register_sizes:
        assert [(register.name, register.size) for register in restored.cregs] == list(
            register_sizes.items()
        )


def test_every_declared_m2_gate_converts_in_both_directions() -> None:
    circuit = QuantumCircuit(3, 3, name="all-supported-gates")
    circuit.id(0)
    circuit.h(0)
    circuit.x(0)
    circuit.y(0)
    circuit.z(0)
    circuit.s(0)
    circuit.sdg(0)
    circuit.t(0)
    circuit.tdg(0)
    circuit.append(X2PGate(), [0])
    circuit.rx(0.1, 0)
    circuit.ry(0.2, 0)
    circuit.rz(0.3, 0)
    circuit.p(0.4, 0)
    circuit.u(0.1, 0.2, 0.3, 0)
    circuit.append(XYGate(0.5), [0])
    circuit.append(XY2PGate(0.6), [0])
    circuit.append(XY2MGate(0.7), [0])
    circuit.append(RXYGate(0.8, 0.9), [0])
    circuit.cx(0, 1)
    circuit.cy(0, 1)
    circuit.cz(0, 1)
    circuit.swap(0, 1)
    circuit.rxx(0.1, 0, 1)
    circuit.ryy(0.2, 0, 1)
    circuit.rzz(0.3, 0, 1)
    circuit.rzx(0.4, 0, 1)
    circuit.crx(0.5, 0, 1)
    circuit.cry(0.6, 0, 1)
    circuit.crz(0.7, 0, 1)
    circuit.append(FSimGate(0.8, 0.9), [0, 1])
    circuit.ccx(0, 1, 2)
    circuit.reset(2)
    circuit.barrier(0, 1, 2)
    circuit.measure([0, 1, 2], [0, 1, 2])

    bundle = qiskit_to_cqlib(circuit)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    expected = [item.operation.name for item in circuit.data]
    assert [item.operation.name for item in restored.data] == expected
    assert restored.num_clbits == 3


def test_global_phase_is_preserved_in_both_directions() -> None:
    circuit = QuantumCircuit(1, 1, global_phase=pi / 3)
    circuit.x(0)
    circuit.measure(0, 0)

    bundle = qiskit_to_cqlib(circuit)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert bundle.metadata.global_phase == pytest.approx(pi / 3)
    assert float(restored.global_phase) == pytest.approx(pi / 3)


def test_global_phase_gate_instructions_accumulate_with_circuit_phase() -> None:
    from qiskit.circuit.library import GlobalPhaseGate

    circuit = QuantumCircuit(1, 1, global_phase=0.1)
    circuit.append(GlobalPhaseGate(0.2), [])
    circuit.append(GlobalPhaseGate(0.3), [])
    circuit.measure(0, 0)

    bundle = qiskit_to_cqlib(circuit)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert bundle.metadata.global_phase == pytest.approx(0.6)
    assert bundle.circuit.global_phase.evaluate() == pytest.approx(0.6)
    assert float(restored.global_phase) == pytest.approx(0.6)


def test_global_phase_gate_cancellation_resets_phase_to_zero() -> None:
    from qiskit.circuit.library import GlobalPhaseGate

    circuit = QuantumCircuit(1, 1, global_phase=0.25)
    circuit.append(GlobalPhaseGate(-0.25), [])
    circuit.measure(0, 0)

    bundle = qiskit_to_cqlib(circuit)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert bundle.metadata.global_phase == pytest.approx(0.0)
    assert bundle.circuit.global_phase.evaluate() == pytest.approx(0.0)
    assert float(restored.global_phase) == pytest.approx(0.0)


def test_unbound_qiskit_parameters_are_rejected() -> None:
    theta = Parameter("theta")
    circuit = QuantumCircuit(1, 1)
    circuit.rx(theta, 0)
    circuit.measure(0, 0)

    with pytest.raises(AdapterConversionError, match="unbound parameters"):
        qiskit_to_cqlib(circuit)


def test_instruction_after_measurement_is_rejected() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    circuit.x(0)

    with pytest.raises(AdapterConversionError, match="after a measurement"):
        qiskit_to_cqlib(circuit)


def test_unknown_qiskit_instruction_is_rejected() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.append(Gate("unknown", 1, []), [0])
    circuit.measure(0, 0)

    with pytest.raises(AdapterConversionError, match="unsupported Qiskit instruction"):
        qiskit_to_cqlib(circuit)


def test_two_measurements_to_same_classical_bit_are_rejected() -> None:
    circuit = QuantumCircuit(2, 1)
    circuit.measure(0, 0)
    circuit.measure(1, 0)

    with pytest.raises(AdapterConversionError, match="at most one final measurement"):
        qiskit_to_cqlib(circuit)


def test_wrong_input_type_and_empty_circuit_are_rejected() -> None:
    with pytest.raises(TypeError, match="QuantumCircuit"):
        qiskit_to_cqlib(object())  # type: ignore[arg-type]
    with pytest.raises(AdapterConversionError, match="at least one qubit"):
        qiskit_to_cqlib(QuantumCircuit())


def test_reverse_delay_conversion_has_explicit_m2_error() -> None:
    from cqlib import Circuit

    circuit = Circuit(1)
    circuit.delay(0, 1.0)

    with pytest.raises(AdapterConversionError, match="delay conversion"):
        cqlib_to_qiskit(circuit)


def test_interleaved_global_phase_gates_preserve_exact_unitary() -> None:
    import numpy as np
    from qiskit.circuit.library import GlobalPhaseGate
    from qiskit.quantum_info import Operator

    circuit = QuantumCircuit(2, global_phase=0.1)
    circuit.h(0)
    circuit.append(GlobalPhaseGate(0.2), [])
    circuit.cx(0, 1)
    circuit.append(GlobalPhaseGate(-0.5), [])
    circuit.rz(0.7, 1)

    bundle = qiskit_to_cqlib(circuit)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert bundle.metadata.global_phase == pytest.approx(-0.2)
    assert bundle.circuit.global_phase.evaluate() == pytest.approx(-0.2)
    np.testing.assert_allclose(Operator(restored).data, Operator(circuit).data, atol=1e-12)


def test_target_basis_accepts_legacy_rxx_and_pauli_rxx_aliases_with_cqlib_2() -> None:
    circuit = QuantumCircuit(2, 2)
    circuit.rxx(0.2, 0, 1)
    circuit.measure([0, 1], [0, 1])

    for alias in ("RXX", "PAULIRXX", "PAULI_RXX"):
        artifact = compile_qiskit_circuit(
            circuit,
            options=CompilationOptions(target_basis=(alias,)),
        )
        assert artifact.qcis


def test_classical_register_with_standalone_clbit_and_q_named_creg_roundtrip() -> None:
    from qiskit.circuit import Clbit

    mixed = QuantumCircuit(QuantumRegister(2, "qr"), ClassicalRegister(1, "q"), [Clbit()])
    mixed.h(0)
    mixed.measure(0, 0)
    mixed.measure(1, 1)

    bundle = qiskit_to_cqlib(mixed)
    restored = cqlib_to_qiskit(bundle.circuit, metadata=bundle.metadata)

    assert restored.num_qubits == 2
    assert restored.num_clbits == 2
    assert [(reg.name, reg.size) for reg in restored.cregs] == [("q", 1)]
    assert restored.qregs[0].name != "q"
    assert [restored.find_bit(bit).index for bit in restored.cregs[0]] == [0]

    # Standalone Clbit placed BEFORE ClassicalRegister must keep its exact index.
    leading = QuantumCircuit(2)
    standalone = Clbit()
    creg = ClassicalRegister(1, "c")
    leading.add_bits([standalone])
    leading.add_register(creg)
    leading.x(0)
    leading.measure(0, standalone)
    leading.measure(1, creg[0])

    leading_bundle = qiskit_to_cqlib(leading)
    leading_restored = cqlib_to_qiskit(leading_bundle.circuit, metadata=leading_bundle.metadata)

    assert leading_restored.num_clbits == 2
    assert [leading_restored.find_bit(bit).index for bit in leading_restored.cregs[0]] == [1]
    assert leading_restored.find_bit(leading_restored.clbits[0]).registers == []
    measures = [
        (
            leading_restored.find_bit(inst.qubits[0]).index,
            leading_restored.find_bit(inst.clbits[0]).index,
        )
        for inst in leading_restored.data
        if inst.operation.name == "measure"
    ]
    assert measures == [(0, 0), (1, 1)]


def test_fsim_gate_supports_qiskit_operator_and_matches_cqlib_matrix() -> None:
    import numpy as np
    from qiskit.quantum_info import Operator

    circuit = QuantumCircuit(2)
    circuit.append(FSimGate(0.37, 0.53), [0, 1])
    bundle = qiskit_to_cqlib(circuit)

    np.testing.assert_allclose(
        Operator(circuit).data,
        np.array(bundle.circuit.to_matrix(), dtype=complex),
        atol=1e-12,
    )
