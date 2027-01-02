# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import importlib
import unittest
from typing import Any, Dict, List
from unittest.mock import call, Mock, patch

import torch
from executorch.export import ExportRecipe, ExportSession
from executorch.export.recipe import (
    AOQuantizationConfig,
    LoweringRecipe,
    QuantizationRecipe,
)
from executorch.export.stages import PipelineArtifact, Stage
from executorch.export.types import StageType


export_module = importlib.import_module("executorch.export.export")


class SimpleTestModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear: torch.nn.Module = torch.nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestExportSessionCoreFlow(unittest.TestCase):
    """Test core export flow and pipeline execution."""

    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = [(torch.randn(2, 10),)]
        self.recipe = ExportRecipe(name="test")

    def _create_mock_stage(self, stage_type: StageType) -> Mock:
        mock_stage = Mock()
        mock_artifact = Mock(spec=PipelineArtifact)
        mock_artifact.data = Mock()
        mock_artifact.context = {}
        mock_stage.get_artifacts.return_value = mock_artifact
        mock_stage.stage_type = stage_type

        # Add the new properties required by the Stage interface
        if stage_type == StageType.SOURCE_TRANSFORM:
            mock_stage.valid_predecessor_stages = []
            mock_stage.can_start_pipeline = True
        elif stage_type == StageType.QUANTIZE:
            mock_stage.valid_predecessor_stages = [StageType.SOURCE_TRANSFORM]
            mock_stage.can_start_pipeline = True
        elif stage_type == StageType.TORCH_EXPORT:
            mock_stage.valid_predecessor_stages = [
                StageType.SOURCE_TRANSFORM,
                StageType.QUANTIZE,
            ]
            mock_stage.can_start_pipeline = True
        elif stage_type == StageType.TO_EDGE_TRANSFORM_AND_LOWER:
            mock_stage.valid_predecessor_stages = [StageType.TORCH_EXPORT]
            mock_stage.can_start_pipeline = True
        elif stage_type == StageType.TO_EXECUTORCH:
            mock_stage.valid_predecessor_stages = [
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_BACKEND,
            ]
            mock_stage.can_start_pipeline = True
        else:
            mock_stage.valid_predecessor_stages = []
            mock_stage.can_start_pipeline = True

        return mock_stage

    def test_default_pipeline_execution_order(self) -> None:
        # Test that pipeline stages are executed in the correct order
        stage_types = [
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
            StageType.TO_EXECUTORCH,
        ]
        mock_stages = [
            self._create_mock_stage(stage_type) for stage_type in stage_types
        ]

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        # Replace the stages in the registry with our mocked stages
        for stage_type, mock_stage in zip(stage_types, mock_stages):
            session.register_stage(stage_type, mock_stage)

        session.export()

        # Verify all stages were called
        for stage in mock_stages:
            stage.run.assert_called_once()

        # Verify artifacts were stored for each stage
        self.assertEqual(len(session._stage_to_artifacts), 5)
        self.assertEqual(set(session._stage_to_artifacts.keys()), set(stage_types))

    def _run_five_stage_pipeline(self, recipe: ExportRecipe) -> ExportSession:
        stage_types = [
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
            StageType.TO_EXECUTORCH,
        ]
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )
        for stage_type in stage_types:
            session.register_stage(stage_type, self._create_mock_stage(stage_type))
        session.export()
        return session

    def test_intermediate_artifacts_retained_by_default(self) -> None:
        session = self._run_five_stage_pipeline(ExportRecipe(name="test"))
        self.assertEqual(len(session._stage_to_artifacts), 5)
        self.assertEqual(session._released_stages, set())

    def test_release_intermediate_artifacts_keeps_only_the_last(self) -> None:
        session = self._run_five_stage_pipeline(
            ExportRecipe(name="test", release_intermediate_artifacts=True)
        )

        self.assertEqual(
            set(session._stage_to_artifacts.keys()), {StageType.TO_EXECUTORCH}
        )
        # Every stage but the last had both of its references dropped.
        for stage_type in [
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
        ]:
            self.assertIn(stage_type, session._released_stages)
            session.get_registered_stage(
                stage_type
            ).release_artifact.assert_called_once()

    def test_released_accessors_explain_why(self) -> None:
        session = self._run_five_stage_pipeline(
            ExportRecipe(name="test", release_intermediate_artifacts=True)
        )

        for accessor in (
            session.get_exported_program,
            session.get_edge_program_manager,
            session.print_delegation_info,
        ):
            with self.assertRaises(RuntimeError) as cm:
                accessor()
            self.assertIn("released to free memory", str(cm.exception))

    def test_reexport_clears_released_stage_state(self) -> None:
        session = self._run_five_stage_pipeline(
            ExportRecipe(name="test", release_intermediate_artifacts=True)
        )
        self.assertIn(StageType.TORCH_EXPORT, session._released_stages)

        exported_program = Mock()
        torch_export_stage = session.get_registered_stage(StageType.TORCH_EXPORT)
        assert torch_export_stage is not None
        torch_export_stage.get_artifacts.return_value.data = {
            "forward": exported_program
        }
        session._pipeline_stages = [
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
        ]

        session.export()

        self.assertIs(session.get_exported_program(), exported_program)

    def test_release_does_not_touch_the_final_artifact(self) -> None:
        session = self._run_five_stage_pipeline(
            ExportRecipe(name="test", release_intermediate_artifacts=True)
        )
        self.assertIsNotNone(session.get_executorch_program_manager())

    def test_overriden_pipeline_execution_order(self) -> None:
        # Test when pipeline stages that are passed through recipe
        stage_types = [
            StageType.SOURCE_TRANSFORM,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
            StageType.TO_EXECUTORCH,
        ]
        mock_stages = [
            self._create_mock_stage(stage_type) for stage_type in stage_types
        ]

        self.recipe.pipeline_stages = stage_types
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        # Replace the stages in the registry with our mocked stages
        for stage_type, mock_stage in zip(stage_types, mock_stages):
            session.register_stage(stage_type, mock_stage)
        session.export()

        # Verify all stages were called
        for stage in mock_stages:
            stage.run.assert_called_once()

        # Verify artifacts were stored for each stage
        self.assertEqual(len(session._stage_to_artifacts), 4)
        self.assertEqual(set(session._stage_to_artifacts.keys()), set(stage_types))

    def test_model_standardization_single_to_dict(self) -> None:
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        self.assertIsInstance(session._model, dict)
        self.assertIn("forward", session._model)
        self.assertEqual(session._model["forward"], self.model)

        self.assertIsInstance(session._example_inputs, dict)
        self.assertIn("forward", session._example_inputs)
        self.assertEqual(session._example_inputs["forward"], self.example_inputs)

    def test_model_standardization_preserves_dict(self) -> None:
        # Test that dictionary models are preserved as-is.
        model_dict = {"method1": self.model, "method2": SimpleTestModel()}
        inputs_dict = {
            "method1": self.example_inputs,
            "method2": [(torch.randn(1, 10),)],
        }

        session = ExportSession(
            model=model_dict,  # pyre-ignore[6]
            example_inputs=inputs_dict,
            export_recipe=self.recipe,
        )

        self.assertEqual(session._model, model_dict)
        self.assertEqual(session._example_inputs, inputs_dict)

    def test_context_propagation_through_pipeline(self) -> None:
        # Test that context is properly propagated through the pipeline
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
            name="test_session",
            constant_methods={"const_method": lambda: torch.tensor([1, 2, 3])},
        )

        # Check that initial context is set up correctly
        expected_context_keys = {
            "example_inputs",
            "dynamic_shapes",
            "constant_methods",
            "export_recipe",
            "session_name",
            "artifact_dir",
            "generate_etrecord",
        }
        self.assertEqual(set(session._run_context.keys()), expected_context_keys)
        self.assertEqual(session._run_context["session_name"], "test_session")
        self.assertIsNotNone(session._run_context["constant_methods"])

    def test_generate_etrecord_from_recipe(self) -> None:
        # When the recipe has generate_etrecord=True and the param is False,
        # the effective value in the run context must be True.
        recipe = ExportRecipe(name="test", generate_etrecord=True)
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )
        self.assertTrue(session._run_context["generate_etrecord"])

    def test_generate_etrecord_from_param_overrides_recipe(self) -> None:
        # The explicit parameter must win when the recipe has generate_etrecord=False.
        recipe = ExportRecipe(name="test", generate_etrecord=False)
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
            generate_etrecord=True,
        )
        self.assertTrue(session._run_context["generate_etrecord"])

    def test_generate_etrecord_false_when_neither_set(self) -> None:
        # Both the recipe and the explicit parameter default to False, so the
        # effective value must also be False.
        recipe = ExportRecipe(name="test")
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )
        self.assertFalse(session._run_context["generate_etrecord"])

    def test_default_export_recipe_when_omitted_or_none(self) -> None:
        control = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=ExportRecipe(),
        )

        sessions = {
            "omitted": ExportSession(
                model=self.model,
                example_inputs=self.example_inputs,
            ),
            "none": ExportSession(
                model=self.model,
                example_inputs=self.example_inputs,
                export_recipe=None,
            ),
        }

        for label, session in sessions.items():
            with self.subTest(case=label):
                self.assertEqual(session._export_recipe, ExportRecipe())
                self.assertIs(
                    session._run_context["export_recipe"], session._export_recipe
                )
                self.assertEqual(session._pipeline_stages, control._pipeline_stages)
                self.assertListEqual(
                    list(session.get_all_registered_stages().keys()),
                    list(control.get_all_registered_stages().keys()),
                )
                self.assertFalse(session._run_context["generate_etrecord"])

        self.assertIsNot(
            sessions["omitted"]._export_recipe, sessions["none"]._export_recipe
        )

        etrecord_session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=None,
            generate_etrecord=True,
        )
        self.assertTrue(etrecord_session._run_context["generate_etrecord"])

    def test_stage_registry_unknown_stage_type(self) -> None:
        # Test error handling for unknown stage types in pipeline
        unknown_stage_type = Mock()
        unknown_stage_type.name = "UNKNOWN_STAGE"
        recipe = ExportRecipe(name="test", pipeline_stages=[unknown_stage_type])

        with self.assertRaises(ValueError) as cm:
            ExportSession(
                model=self.model,
                example_inputs=self.example_inputs,
                export_recipe=recipe,
            )._run_pipeline()
        self.assertIn("not found in registry", str(cm.exception))

    def test_multi_method_model_export(self) -> None:
        # Test export with multi-method models
        model_dict = {
            "forward": self.model,
            "inference": SimpleTestModel(),
        }
        inputs_dict = {
            "forward": self.example_inputs,
            "inference": [(torch.randn(1, 10),)],
        }

        session = ExportSession(
            model=model_dict,  # pyre-ignore[6]
            example_inputs=inputs_dict,
            export_recipe=ExportRecipe(name="multi_method_test"),
        )

        # Verify proper initialization
        self.assertEqual(session._model, model_dict)
        self.assertEqual(session._example_inputs, inputs_dict)

        # Test getting example inputs for different methods
        forward_input = session.get_example_input("forward")
        inference_input = session.get_example_input("inference")

        self.assertEqual(forward_input, self.example_inputs[0])
        self.assertEqual(inference_input, inputs_dict["inference"][0])


class TestPipelineValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = [(torch.randn(2, 10),)]
        self.recipe = ExportRecipe(name="test")

    # pyre-ignore
    def _get_export_session(self, stages: List[StageType]):
        self.recipe.pipeline_stages = stages
        return ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

    def test_valid_pipeline_sequences(self) -> None:
        """Test various valid pipeline sequences."""
        valid_sequences = [
            # Full pipeline with to_edge_transform_lower
            [
                StageType.SOURCE_TRANSFORM,
                StageType.QUANTIZE,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
            # Full pipeline with to_edge, to_backend
            [
                StageType.SOURCE_TRANSFORM,
                StageType.QUANTIZE,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE,
                StageType.TO_BACKEND,
                StageType.TO_EXECUTORCH,
            ],
            # Skip quantize
            [
                StageType.SOURCE_TRANSFORM,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
            # Skip source transform and start with quantize
            [
                StageType.QUANTIZE,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
            # Start with torch export
            [
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
            # Start with edge transform and lower (ExportedProgram input)
            [
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
            # Start with to_edge and to_backend
            [
                StageType.TO_EDGE,
                StageType.TO_BACKEND,
                StageType.TO_EXECUTORCH,
            ],
        ]

        for i, stages in enumerate(valid_sequences):
            with self.subTest(sequence=i, stages=[s.name for s in stages]):
                session = self._get_export_session(stages)
                # Should not raise any exception
                try:
                    session._validate_pipeline_sequence(stages)
                except Exception as e:
                    self.fail(f"Valid sequence {[s.name for s in stages]} raised {e}")

    def test_invalid_pipeline_start_stages(self) -> None:
        """Test stages that cannot start a pipeline."""
        invalid_stage_sequence = [
            # Executorch stage cannot start pipeline (requires edge stage first)
            [StageType.TO_EXECUTORCH],
            # Backend stage cannot start pipeline (requires TO_EDGE first)
            [StageType.TO_BACKEND],
            [StageType.TO_BACKEND, StageType.TO_EXECUTORCH],
        ]

        for i, stages in enumerate(invalid_stage_sequence):
            with self.subTest(sequence=i, stages=[s.name for s in stages]):
                session = self._get_export_session(stages)
                with self.assertRaises(ValueError) as cm:
                    session._validate_pipeline_sequence(stages)
                self.assertIn("cannot start a pipeline", str(cm.exception))

    def test_pipeline_transitions(self) -> None:
        """Test both valid and invalid pipeline transitions"""
        test_cases = [
            # Valid cases
            ([StageType.SOURCE_TRANSFORM, StageType.QUANTIZE], True),
            ([StageType.QUANTIZE, StageType.TORCH_EXPORT], True),
            ([StageType.SOURCE_TRANSFORM, StageType.TORCH_EXPORT], True),
            ([StageType.TORCH_EXPORT, StageType.TO_EDGE_TRANSFORM_AND_LOWER], True),
            # Invalid cases - transitions
            ([StageType.QUANTIZE, StageType.TO_EDGE_TRANSFORM_AND_LOWER], False),
            (
                [StageType.SOURCE_TRANSFORM, StageType.TO_EDGE_TRANSFORM_AND_LOWER],
                False,
            ),
            (
                [
                    StageType.TORCH_EXPORT,
                    StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                    StageType.QUANTIZE,
                ],
                False,
            ),
            ([StageType.TO_EXECUTORCH, StageType.TORCH_EXPORT], False),
        ]

        for i, (stages, should_pass) in enumerate(test_cases):
            with self.subTest(
                sequence=i, stages=[s.name for s in stages], should_pass=should_pass
            ):
                session = self._get_export_session(stages)
                if should_pass:
                    try:
                        session._validate_pipeline_sequence(stages)
                    except Exception as e:
                        self.fail(
                            f"Expected valid sequence {[s.name for s in stages]} but got {e}"
                        )
                else:
                    with self.assertRaises(ValueError):
                        session._validate_pipeline_sequence(stages)

    def test_empty_pipeline_sequence(self) -> None:
        """Test empty pipeline sequence."""
        session = self._get_export_session([])
        with self.assertRaises(ValueError) as cm:
            session._validate_pipeline_sequence([])
        self.assertIn("Pipeline stages cannot be empty", str(cm.exception))


class TestExportSessionErrorHandling(unittest.TestCase):
    """Test error handling in export session."""

    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = [(torch.randn(2, 10),)]
        self.recipe = ExportRecipe(name="test")

    def test_access_results_before_export(self) -> None:
        """Test that accessing results before export raises appropriate errors."""
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        with self.assertRaises(RuntimeError) as cm:
            session.get_executorch_program_manager()
        self.assertIn(
            "Executorch program manager is not initialized", str(cm.exception)
        )

        with self.assertRaises(RuntimeError) as cm:
            session.get_executorch_program()
        self.assertIn(
            "Executorch program manager is not initialized", str(cm.exception)
        )

        with self.assertRaises(RuntimeError) as cm:
            session.get_pte_buffer()
        self.assertIn(
            "Executorch program manager is not initialized", str(cm.exception)
        )

    def test_invalid_method_name_in_example_inputs(self) -> None:
        """Test error handling for invalid method names."""
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        with self.assertRaises(KeyError) as cm:
            session.get_example_input("nonexistent_method")
        self.assertIn("Method name 'nonexistent_method' not found", str(cm.exception))

    def test_empty_example_inputs_list(self) -> None:
        """Test error handling for empty example inputs."""
        session = ExportSession(
            model={"forward": self.model},
            example_inputs={"forward": []},
            export_recipe=self.recipe,
        )

        with self.assertRaises(ValueError) as cm:
            session.get_example_input("forward")
        self.assertIn(
            "Example inputs list for method forward is empty", str(cm.exception)
        )

    def test_save_to_pte_invalid_name(self) -> None:
        """Test save_to_pte with invalid output name."""
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=self.recipe,
        )

        with self.assertRaises(AssertionError):
            session.save_to_pte("")

        with self.assertRaises(AssertionError):
            session.save_to_pte(None)  # pyre-ignore


class TestExportSessionPipelineBuilding(unittest.TestCase):
    """Test pipeline building and stage configuration."""

    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = [(torch.randn(2, 10),)]

    def test_pipeline_building_with_all_recipes(self) -> None:
        """Test pipeline building with quantization and lowering recipes."""
        # Create comprehensive recipes
        quant_recipe = QuantizationRecipe(
            ao_quantization_configs=[AOQuantizationConfig(Mock())],
            quantizers=[Mock()],
        )
        lowering_recipe = LoweringRecipe(
            partitioners=[Mock()],
            edge_transform_passes=[Mock()],
            edge_compile_config=Mock(),
        )
        recipe = ExportRecipe(
            name="comprehensive_test",
            quantization_recipe=quant_recipe,
            lowering_recipe=lowering_recipe,
            executorch_backend_config=Mock(),
        )

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        registered_stages = session.get_all_registered_stages()

        self.assertEqual(len(registered_stages), 5)
        expected_types = [
            StageType.SOURCE_TRANSFORM,
            StageType.QUANTIZE,
            StageType.TORCH_EXPORT,
            StageType.TO_EDGE_TRANSFORM_AND_LOWER,
            StageType.TO_EXECUTORCH,
        ]
        self.assertListEqual(list(registered_stages.keys()), expected_types)


class TestExportSessionExtendedInputTypes(unittest.TestCase):
    """Test extended input type support (GraphModule, ExportedProgram, etc.)"""

    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = (torch.randn(2, 10),)
        self.recipe = ExportRecipe(name="test")

    def test_nn_module_input_type_detection(self) -> None:
        """Test that nn.Module input is detected correctly."""
        session = ExportSession(
            model=self.model,
            example_inputs=[self.example_inputs],
            export_recipe=self.recipe,
        )

        self.assertEqual(session._input_model_type, "nn.Module")

        # Verify default pipeline includes quantization stages
        pipeline = session._get_default_pipeline()
        self.assertIn(StageType.SOURCE_TRANSFORM, pipeline)
        self.assertIn(StageType.QUANTIZE, pipeline)
        self.assertIn(StageType.TORCH_EXPORT, pipeline)
        self.assertIn(StageType.TO_EDGE_TRANSFORM_AND_LOWER, pipeline)
        self.assertIn(StageType.TO_EXECUTORCH, pipeline)

    def test_graph_module_input_type_detection(self) -> None:
        """Test that GraphModule input is detected correctly."""
        # Create a GraphModule using fx.symbolic_trace
        graph_module = torch.fx.symbolic_trace(self.model)

        session = ExportSession(
            model=graph_module,
            example_inputs=[self.example_inputs],
            export_recipe=self.recipe,
        )

        self.assertEqual(session._input_model_type, "GraphModule")

        # Verify default pipeline skips quantization stages
        pipeline = session._get_default_pipeline()
        self.assertNotIn(StageType.SOURCE_TRANSFORM, pipeline)
        self.assertNotIn(StageType.QUANTIZE, pipeline)
        self.assertIn(StageType.TORCH_EXPORT, pipeline)
        self.assertIn(StageType.TO_EDGE_TRANSFORM_AND_LOWER, pipeline)
        self.assertIn(StageType.TO_EXECUTORCH, pipeline)

    def test_exported_program_input_type_detection(self) -> None:
        """Test that ExportedProgram input is detected correctly."""
        # Create an ExportedProgram
        exported_program = torch.export.export(self.model, self.example_inputs)

        # ExportedProgram should not require example_inputs
        session = ExportSession(
            model=exported_program,
            export_recipe=self.recipe,
        )

        self.assertEqual(session._input_model_type, "ExportedProgram")

        # Verify default pipeline skips quantization and torch export stages
        pipeline = session._get_default_pipeline()
        self.assertNotIn(StageType.SOURCE_TRANSFORM, pipeline)
        self.assertNotIn(StageType.QUANTIZE, pipeline)
        self.assertNotIn(StageType.TORCH_EXPORT, pipeline)
        self.assertIn(StageType.TO_EDGE_TRANSFORM_AND_LOWER, pipeline)
        self.assertIn(StageType.TO_EXECUTORCH, pipeline)

    def test_dict_nn_module_input_type_detection(self) -> None:
        """Test that Dict[str, nn.Module] input is detected correctly."""
        model_dict = {
            "forward": self.model,
            "method2": SimpleTestModel(),
        }
        inputs_dict = {
            "forward": [self.example_inputs],
            "method2": [(torch.randn(1, 10),)],
        }

        session = ExportSession(
            model=model_dict,
            example_inputs=inputs_dict,
            export_recipe=self.recipe,
        )

        # Should detect type based on first value
        self.assertEqual(session._input_model_type, "nn.Module")

    def test_dict_graph_module_input_type_detection(self) -> None:
        """Test that Dict[str, GraphModule] input is detected correctly."""
        graph_module1 = torch.fx.symbolic_trace(self.model)
        graph_module2 = torch.fx.symbolic_trace(SimpleTestModel())

        model_dict = {
            "forward": graph_module1,
            "method2": graph_module2,
        }
        inputs_dict = {
            "forward": [self.example_inputs],
            "method2": [(torch.randn(1, 10),)],
        }

        session = ExportSession(
            model=model_dict,
            example_inputs=inputs_dict,
            export_recipe=self.recipe,
        )

        # Should detect GraphModule type
        self.assertEqual(session._input_model_type, "GraphModule")

        # Verify pipeline skips quantization
        pipeline = session._get_default_pipeline()
        self.assertNotIn(StageType.QUANTIZE, pipeline)

    def test_dict_exported_program_input_type_detection(self) -> None:
        """Test that Dict[str, ExportedProgram] input is detected correctly."""
        ep1 = torch.export.export(self.model, self.example_inputs)
        ep2 = torch.export.export(SimpleTestModel(), (torch.randn(1, 10),))

        model_dict = {
            "forward": ep1,
            "method2": ep2,
        }

        session = ExportSession(
            model=model_dict,
            export_recipe=self.recipe,
        )

        # Should detect ExportedProgram type
        self.assertEqual(session._input_model_type, "ExportedProgram")

        # Verify pipeline skips export stages
        pipeline = session._get_default_pipeline()
        self.assertNotIn(StageType.TORCH_EXPORT, pipeline)

    def test_edge_manager_transform_passes_get_their_stage(self) -> None:
        # Nothing else in the default pipeline runs them, so without this the
        # recipe's passes are accepted and then silently never applied.
        session = ExportSession(
            model=self.model,
            example_inputs=[self.example_inputs],
            export_recipe=ExportRecipe(
                name="t",
                lowering_recipe=LoweringRecipe(
                    edge_manager_transform_passes=[lambda epm: []]
                ),
            ),
        )
        pipeline = session._get_default_pipeline()
        self.assertIn(StageType.EDGE_PROGRAM_MANAGER_TRANSFORM, pipeline)
        self.assertGreater(
            pipeline.index(StageType.EDGE_PROGRAM_MANAGER_TRANSFORM),
            pipeline.index(StageType.TO_EDGE_TRANSFORM_AND_LOWER),
        )

    def test_no_transform_passes_means_no_stage(self) -> None:
        session = ExportSession(
            model=self.model,
            example_inputs=[self.example_inputs],
            export_recipe=self.recipe,
        )
        self.assertNotIn(
            StageType.EDGE_PROGRAM_MANAGER_TRANSFORM, session._get_default_pipeline()
        )

    def test_example_inputs_required_for_nn_module(self) -> None:
        """Test that example_inputs are required for nn.Module."""
        with self.assertRaises(ValueError) as cm:
            ExportSession(
                model=self.model,
                export_recipe=self.recipe,
            )
        self.assertIn("example_inputs are required", str(cm.exception))
        self.assertIn("nn.Module", str(cm.exception))

    def test_example_inputs_required_for_graph_module(self) -> None:
        """Test that example_inputs are required for GraphModule."""
        graph_module = torch.fx.symbolic_trace(self.model)

        with self.assertRaises(ValueError) as cm:
            ExportSession(
                model=graph_module,
                export_recipe=self.recipe,
            )
        self.assertIn("example_inputs are required", str(cm.exception))
        self.assertIn("GraphModule", str(cm.exception))

    def test_example_inputs_optional_for_exported_program(self) -> None:
        """Test that example_inputs are optional for ExportedProgram."""
        exported_program = torch.export.export(self.model, self.example_inputs)

        # Should not raise
        session = ExportSession(
            model=exported_program,
            export_recipe=self.recipe,
        )

        self.assertEqual(session._input_model_type, "ExportedProgram")

    def test_validation_graph_module_cannot_run_quantization(self) -> None:
        """Test that GraphModule input cannot run quantization stages."""
        graph_module = torch.fx.symbolic_trace(self.model)

        # Try to force quantization stages
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.QUANTIZE,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=graph_module,
            example_inputs=[self.example_inputs],
            export_recipe=recipe,
        )

        with self.assertRaises(ValueError) as cm:
            session.export()
        self.assertIn("Cannot run", str(cm.exception))
        self.assertIn("stage(s)", str(cm.exception))
        self.assertIn("QUANTIZE", str(cm.exception))
        self.assertIn("GraphModule", str(cm.exception))

    def test_validation_graph_module_cannot_run_source_transform(self) -> None:
        """Test that GraphModule input cannot run source transform stage."""
        graph_module = torch.fx.symbolic_trace(self.model)

        # Try to force source transform stage
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.SOURCE_TRANSFORM,
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=graph_module,
            example_inputs=[self.example_inputs],
            export_recipe=recipe,
        )

        with self.assertRaises(ValueError) as cm:
            session.export()
        self.assertIn("Cannot run", str(cm.exception))
        self.assertIn("stage(s)", str(cm.exception))
        self.assertIn("SOURCE_TRANSFORM", str(cm.exception))
        self.assertIn("GraphModule", str(cm.exception))

    def test_validation_exported_program_cannot_run_torch_export(self) -> None:
        """Test that ExportedProgram input cannot run torch export stage."""
        exported_program = torch.export.export(self.model, self.example_inputs)

        # Try to force torch export stage
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=exported_program,
            export_recipe=recipe,
        )

        with self.assertRaises(ValueError) as cm:
            session.export()
        self.assertIn("Cannot run", str(cm.exception))
        self.assertIn("stage(s)", str(cm.exception))
        self.assertIn("TORCH_EXPORT", str(cm.exception))
        self.assertIn("ExportedProgram", str(cm.exception))

    def test_validation_exported_program_cannot_run_quantization(self) -> None:
        """Test that ExportedProgram input cannot run quantization stages."""
        exported_program = torch.export.export(self.model, self.example_inputs)

        # Try to force quantization stages
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.QUANTIZE,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=exported_program,
            export_recipe=recipe,
        )

        with self.assertRaises(ValueError) as cm:
            session.export()
        self.assertIn("Cannot run", str(cm.exception))
        self.assertIn("stage(s)", str(cm.exception))
        self.assertIn("QUANTIZE", str(cm.exception))
        self.assertIn("ExportedProgram", str(cm.exception))

    def test_graph_module_valid_pipeline(self) -> None:
        """Test valid pipeline for GraphModule input."""
        graph_module = torch.fx.symbolic_trace(self.model)

        # Valid pipeline starting from torch export
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=graph_module,
            example_inputs=[self.example_inputs],
            export_recipe=recipe,
        )

        # Should not raise during validation
        session._validate_pipeline_sequence(recipe.pipeline_stages)

    def test_exported_program_valid_pipeline(self) -> None:
        """Test valid pipeline for ExportedProgram input."""
        exported_program = torch.export.export(self.model, self.example_inputs)

        # Valid pipeline starting from edge stages
        recipe = ExportRecipe(
            pipeline_stages=[
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ]
        )

        session = ExportSession(
            model=exported_program,
            export_recipe=recipe,
        )

        # Should not raise during validation
        session._validate_pipeline_sequence(recipe.pipeline_stages)


class TestDelegationInfoReporting(unittest.TestCase):
    def setUp(self) -> None:
        self.session = ExportSession(
            model=SimpleTestModel(),
            example_inputs=[(torch.randn(2, 10),)],
            export_recipe=ExportRecipe(),
        )

    def _set_delegation_context(self, context: Dict[str, Any]) -> None:
        self.session._stage_to_artifacts[StageType.TO_EDGE_TRANSFORM_AND_LOWER] = (
            PipelineArtifact(data=None, context=context)
        )

    @patch.object(export_module, "tabulate")
    @patch("builtins.print")
    def test_print_delegation_info_for_every_method(
        self, mock_print: Mock, mock_tabulate: Mock
    ) -> None:
        decode_info = Mock()
        decode_info.get_summary.return_value = "decode-summary"
        decode_info.get_operator_delegation_dataframe.return_value = "decode-data"
        prefill_info = Mock()
        prefill_info.get_summary.return_value = "prefill-summary"
        prefill_info.get_operator_delegation_dataframe.return_value = "prefill-data"
        mock_tabulate.side_effect = ["decode-table", "prefill-table"]
        self._set_delegation_context(
            {
                "delegation_info_by_method": {
                    "prefill": prefill_info,
                    "decode": decode_info,
                },
                "delegation_info": decode_info,
            }
        )

        self.session.print_delegation_info()

        self.assertEqual(
            mock_print.call_args_list,
            [
                call("Delegation info for method 'decode':"),
                call("decode-summary"),
                call("decode-table"),
                call("Delegation info for method 'prefill':"),
                call("prefill-summary"),
                call("prefill-table"),
            ],
        )
        self.assertEqual(mock_tabulate.call_count, 2)

    @patch.object(export_module, "tabulate", return_value="legacy-table")
    @patch("builtins.print")
    def test_print_delegation_info_legacy_fallback(
        self, mock_print: Mock, mock_tabulate: Mock
    ) -> None:
        delegation_info = Mock()
        delegation_info.get_summary.return_value = "legacy-summary"
        delegation_info.get_operator_delegation_dataframe.return_value = "legacy-data"
        self._set_delegation_context({"delegation_info": delegation_info})

        self.session.print_delegation_info()

        self.assertEqual(
            mock_print.call_args_list,
            [call("legacy-summary"), call("legacy-table")],
        )
        mock_tabulate.assert_called_once_with(
            "legacy-data", headers="keys", tablefmt="fancy_grid"
        )


class TestIntermediateStateGetters(unittest.TestCase):
    """Test convenience getters for intermediate pipeline states."""

    def setUp(self) -> None:
        self.model = SimpleTestModel()
        self.example_inputs = [(torch.randn(2, 10),)]

    def test_get_exported_program_after_torch_export(self) -> None:
        """Test that get_exported_program works after torch export stage."""
        recipe = ExportRecipe(
            name="test",
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
        )

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        session.export()

        exported_program = session.get_exported_program()
        self.assertIsNotNone(exported_program)
        self.assertIsInstance(exported_program, torch.export.ExportedProgram)

    def test_get_exported_program_before_export_fails(self) -> None:
        """Test that get_exported_program fails before torch export stage."""
        recipe = ExportRecipe(name="test")

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        with self.assertRaises(RuntimeError) as cm:
            session.get_exported_program()
        self.assertIn("Exported program is not available", str(cm.exception))

    def test_get_exported_program_invalid_method_name(self) -> None:
        """Test that get_exported_program fails with invalid method name."""
        recipe = ExportRecipe(name="test")

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        session.export()

        with self.assertRaises(KeyError) as cm:
            session.get_exported_program("nonexistent_method")
        self.assertIn("Method name 'nonexistent_method' not found", str(cm.exception))

    def test_get_exported_program_multi_method(self) -> None:
        """Test get_exported_program with multi-method model."""
        model_dict = {
            "forward": self.model,
            "inference": SimpleTestModel(),
        }
        inputs_dict = {
            "forward": self.example_inputs,
            "inference": [(torch.randn(1, 10),)],
        }

        recipe = ExportRecipe(name="multi_method_test")

        session = ExportSession(
            model=model_dict,
            example_inputs=inputs_dict,
            export_recipe=recipe,
        )

        session.export()

        forward_ep = session.get_exported_program("forward")
        inference_ep = session.get_exported_program("inference")

        self.assertIsNotNone(forward_ep)
        self.assertIsNotNone(inference_ep)
        self.assertIsInstance(forward_ep, torch.export.ExportedProgram)
        self.assertIsInstance(inference_ep, torch.export.ExportedProgram)

    def test_get_edge_program_manager_with_transform_and_lower(self) -> None:
        """Test get_edge_program_manager with TO_EDGE_TRANSFORM_AND_LOWER stage."""
        recipe = ExportRecipe(
            name="test",
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE_TRANSFORM_AND_LOWER,
                StageType.TO_EXECUTORCH,
            ],
        )

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        session.export()

        edge_manager = session.get_edge_program_manager()
        self.assertIsNotNone(edge_manager)

    def test_get_edge_program_manager_with_separate_stages(self) -> None:
        """Test get_edge_program_manager with separate TO_EDGE and TO_BACKEND stages."""
        recipe = ExportRecipe(
            name="test",
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE,
                StageType.TO_BACKEND,
                StageType.TO_EXECUTORCH,
            ],
        )

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        session.export()

        edge_manager = session.get_edge_program_manager()
        self.assertIsNotNone(edge_manager)

    def test_get_edge_program_manager_before_edge_stage_fails(self) -> None:
        """Test that get_edge_program_manager fails before edge stages."""
        recipe = ExportRecipe(
            name="test",
            pipeline_stages=[StageType.TORCH_EXPORT],
        )

        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )

        session.export()

        with self.assertRaises(RuntimeError) as cm:
            session.get_edge_program_manager()
        self.assertIn("Edge program manager is not available", str(cm.exception))

    def test_get_edge_program_manager_default_pipeline_prefers_transform_stage(
        self,
    ) -> None:
        """Default pipeline: EDGE_PROGRAM_MANAGER_TRANSFORM result is returned, not TO_EDGE_TRANSFORM_AND_LOWER."""
        recipe = ExportRecipe(
            name="test",
            lowering_recipe=LoweringRecipe(
                edge_manager_transform_passes=[lambda epm: []]
            ),
        )
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )
        session.export()

        # Replace artifacts with distinct sentinels to verify which stage is picked.
        sentinel_to_edge_transform_and_lower = object()
        sentinel_edge_program_manager_transform = object()
        session._stage_to_artifacts[StageType.TO_EDGE_TRANSFORM_AND_LOWER] = (
            PipelineArtifact(data=sentinel_to_edge_transform_and_lower, context={})
        )
        session._stage_to_artifacts[StageType.EDGE_PROGRAM_MANAGER_TRANSFORM] = (
            PipelineArtifact(data=sentinel_edge_program_manager_transform, context={})
        )

        result = session.get_edge_program_manager()
        self.assertIs(result, sentinel_edge_program_manager_transform)
        self.assertIsNot(result, sentinel_to_edge_transform_and_lower)

    def test_get_edge_program_manager_custom_pipeline_prefers_to_backend(self) -> None:
        """Custom pipeline: TO_BACKEND result is returned, not EDGE_PROGRAM_MANAGER_TRANSFORM."""
        recipe = ExportRecipe(
            name="test",
            pipeline_stages=[
                StageType.TORCH_EXPORT,
                StageType.TO_EDGE,
                StageType.EDGE_PROGRAM_MANAGER_TRANSFORM,
                StageType.TO_BACKEND,
                StageType.TO_EXECUTORCH,
            ],
            lowering_recipe=LoweringRecipe(
                edge_manager_transform_passes=[lambda epm: []]
            ),
        )
        session = ExportSession(
            model=self.model,
            example_inputs=self.example_inputs,
            export_recipe=recipe,
        )
        session.export()

        # Replace artifacts with distinct sentinels to verify which stage is picked.
        sentinel_edge_program_manager_transform = object()
        sentinel_to_backend = object()
        session._stage_to_artifacts[StageType.EDGE_PROGRAM_MANAGER_TRANSFORM] = (
            PipelineArtifact(data=sentinel_edge_program_manager_transform, context={})
        )
        session._stage_to_artifacts[StageType.TO_BACKEND] = PipelineArtifact(
            data=sentinel_to_backend, context={}
        )

        result = session.get_edge_program_manager()
        self.assertIs(result, sentinel_to_backend)
        self.assertIsNot(result, sentinel_edge_program_manager_transform)


class TestStageArtifactsAreScopedToOneRun(unittest.TestCase):
    def test_rerunning_export_discards_the_previous_run(self) -> None:
        # A stage that raises must not leave the previous run's artifact behind
        # for the accessors to hand back as if it were current.
        model = SimpleTestModel()
        inputs = [(torch.randn(1, 10),)]
        session = ExportSession(
            model=model, example_inputs=inputs, export_recipe=ExportRecipe(name="t")
        )
        session.export()
        first = session.get_stage_artifacts()[StageType.TO_EXECUTORCH]

        artifacts = session.get_stage_artifacts()

        failing = Mock(spec=Stage)
        failing.run.side_effect = RuntimeError("boom")
        failing.stage_type = StageType.TO_EXECUTORCH
        failing.valid_predecessor_stages = [StageType.TO_EDGE_TRANSFORM_AND_LOWER]
        failing.can_start_pipeline = False
        session.register_stage(StageType.TO_EXECUTORCH, failing)

        with self.assertRaises(RuntimeError):
            session.export()
        self.assertNotIn(StageType.TO_EXECUTORCH, session.get_stage_artifacts())
        # Cleared in place, so a dict the caller captured before the re-run
        # reflects the clear too.
        self.assertNotIn(StageType.TO_EXECUTORCH, artifacts)
        self.assertIsNotNone(first)

    def test_a_rejected_pipeline_leaves_the_previous_run_intact(self) -> None:
        # Validation runs before anything is cleared: a pipeline that never
        # executes must not destroy results the caller still has.
        session = ExportSession(
            model=SimpleTestModel(),
            example_inputs=[(torch.randn(1, 10),)],
            export_recipe=ExportRecipe(name="t"),
        )
        session.export()
        before = session.get_executorch_program_manager()

        session._pipeline_stages = [StageType.TO_EXECUTORCH]
        with self.assertRaises(ValueError):
            session.export()
        self.assertIs(session.get_executorch_program_manager(), before)
